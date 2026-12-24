use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::layout::LAYER1;
use crate::model::Model;
use crate::words::Words;

#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

#[wasm_bindgen]
pub fn reserve(length: usize) -> Result<usize, JsError> {
    chibi_core::memory::reserve(length).map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
pub fn heap() -> Vec<f64> {
    let (live, peak) = chibi_core::memory::heap();
    vec![live as f64, peak as f64]
}

#[wasm_bindgen]
pub fn reset_peak() {
    chibi_core::memory::reset_peak();
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = String)]
    type JsString;
    #[wasm_bindgen(method, js_class = "String")]
    fn normalize(this: &JsString, form: &str) -> String;

    /// The words given with a sentence, each with its reading.
    #[wasm_bindgen(js_name = Array, typescript_type = "readonly (readonly [word: string, reading: string])[]")]
    pub type GivenWords;
    #[wasm_bindgen(js_name = Array)]
    type JsArray;
    #[wasm_bindgen(method, getter, structural)]
    fn length(this: &JsArray) -> u32;
    #[wasm_bindgen(method, structural, indexing_getter)]
    fn at(this: &JsArray, index: u32) -> JsValue;
}

/// Sentences come in NFKC, so words are looked for in it.
fn nfkc(text: &str) -> String {
    JsValue::from_str(text).unchecked_ref::<JsString>().normalize("NFKC")
}

fn elements(value: &JsValue) -> Option<Vec<JsValue>> {
    let array = value.is_array().then(|| value.unchecked_ref::<JsArray>())?;
    Some((0..array.length()).map(|i| array.at(i)).collect())
}

fn given(words: &GivenWords) -> Result<Words, String> {
    let wrong = "the words given with a sentence are not an array of [word, reading]";
    let mut out = Words::default();
    for pair in elements(words).ok_or(wrong)? {
        let pair: Vec<Option<String>> = elements(&pair).ok_or(wrong)?.iter().map(JsValue::as_string).collect();
        let [Some(word), Some(reading)] = pair.as_slice() else { return Err(wrong.into()) };
        out.add(&nfkc(word), &nfkc(reading))?;
    }
    Ok(out)
}

#[wasm_bindgen]
pub struct Reader {
    model: Model<'static>,
    words: Words,
}

#[wasm_bindgen]
impl Reader {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Reader, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(|e| JsError::new(&e))?;
        let model = Model::new(&file).map_err(|e| JsError::new(&e))?;
        Ok(Reader { model, words: Words::default() })
    }

    /// Replaces the words with those of a dictionary file and returns how many there are. The file has the line
    /// chibi-yomi-words 3, then a word, a tab and its reading a line, as add_word takes them; after chibi-yomi-words 2 there
    /// are English words alone, without accents. A file that is not one throws and leaves the words as they were.
    pub fn set_dictionary(&mut self, tsv: &str) -> Result<usize, JsError> {
        self.words = Words::parse(&nfkc(tsv)).map_err(|e| JsError::new(&e))?;
        Ok(self.words.len())
    }

    /// Adds the words of a dictionary file, or replaces their readings, and returns how many words there are then. A file
    /// that is not one throws and leaves the words as they were.
    pub fn add_dictionary(&mut self, tsv: &str) -> Result<usize, JsError> {
        self.words.extend(Words::parse(&nfkc(tsv)).map_err(|e| JsError::new(&e))?);
        Ok(self.words.len())
    }

    /// Adds a word, or replaces its reading: katakana, with ー for a long vowel and ' after the mora the pitch falls after
    /// (フカ'ツ), at the start where it does not fall ('サクラ); without ' the model decides. Throws where word_error gives
    /// a reason.
    pub fn add_word(&mut self, word: &str, reading: &str) -> Result<(), JsError> {
        self.words.add(&nfkc(word), &nfkc(reading)).map_err(|e| JsError::new(&e))
    }

    /// Why a word and its reading cannot be used, or undefined where they can.
    pub fn word_error(&self, word: &str, reading: &str) -> Option<String> {
        crate::words::check(&nfkc(word), &nfkc(reading)).err()
    }

    /// A sentence in NFKC -> {"tokens": the readings with their marks, "reading": the kana, "long": whether each mora is
    /// long} as JSON. A sentence longer than the model reads gives empty readings, an "error" and "too_long": true.
    pub fn read(&self, text: &str) -> String {
        self.readings(text, &Words::default())
    }

    /// What read gives, with the readings of `words` for this sentence alone, before the dictionary's of the same words.
    /// Throws for a word that word_error gives a reason for, whether or not the sentence has it.
    pub fn read_with_words(&self, text: &str, words: &GivenWords) -> Result<String, JsError> {
        Ok(self.readings(text, &given(words).map_err(|e| JsError::new(&e))?))
    }

    /// A sentence in NFKC -> layer 1 of layout ja-l1-1 as JSON: {"layout": "ja-l1-1", "symbols", "pitch" (0 to 3),
    /// "tokens"}. Vowels are not devoiced: the voice model's rule devoice-v2 does that. A sentence that cannot be read
    /// gives no symbols and an "error", with "too_long": true where shorter pieces of it can be read.
    pub fn read_layer1(&self, text: &str) -> String {
        self.layer1(text, &Words::default())
    }

    /// What read_layer1 gives, with `words` as read_with_words takes them.
    pub fn read_layer1_with_words(&self, text: &str, words: &GivenWords) -> Result<String, JsError> {
        Ok(self.layer1(text, &given(words).map_err(|e| JsError::new(&e))?))
    }
}

impl Reader {
    fn readings(&self, text: &str, given: &Words) -> String {
        let (text, spans) = self.words.find(text, given);
        match self.model.read(&text, &spans) {
            Ok(out) => serde_json::json!({"tokens": out.tokens, "reading": out.reading, "long": out.long}),
            Err(e) => serde_json::json!({"tokens": "", "reading": "", "long": [], "error": e, "too_long": true}),
        }.to_string()
    }

    fn layer1(&self, text: &str, given: &Words) -> String {
        let (text, spans) = self.words.find(text, given);
        let out = match self.model.read(&text, &spans) {
            Ok(out) => out,
            Err(e) => return serde_json::json!({"layout": LAYER1, "symbols": [], "pitch": [], "tokens": "", "error": e,
                                                "too_long": true}).to_string(),
        };
        match crate::layer1::layer1(&text, &out.tokens, &out.long) {
            Ok(l) => serde_json::json!({"layout": LAYER1, "symbols": l.symbols, "pitch": l.pitch, "tokens": out.tokens}),
            Err(e) => serde_json::json!({"layout": LAYER1, "symbols": [], "pitch": [], "tokens": out.tokens, "error": e}),
        }.to_string()
    }
}
