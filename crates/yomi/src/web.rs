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

    /// Replaces the English words with those of a dictionary file (the line chibi-yomi-words 2, then a word or phrase, a
    /// tab and its kana a line) and returns how many there are. A file that is not one throws and leaves the words as
    /// they were.
    pub fn set_dictionary(&mut self, tsv: &str) -> Result<usize, JsError> {
        self.words.load(tsv).map_err(|e| JsError::new(&e))
    }

    /// Adds a word of four or more Latin letters, or a phrase of words joined by single spaces, or replaces its
    /// reading; the reading is katakana and ー.
    pub fn add_word(&mut self, word: &str, reading: &str) -> Result<(), JsError> {
        self.words.add(word, reading).map_err(|e| JsError::new(&e))
    }

    /// A sentence in NFKC -> {"tokens": the readings with their marks, "reading": the kana, "long": whether each mora is
    /// long} as JSON. A sentence longer than the model reads gives empty readings and an "error".
    pub fn read(&self, text: &str) -> String {
        match self.model.read(&self.words.substitute(text)) {
            Ok(out) => serde_json::json!({"tokens": out.tokens, "reading": out.reading, "long": out.long}),
            Err(e) => serde_json::json!({"tokens": "", "reading": "", "long": [], "error": e}),
        }.to_string()
    }

    /// A sentence in NFKC -> layer 1 of layout ja-l1-1 as JSON: {"layout": "ja-l1-1", "symbols", "pitch" (0 to 3),
    /// "tokens"}. Vowels are not devoiced: the voice model's rule devoice-v2 does that. A sentence that cannot be read
    /// gives no symbols and an "error".
    pub fn read_layer1(&self, text: &str) -> String {
        let text = self.words.substitute(text);
        let (tokens, layer) = match self.model.read(&text) {
            Ok(out) => {
                let layer = crate::layer1::layer1(&text, &out.tokens, &out.long);
                (out.tokens, layer)
            }
            Err(e) => (String::new(), Err(e)),
        };
        match layer {
            Ok(l) => serde_json::json!({"layout": LAYER1, "symbols": l.symbols, "pitch": l.pitch, "tokens": tokens}),
            Err(e) => serde_json::json!({"layout": LAYER1, "symbols": [], "pitch": [], "tokens": tokens, "error": e}),
        }.to_string()
    }
}
