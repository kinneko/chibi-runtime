use std::rc::Rc;

use wasm_bindgen::prelude::*;

use crate::listen::{Listening, PAUSE};
use crate::model::Model;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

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

fn wav(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| f32::from(s) / 32768.0).collect()
}

#[wasm_bindgen]
pub struct Recognizer {
    model: Rc<Model<'static>>,
}

/// A recording as it arrives, cut into utterances where the speaker pauses. It keeps its Recognizer's model.
#[wasm_bindgen]
pub struct Listener {
    model: Rc<Model<'static>>,
    listening: Listening,
}

#[wasm_bindgen]
impl Listener {
    /// More of the recording, 16 kHz audio in pieces of any length -> {utterances, partial} as JSON: the utterances that
    /// ended in it, each what `recognize` gives with its `text`, its `start` and `end` in the recording in seconds and
    /// the `ms` it took, and the caption of the one being spoken.
    pub fn push(&mut self, samples: &[i16]) -> String {
        self.model.listen(&mut self.listening, &wav(samples), &|| now()).to_json().to_string()
    }

    /// The end of the recording -> the same JSON, with the utterance that was being spoken.
    pub fn finish(&mut self) -> String {
        self.model.listen_end(&mut self.listening, &|| now()).to_json().to_string()
    }
}

#[wasm_bindgen]
impl Recognizer {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Recognizer, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(|e| JsError::new(&e))?;
        let model = Model::new(&file).map_err(|e| JsError::new(&e))?;
        Ok(Recognizer { model: Rc::new(model) })
    }

    /// A Listener for one recording. `pause` is the seconds of quiet that end an utterance, 0.6 when left out.
    pub fn listen(&self, pause: Option<f32>) -> Listener {
        Listener { model: Rc::clone(&self.model), listening: Listening::new(pause.unwrap_or(PAUSE)) }
    }

    /// 16 kHz audio -> {kana, ctc, beam, prefix, cands, sel, frames, nodes, time} as JSON.
    pub fn recognize(&self, samples: &[i16]) -> String {
        self.model.recognize(&wav(samples), &|| now()).to_json().to_string()
    }

    /// 16 kHz audio through the streaming encoder -> {kana, ctc, frames, chunks} as JSON.
    pub fn stream(&self, samples: &[i16]) -> String {
        self.model.stream(&wav(samples), &|| now()).to_string()
    }

    pub fn kinds(&self) -> String {
        serde_json::to_string(&self.model.kinds).unwrap_or_default()
    }
}
