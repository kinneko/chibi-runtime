use wasm_bindgen::prelude::*;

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
    model: Model<'static>,
}

#[wasm_bindgen]
impl Recognizer {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Recognizer, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(|e| JsError::new(&e))?;
        let model = Model::new(&file).map_err(|e| JsError::new(&e))?;
        Ok(Recognizer { model })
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
