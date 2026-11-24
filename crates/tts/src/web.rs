use wasm_bindgen::prelude::*;

use crate::model::{Model, Options};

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
pub struct Synthesizer {
    model: Model<'static>,
    durations: Vec<u32>,
}

#[wasm_bindgen]
impl Synthesizer {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Synthesizer, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(|e| JsError::new(&e))?;
        let model = Model::new(&file).map_err(|e| JsError::new(&e))?;
        Ok(Synthesizer { model, durations: Vec::new() })
    }

    /// Audio at the model's sample rate. `noise` and `phase_white`, when not empty, replace the generated noise and the
    /// white noise of the phase noise, for comparing with PyTorch.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize(&mut self, ids: &[u32], stress: &[u32], voice: u32, speed: f32, pitch_shift: f32, pitch_range: f32, seed: u32,
                      noise: &[f32], phase_white: &[f32]) -> Result<Vec<f32>, JsError> {
        let ids: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let stress: Vec<usize> = stress.iter().map(|&s| s as usize).collect();
        let options = Options { voice: voice as usize, speed, pitch_shift, pitch_range, seed };
        let noise = (!noise.is_empty()).then_some(noise);
        let phase_white = (!phase_white.is_empty()).then_some(phase_white);
        let out = self.model.synthesize(&ids, &stress, &options, noise, phase_white).map_err(|e| JsError::new(&e))?;
        self.durations = out.durations.iter().map(|&d| d as u32).collect();
        Ok(out.audio)
    }

    /// The frames of each token in the last call.
    pub fn durations(&self) -> Vec<u32> {
        self.durations.clone()
    }

    /// The input symbols in id order, for js/frontend.js's reader.
    pub fn symbols(&self) -> Vec<String> {
        self.model.config.symbols.clone()
    }

    /// Values of the pitch mark the model reads.
    pub fn pitch_values(&self) -> u32 {
        self.model.config.pitch_values as u32
    }

    /// The most ids an utterance may have, edge tokens included.
    pub fn max_tokens(&self) -> u32 {
        self.model.config.max_tokens as u32
    }

    /// The voices' names, by the index `synthesize` takes.
    pub fn voices(&self) -> Vec<String> {
        self.model.config.voices.clone()
    }

    pub fn sample_rate(&self) -> u32 {
        self.model.config.sample_rate as u32
    }
}
