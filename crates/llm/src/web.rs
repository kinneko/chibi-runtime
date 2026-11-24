use wasm_bindgen::prelude::*;

use crate::sample::{Rng, Settings, choose};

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

#[wasm_bindgen]
pub struct Llm {
    chat: crate::Chat<'static>,
    rng: Rng,
    /// The logits for the next token, between `begin` and `next`.
    pending: Vec<f32>,
}

#[wasm_bindgen]
impl Llm {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved(seed: u32) -> Result<Llm, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let chat = crate::Chat::new(bytes).map_err(|e| JsError::new(&e))?;
        Ok(Llm { chat, rng: Rng::new(u64::from(seed)), pending: Vec::new() })
    }

    /// Feeds the prompt, keeping what the cache shares with it, and returns how many tokens were fed.
    pub fn begin(&mut self, prompt: &[u32]) -> Result<usize, JsError> {
        let (logits, fed) = self.chat.prefill_reusing(prompt).map_err(|e| JsError::new(&e))?;
        self.pending = logits;
        Ok(fed)
    }

    /// The next token, fed into the cache; -1 at eos, which is not fed, and once the cache is full.
    pub fn next(&mut self, temperature: f32, top_k: usize, top_p: f32, penalty: f32) -> Result<i32, JsError> {
        if self.pending.is_empty() || self.chat.room() == 0 {
            self.pending.clear();
            return Ok(-1);
        }
        let settings = Settings { temperature, top_k, top_p, penalty };
        let id = choose(&mut self.pending, &self.chat.context, &settings, &mut self.rng);
        if id == self.chat.model.config.eos {
            self.pending.clear();
            return Ok(-1);
        }
        self.pending = self.chat.prefill(&[id]).map_err(|e| JsError::new(&e))?;
        Ok(id as i32)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.chat.tokenizer.encode(text)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.chat.tokenizer.decode(ids)
    }

    pub fn bos(&self) -> u32 {
        self.chat.model.config.bos
    }

    pub fn eos(&self) -> u32 {
        self.chat.model.config.eos
    }

    /// The chat format and the sampling settings of the model file, as JSON: {chat: {head, user, assistant, end,
    /// first_user, turns}, sampling: {temperature, top_k, top_p, repetition_penalty, max_new_tokens}}.
    pub fn defaults(&self) -> String {
        self.chat.defaults.clone()
    }

    pub fn reset(&mut self) {
        self.chat.reset();
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, JsError> {
        self.chat.prefill(ids).map_err(|e| JsError::new(&e))
    }

    /// The logits at every position of `ids`, from an empty cache, which is left empty.
    pub fn logits_all(&mut self, ids: &[u32]) -> Result<Vec<f32>, JsError> {
        self.chat.reset();
        if ids.len() > self.chat.room() {
            return Err(JsError::new(&format!("{} tokens are more than the model's {} positions", ids.len(),
                                             self.chat.model.config.positions)));
        }
        let out = self.chat.model.forward(ids, &mut self.chat.cache, true);
        self.chat.reset();
        Ok(out)
    }

    /// A reply to `prompt`, keeping what the cache shares with it, as JSON:
    /// {tokens, text, prefill_tokens, prefill_ms, step_ms (one per token), cache_bytes}.
    pub fn reply(&mut self, prompt: &[u32], max: usize, temperature: f32, top_k: usize, top_p: f32, penalty: f32)
                 -> Result<String, JsError> {
        let start = now();
        let (logits, fed) = self.chat.prefill_reusing(prompt).map_err(|e| JsError::new(&e))?;
        let prefill_ms = now() - start;
        let settings = Settings { temperature, top_k, top_p, penalty };
        let (tokens, steps) = self.chat.generate(logits, max, &settings, &mut self.rng, &|| now()).map_err(|e| JsError::new(&e))?;
        Ok(serde_json::json!({
            "tokens": tokens, "text": self.chat.tokenizer.decode(&tokens), "prefill_ms": prefill_ms,
            "prefill_tokens": fed, "step_ms": steps, "cache_bytes": self.chat.cache.bytes(),
        }).to_string())
    }

    pub fn kinds(&self) -> String {
        serde_json::to_string(&self.chat.model.kinds).unwrap_or_default()
    }
}
