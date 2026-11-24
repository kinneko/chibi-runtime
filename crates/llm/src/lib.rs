pub mod layout;
pub mod model;
pub mod sample;
pub mod tokenizer;
#[cfg(target_arch = "wasm32")]
mod web;

use chibi_core::gguf;

pub struct Chat<'a> {
    pub model: model::Model<'a>,
    pub tokenizer: tokenizer::Tokenizer,
    pub cache: model::Cache,
    /// The tokens in the cache, which the repetition penalty also reads.
    pub context: Vec<u32>,
    /// The file's chat format and sampling settings, as `layout::defaults` gives them.
    pub defaults: String,
}

impl<'a> Chat<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Chat<'a>, String> {
        let file = gguf::read(bytes)?;
        let model = model::Model::new(&file)?;
        let tokenizer = tokenizer::Tokenizer::read(&file)?;
        if tokenizer.len() != model.config.vocab {
            return Err(format!("the tokenizer has {} pieces and the model {} logits", tokenizer.len(), model.config.vocab));
        }
        let defaults = layout::defaults(&file)?;
        let cache = model::Cache::new(model.config.layers);
        Ok(Chat { model, tokenizer, cache, context: Vec::new(), defaults })
    }

    /// How many more tokens the cache takes before it holds as many as the model has positions.
    pub fn room(&self) -> usize {
        self.model.config.positions.saturating_sub(self.context.len())
    }

    /// The logits at the last position after feeding `ids` on top of the cache.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        if ids.len() > self.room() {
            return Err(format!("{} tokens are more than the model's {} positions", self.context.len() + ids.len(),
                               self.model.config.positions));
        }
        self.context.extend_from_slice(ids);
        Ok(self.model.forward(ids, &mut self.cache, false))
    }

    /// Keeps the part of the cache that `ids` begins with and feeds the rest. Returns the last logits and how many tokens were fed.
    pub fn prefill_reusing(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize), String> {
        let mut same = self.context.iter().zip(ids).take_while(|(a, b)| a == b).count();
        if same == ids.len() {
            // The last token is fed again, since its logits are needed.
            same -= 1;
        }
        self.context.truncate(same);
        self.cache.truncate(same, self.model.config.d);
        Ok((self.prefill(&ids[same..])?, ids.len() - same))
    }

    /// Tokens from `logits` up to eos (left out), `max` or a full cache, and the milliseconds each took.
    pub fn generate(&mut self, mut logits: Vec<f32>, max: usize, settings: &sample::Settings, rng: &mut sample::Rng,
                    now: &dyn Fn() -> f64) -> Result<(Vec<u32>, Vec<f64>), String> {
        let (mut out, mut times) = (Vec::new(), Vec::new());
        for _ in 0..max.min(self.room()) {
            let id = sample::choose(&mut logits, &self.context, settings, rng);
            if id == self.model.config.eos {
                break;
            }
            out.push(id);
            let start = now();
            logits = self.prefill(&[id])?;
            times.push(now() - start);
        }
        Ok((out, times))
    }

    pub fn reset(&mut self) {
        self.cache.clear();
        self.context.clear();
    }
}
