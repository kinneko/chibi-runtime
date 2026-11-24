//! Llama as llm-jp-3 has it: RoPE in Hugging Face's rotate_half form and no grouped-query attention.
use chibi_core::gguf::{Gguf, shape_text};
use chibi_core::linear;
use chibi_core::ops;
use chibi_core::weights::Weights;

use crate::layout;

pub struct Config {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ff: usize,
    pub vocab: usize,
    pub theta: f64,
    pub eps: f32,
    pub bos: u32,
    pub eos: u32,
    /// The longest context the model was made for; the cache holds no more.
    pub positions: usize,
}

struct Layer<'a> {
    q: Weights<'a>,
    k: Weights<'a>,
    v: Weights<'a>,
    o: Weights<'a>,
    gate: Weights<'a>,
    up: Weights<'a>,
    down: Weights<'a>,
    attn_norm: &'a [f32],
    mlp_norm: &'a [f32],
}

pub struct Model<'a> {
    pub config: Config,
    embed: Weights<'a>,
    layers: Vec<Layer<'a>>,
    norm: &'a [f32],
    head: Weights<'a>,
    inv_freq: Vec<f32>,
    /// How many tensors are stored in each kind.
    pub kinds: std::collections::BTreeMap<String, usize>,
}

/// Each layer's keys (after RoPE) and values, position by position.
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub length: usize,
}

impl Cache {
    pub fn new(layers: usize) -> Cache {
        Cache { k: vec![Vec::new(); layers], v: vec![Vec::new(); layers], length: 0 }
    }

    pub fn clear(&mut self) {
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            k.clear();
            v.clear();
        }
        self.length = 0;
    }

    pub fn truncate(&mut self, length: usize, d: usize) {
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            k.truncate(length * d);
            v.truncate(length * d);
        }
        self.length = self.length.min(length);
    }

    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|x| 4 * x.capacity()).sum()
    }
}

fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let width = weight.len();
    for row in x.chunks_exact_mut(width) {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (v, w) in row.iter_mut().zip(weight) {
            *v = *v * scale * w;
        }
    }
}

impl<'a> Model<'a> {
    pub fn new(file: &Gguf<'a>) -> Result<Model<'a>, String> {
        file.require_layout(layout::ARCH, layout::LAYOUT)?;
        let int = |name: &str| file.usize(&layout::key(&format!("network.{name}")));
        let config = Config {
            d: int("hidden_size")?, layers: int("num_hidden_layers")?, heads: int("num_attention_heads")?,
            ff: int("intermediate_size")?, vocab: int("vocab_size")?, theta: file.f64(&layout::key("network.rope_theta"))?,
            eps: file.f32(&layout::key("network.rms_norm_eps"))?, bos: int("bos_token_id")? as u32,
            eos: int("eos_token_id")? as u32, positions: int("max_position_embeddings")?,
        };
        file.require_tensors(&layout::tensors(config.layers))?;
        layout::require_fixed(file)?;
        if int("num_key_value_heads")? != config.heads {
            return Err("grouped-query attention is not supported".into());
        }
        if int("head_dim")? * config.heads != config.d {
            return Err("head_dim times num_attention_heads must be hidden_size".into());
        }
        let (d, ff, vocab) = (config.d, config.ff, config.vocab);
        let mut kinds = std::collections::BTreeMap::new();
        // Matrices are [outputs, inputs].
        let mut tensor = |name: &str, shape: &[usize]| -> Result<Weights<'a>, String> {
            let t = file.tensors.get(name).ok_or(format!("{name} is missing"))?;
            if t.shape != shape {
                return Err(format!("{name} is {}, not {}", shape_text(&t.shape), shape_text(shape)));
            }
            *kinds.entry(t.weights.kind().to_owned()).or_insert(0) += 1;
            Ok(t.weights)
        };
        let float = |w: Weights<'a>, name: &str| w.as_f32().ok_or(format!("{name} is not float32"));
        let mut layers = Vec::new();
        for i in 0..config.layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                q: tensor(&format!("{p}.self_attn.q_proj.weight"), &[d, d])?,
                k: tensor(&format!("{p}.self_attn.k_proj.weight"), &[d, d])?,
                v: tensor(&format!("{p}.self_attn.v_proj.weight"), &[d, d])?,
                o: tensor(&format!("{p}.self_attn.o_proj.weight"), &[d, d])?,
                gate: tensor(&format!("{p}.mlp.gate_proj.weight"), &[ff, d])?,
                up: tensor(&format!("{p}.mlp.up_proj.weight"), &[ff, d])?,
                down: tensor(&format!("{p}.mlp.down_proj.weight"), &[d, ff])?,
                attn_norm: float(tensor(&format!("{p}.input_layernorm.weight"), &[d])?, "input_layernorm")?,
                mlp_norm: float(tensor(&format!("{p}.post_attention_layernorm.weight"), &[d])?, "post_attention_layernorm")?,
            });
        }
        let embed = tensor("model.embed_tokens.weight", &[vocab, d])?;
        let norm = float(tensor("model.norm.weight", &[d])?, "model.norm")?;
        let head = tensor("lm_head.weight", &[vocab, d])?;
        let half = config.d / config.heads / 2;
        // Rounded to float32 as Hugging Face's inv_freq is, so the angles match its.
        let inv_freq = (0..half).map(|j| (1.0 / config.theta.powf((2 * j) as f64 / (2 * half) as f64)) as f32).collect();
        Ok(Model { config, embed, layers, norm, head, inv_freq, kinds })
    }

    /// Feeds `ids` on top of the cache and returns the logits at the last position, or at every position with `all`.
    pub fn forward(&self, ids: &[u32], cache: &mut Cache, all: bool) -> Vec<f32> {
        self.forward_hidden(ids, cache, all, |_| {})
    }

    /// `forward`, giving `hidden` the hidden states of the fed positions, [positions, d], before the first layer and
    /// after each layer.
    // Generic rather than dyn FnMut: with dyn, decoding took about 2 ms more a token in tools/bench (int8, relaxed SIMD,
    // headless Chromium 156 on an M5, 2026-11-24).
    pub fn forward_hidden(&self, ids: &[u32], cache: &mut Cache, all: bool, mut hidden: impl FnMut(&[f32])) -> Vec<f32> {
        let c = &self.config;
        let (n, d, heads) = (ids.len(), c.d, c.heads);
        let hd = d / heads;
        let half = hd / 2;
        let past = cache.length;
        let mut x = vec![0f32; n * d];
        for (r, &id) in ids.iter().enumerate() {
            linear::row_of(&self.embed, id as usize, d, &mut x[r * d..(r + 1) * d]);
        }
        hidden(&x);
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        for r in 0..n {
            for j in 0..half {
                let angle = (past + r) as f32 * self.inv_freq[j];
                cos[r * half + j] = angle.cos();
                sin[r * half + j] = angle.sin();
            }
        }
        let rope = |t: &mut [f32]| {
            for r in 0..n {
                for h in 0..heads {
                    let v = &mut t[r * d + h * hd..r * d + (h + 1) * hd];
                    for j in 0..half {
                        let (a, b) = (v[j], v[j + half]);
                        let (co, si) = (cos[r * half + j], sin[r * half + j]);
                        v[j] = a * co - b * si;
                        v[j + half] = b * co + a * si;
                    }
                }
            }
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut scores = vec![0f32; past + n];
        for (li, l) in self.layers.iter().enumerate() {
            let mut h = x.clone();
            rms_norm(&mut h, l.attn_norm, c.eps);
            let mut q = linear::linear_rows(&h, &l.q, None, n, d, d);
            let mut k = linear::linear_rows(&h, &l.k, None, n, d, d);
            let v = linear::linear_rows(&h, &l.v, None, n, d, d);
            rope(&mut q);
            rope(&mut k);
            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            let (ks, vs) = (&cache.k[li], &cache.v[li]);
            let mut att = vec![0f32; n * d];
            for r in 0..n {
                let upto = past + r + 1;
                for hh in 0..heads {
                    let qv = &q[r * d + hh * hd..r * d + (hh + 1) * hd];
                    for t in 0..upto {
                        scores[t] = ops::dot(qv, &ks[t * d + hh * hd..t * d + (hh + 1) * hd]);
                    }
                    ops::softmax(&mut scores[..upto], scale);
                    let out = &mut att[r * d + hh * hd..r * d + (hh + 1) * hd];
                    for t in 0..upto {
                        ops::add_scaled(out, &vs[t * d + hh * hd..t * d + (hh + 1) * hd], scores[t]);
                    }
                }
            }
            let o = linear::linear_rows(&att, &l.o, None, n, d, d);
            ops::add(&mut x, &o);
            let mut h = x.clone();
            rms_norm(&mut h, l.mlp_norm, c.eps);
            let mut g = linear::linear_rows(&h, &l.gate, None, n, d, c.ff);
            let u = linear::linear_rows(&h, &l.up, None, n, d, c.ff);
            ops::silu(&mut g);
            for (a, b) in g.iter_mut().zip(&u) {
                *a *= b;
            }
            let down = linear::linear_rows(&g, &l.down, None, n, c.ff, d);
            ops::add(&mut x, &down);
            hidden(&x);
        }
        cache.length += n;
        let rows = if all { n } else { 1 };
        let mut last = x[(n - rows) * d..].to_vec();
        rms_norm(&mut last, self.norm, c.eps);
        linear::linear_rows(&last, &self.head, None, rows, d, c.vocab)
    }
}
