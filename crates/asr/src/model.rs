//! The weights of model.py's ChibiASR and its encoder over a whole utterance, without an attention mask: subsampling, the
//! Conformer blocks and the two CTC heads. The decoder is in decoder.rs.
use std::collections::HashMap;

use chibi_core::gguf::{Gguf, Tensor, shape_text};
use chibi_core::linear::{accumulate, linear_rows};
use chibi_core::ops::{add, add_scaled, gelu, glu, layer_norm, normed, silu, softmax};
use chibi_core::weights::Weights;

use crate::fbank::{Fbank, N_MELS};
use crate::layout;

pub struct Linear<'a> {
    pub w: Weights<'a>,
    pub b: Option<&'a [f32]>,
    pub inputs: usize,
    pub outputs: usize,
}

impl Linear<'_> {
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        linear_rows(x, &self.w, self.b, rows, self.inputs, self.outputs)
    }
}

pub struct Norm<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
}

impl Norm<'_> {
    pub fn apply(&self, x: &mut [f32]) {
        layer_norm(x, self.w, self.b);
    }

    pub fn of(&self, x: &[f32]) -> Vec<f32> {
        normed(x, self.w, self.b)
    }
}

pub struct FeedForward<'a> {
    pub norm: Norm<'a>,
    pub up: Linear<'a>,
    pub down: Linear<'a>,
}

impl FeedForward<'_> {
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.up.apply(&self.norm.of(x), rows);
        silu(&mut h);
        self.down.apply(&h, rows)
    }
}

pub struct Block<'a> {
    pub(crate) ff1: FeedForward<'a>,
    pub(crate) attn_norm: Norm<'a>,
    pub(crate) qkv: Linear<'a>,
    pub(crate) out: Linear<'a>,
    pub(crate) conv_norm: Norm<'a>,
    pub(crate) conv_up: Linear<'a>,
    /// [taps, channels], turned from the file's [channels, taps] when the model is read.
    pub(crate) depthwise: Vec<f32>,
    pub(crate) depthwise_b: &'a [f32],
    pub(crate) conv_norm2: Norm<'a>,
    pub(crate) conv_down: Linear<'a>,
    pub(crate) ff2: FeedForward<'a>,
}

pub struct Config {
    pub d: usize,
    pub heads: usize,
    pub kernel: usize,
    pub layers: usize,
    pub dec_layers: usize,
    pub n_tokens: usize,
    pub n_text: usize,
    pub qk_norm: bool,
    pub w_ctc: f64,
    pub b_len: f64,
    /// Samples of silence `recognize` puts before and after the audio.
    pub pad: usize,
    pub beam: usize,
    pub length_ratio: f32,
    pub min_length: usize,
    pub ctc_beam: usize,
    pub ctc_top: usize,
    pub blank_skip: f64,
    pub unaligned_ctc: f64,
    pub chunk: usize,
    pub left: usize,
}

pub struct Model<'a> {
    pub c: Config,
    pub fbank: Fbank,
    /// [9, channels], turned from the file's [channels, 9] when the model is read.
    conv1: Vec<f32>,
    conv1_b: &'a [f32],
    conv2: Linear<'a>,
    sub_out: Linear<'a>,
    channels: usize,
    pub(crate) blocks: Vec<Block<'a>>,
    pub(crate) norm: Norm<'a>,
    head: Weights<'a>,
    head_b: &'a [f32],
    text_head: Weights<'a>,
    text_head_b: &'a [f32],
    pub decoder: crate::decoder::Decoder<'a>,
    pub tokens: Vec<String>,
    pub shown: Vec<String>,
    /// How many tensors are stored in each kind.
    pub kinds: HashMap<&'static str, usize>,
}

pub struct Lookup<'g, 'a> {
    pub tensors: &'g HashMap<String, Tensor<'a>>,
}

impl<'a> Lookup<'_, 'a> {
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Weights<'a>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}"))?;
        if t.shape != shape {
            return Err(format!("{name} has shape {}, expected {}", shape_text(&t.shape), shape_text(shape)));
        }
        Ok(t.weights)
    }

    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<&'a [f32], String> {
        self.tensor(name, shape)?.as_f32().ok_or_else(|| format!("{name} is not float32"))
    }

    /// A matrix stored as [outputs, inputs], and its bias.
    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear<'a>, String> {
        Ok(Linear {
            w: self.tensor(&format!("{name}.weight"), &[outputs, inputs])?,
            b: Some(self.f32(&format!("{name}.bias"), &[outputs])?),
            inputs,
            outputs,
        })
    }

    pub fn norm(&self, name: &str, d: usize) -> Result<Norm<'a>, String> {
        Ok(Norm { w: self.f32(&format!("{name}.weight"), &[d])?, b: self.f32(&format!("{name}.bias"), &[d])? })
    }

    pub fn ff(&self, name: &str, d: usize, ff: usize) -> Result<FeedForward<'a>, String> {
        Ok(FeedForward {
            norm: self.norm(&format!("{name}.norm"), d)?,
            up: self.linear(&format!("{name}.up"), d, ff)?,
            down: self.linear(&format!("{name}.down"), ff, d)?,
        })
    }
}

/// RoPE's cos and sin, [positions, half]. The angles are made in float32, as model.py's rope makes them.
pub fn rope_table(positions: usize, half: usize) -> (Vec<f32>, Vec<f32>) {
    let freqs: Vec<f32> = (0..half).map(|i| 1.0 / 10000f32.powf(i as f32 / half as f32)).collect();
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for p in 0..positions {
        for f in &freqs {
            let angle = f64::from(p as f32 * f);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// One head's values, whose first and second halves are rotated together by the angles of position `p`.
#[inline]
pub fn rotate(x: &[f32], p: usize, table: &(Vec<f32>, Vec<f32>), out: &mut [f32]) {
    let half = x.len() / 2;
    let (cos, sin) = (&table.0[p * half..(p + 1) * half], &table.1[p * half..(p + 1) * half]);
    for i in 0..half {
        let (a, b) = (x[i], x[half + i]);
        out[i] = a * cos[i] - b * sin[i];
        out[half + i] = a * sin[i] + b * cos[i];
    }
}

/// A [rows, columns] float32 matrix as [columns, rows].
fn transposed(m: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut out = vec![0f32; m.len()];
    for r in 0..rows {
        for c in 0..columns {
            out[c * rows + r] = m[r * columns + c];
        }
    }
    out
}

impl<'a> Model<'a> {
    pub fn new(g: &Gguf<'a>) -> Result<Model<'a>, String> {
        g.require_layout(layout::ARCH, layout::LAYOUT)?;
        let int = |name: &str| g.usize(&layout::key(name));
        let float = |name: &str| g.f64(&layout::key(name));
        let (layers, dec_layers) = (int("network.encoder_layers")?, int("network.decoder_layers")?);
        g.require_tensors(&layout::tensors(layers, dec_layers))?;
        layout::require_fixed(g)?;
        let tokens = g.strings(&layout::key("kana_tokens"))?;
        let text_tokens = g.strings(&layout::key("text_tokens"))?;
        let sample_rate = int("audio.sample_rate")? as f64;
        let c = Config {
            d: int("network.d")?,
            heads: int("network.heads")?,
            kernel: int("network.kernel")?,
            layers,
            dec_layers,
            n_tokens: tokens.len(),
            n_text: text_tokens.len(),
            qk_norm: true,
            w_ctc: float("decoding.w_ctc")?,
            b_len: float("decoding.b_len")?,
            pad: (float("decoding.pad")? * sample_rate).round() as usize,
            beam: int("decoding.beam")?,
            length_ratio: float("decoding.length_ratio")? as f32,
            min_length: int("decoding.min_length")?,
            ctc_beam: int("decoding.ctc_beam")?,
            ctc_top: int("decoding.ctc_top")?,
            blank_skip: float("decoding.blank_skip")?,
            unaligned_ctc: float("decoding.unaligned_ctc")?,
            chunk: int("stream.chunk")?,
            left: int("stream.left")?,
        };
        let ff = int("network.ff")?;
        let l = Lookup { tensors: &g.tensors };
        let d = c.d;
        let channels = int("network.subsample_channels")?;
        let f2 = ((N_MELS - 3) / 2 + 1 - 3) / 2 + 1;
        let blocks = (0..c.layers).map(|k| {
            let p = format!("blocks.{k}");
            Ok(Block {
                ff1: l.ff(&format!("{p}.ff1"), d, ff)?,
                attn_norm: l.norm(&format!("{p}.attn.norm"), d)?,
                qkv: l.linear(&format!("{p}.attn.qkv"), d, 3 * d)?,
                out: l.linear(&format!("{p}.attn.out"), d, d)?,
                conv_norm: l.norm(&format!("{p}.conv.norm"), d)?,
                conv_up: l.linear(&format!("{p}.conv.up"), d, 2 * d)?,
                depthwise: transposed(l.f32(&format!("{p}.conv.depthwise.weight"), &[d, c.kernel])?, d, c.kernel),
                depthwise_b: l.f32(&format!("{p}.conv.depthwise.bias"), &[d])?,
                conv_norm2: l.norm(&format!("{p}.conv.norm2"), d)?,
                conv_down: l.linear(&format!("{p}.conv.down"), d, d)?,
                ff2: l.ff(&format!("{p}.ff2"), d, ff)?,
            })
        }).collect::<Result<Vec<_>, String>>()?;
        let mut shown: Vec<String> = text_tokens.clone();
        shown[0] = String::new();
        shown[1] = g.str(&layout::key("unknown"))?.to_owned();
        let mut kinds = HashMap::new();
        for t in g.tensors.values() {
            *kinds.entry(t.weights.kind()).or_insert(0) += 1;
        }
        Ok(Model {
            fbank: Fbank::new(l.f32("fbank.mean", &[N_MELS])?, l.f32("fbank.std", &[N_MELS])?),
            conv1: transposed(l.f32("subsample.conv1.weight", &[channels, 9])?, channels, 9),
            conv1_b: l.f32("subsample.conv1.bias", &[channels])?,
            conv2: l.linear("subsample.conv2", 9 * channels, channels)?,
            sub_out: l.linear("subsample.out", f2 * channels, d)?,
            channels,
            blocks,
            norm: l.norm("norm", d)?,
            head: l.tensor("head.weight", &[c.n_tokens, d])?,
            head_b: l.f32("head.bias", &[c.n_tokens])?,
            text_head: l.tensor("text_head.weight", &[c.n_text, d])?,
            text_head_b: l.f32("text_head.bias", &[c.n_text])?,
            decoder: crate::decoder::Decoder::new(&l, &c, ff)?,
            tokens,
            shown,
            kinds,
            c,
        })
    }

    /// log-mel [frames, 80] -> [T', d] and T'. The second convolution runs on 16 of its output frames at a time, over only
    /// the first convolution's rows those frames read, so that a long utterance's patches are never held whole.
    pub fn subsample(&self, feats: &[f32], frames: usize) -> (Vec<f32>, usize) {
        let ch = self.channels;
        let f1 = (N_MELS - 3) / 2 + 1;
        let f2 = (f1 - 3) / 2 + 1;
        let t1 = if frames >= 3 { (frames - 3) / 2 + 1 } else { 0 };
        let t2 = if t1 >= 3 { (t1 - 3) / 2 + 1 } else { 0 };
        let d = self.c.d;
        let mut out = vec![0f32; t2 * d];
        const CHUNK: usize = 16;
        let mut start = 0;
        while start < t2 {
            let end = (start + CHUNK).min(t2);
            let (r0, r1) = (2 * start, 2 * (end - 1) + 3);
            let rows1 = (r1 - r0) * f1;
            let mut patch1 = vec![0f32; rows1 * 9];
            for t in r0..r1 {
                for f in 0..f1 {
                    let p = &mut patch1[((t - r0) * f1 + f) * 9..][..9];
                    for a in 0..3 {
                        for b in 0..3 {
                            p[a * 3 + b] = feats[(2 * t + a) * N_MELS + 2 * f + b];
                        }
                    }
                }
            }
            let mut h1 = Vec::with_capacity(rows1 * ch);
            for _ in 0..rows1 {
                h1.extend_from_slice(self.conv1_b);
            }
            accumulate(&patch1, &self.conv1, rows1, 9, ch, &mut h1);
            gelu(&mut h1);
            let rows2 = (end - start) * f2;
            let mut patch2 = vec![0f32; rows2 * 9 * ch];
            for t in start..end {
                for f in 0..f2 {
                    let p = &mut patch2[((t - start) * f2 + f) * 9 * ch..][..9 * ch];
                    for a in 0..3 {
                        for b in 0..3 {
                            let at = ((2 * t + a - r0) * f1 + 2 * f + b) * ch;
                            p[(a * 3 + b) * ch..(a * 3 + b + 1) * ch].copy_from_slice(&h1[at..at + ch]);
                        }
                    }
                }
            }
            let mut h2 = self.conv2.apply(&patch2, rows2);
            gelu(&mut h2);
            let y = self.sub_out.apply(&h2, end - start);
            out[start * d..end * d].copy_from_slice(&y);
            start = end;
        }
        (out, t2)
    }

    fn attention(&self, block: &Block, x: &[f32], rows: usize, table: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let d = self.c.d;
        let heads = self.c.heads;
        let width = d / heads;
        let qkv = block.qkv.apply(&block.attn_norm.of(x), rows);
        let scale = 1.0 / (width as f32).sqrt();
        let mut mixed = vec![0f32; rows * d];
        let (mut q, mut kt, mut v) = (vec![0f32; rows * width], vec![0f32; width * rows], vec![0f32; rows * width]);
        let mut k = vec![0f32; width];
        let mut scores = vec![0f32; rows * rows];
        let mut out = vec![0f32; rows * width];
        for h in 0..heads {
            for t in 0..rows {
                let base = t * 3 * d + h * width;
                rotate(&qkv[base..base + width], t, table, &mut q[t * width..(t + 1) * width]);
                rotate(&qkv[base + d..base + d + width], t, table, &mut k);
                for (i, kv) in k.iter().enumerate() {
                    kt[i * rows + t] = *kv;
                }
                v[t * width..(t + 1) * width].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + width]);
            }
            scores.fill(0.0);
            accumulate(&q, &kt, rows, width, rows, &mut scores);
            for row in scores.chunks_exact_mut(rows) {
                softmax(row, scale);
            }
            out.fill(0.0);
            accumulate(&scores, &v, rows, rows, width, &mut out);
            for t in 0..rows {
                mixed[t * d + h * width..t * d + (h + 1) * width].copy_from_slice(&out[t * width..(t + 1) * width]);
            }
        }
        block.out.apply(&mixed, rows)
    }

    fn conv_module(&self, block: &Block, x: &[f32], rows: usize) -> Vec<f32> {
        let d = self.c.d;
        let taps = self.c.kernel;
        let g = glu(&block.conv_up.apply(&block.conv_norm.of(x), rows), rows, d);
        // The depthwise convolution sees only the past, as if taps - 1 zeros were padded on the left.
        let mut y = Vec::with_capacity(rows * d);
        for _ in 0..rows {
            y.extend_from_slice(block.depthwise_b);
        }
        for (k, wk) in block.depthwise.chunks_exact(d).enumerate() {
            let back = taps - 1 - k;
            for t in back..rows {
                let (ys, xs) = (&mut y[t * d..(t + 1) * d], &g[(t - back) * d..(t - back + 1) * d]);
                for ((yv, xv), wv) in ys.iter_mut().zip(xs).zip(wk) {
                    *yv += xv * wv;
                }
            }
        }
        block.conv_norm2.apply(&mut y);
        silu(&mut y);
        block.conv_down.apply(&y, rows)
    }

    /// The subsampled x [rows, d] through every block and the last norm.
    pub fn blocks(&self, mut x: Vec<f32>, rows: usize) -> Vec<f32> {
        let table = rope_table(rows, self.c.d / self.c.heads / 2);
        for block in &self.blocks {
            let f = block.ff1.apply(&x, rows);
            add_scaled(&mut x, &f, 0.5);
            let a = self.attention(block, &x, rows, &table);
            add(&mut x, &a);
            let c = self.conv_module(block, &x, rows);
            add(&mut x, &c);
            let f = block.ff2.apply(&x, rows);
            add_scaled(&mut x, &f, 0.5);
        }
        self.norm.apply(&mut x);
        x
    }

    pub fn kana_logits(&self, x: &[f32], rows: usize) -> Vec<f32> {
        linear_rows(x, &self.head, Some(self.head_b), rows, self.c.d, self.c.n_tokens)
    }

    pub fn text_logits(&self, x: &[f32], rows: usize) -> Vec<f32> {
        linear_rows(x, &self.text_head, Some(self.text_head_b), rows, self.c.d, self.c.n_text)
    }
}
