//! The encoder in chunks of the file's stream.chunk subsampled frames (16, 0.64 s), as it was trained and as model.py streams
//! it: attention sees the whole current chunk and the stream.left (4) chunks before it, and RoPE counts
//! positions from the start of the utterance. The depthwise convolution sees only the past, so keeping the last taps - 1
//! GLU outputs of each block gives what the whole utterance at once would. The log-mel and subsampling of a chunk read only
//! the audio it needs; one subsampled frame reads 7 log-mel frames, so 3 log-mel frames at each border are computed twice.
use chibi_core::linear::accumulate;
use chibi_core::ops::{add, add_scaled, argmax, glu, log_softmax, silu, softmax};
use serde_json::json;

use crate::fbank::{HOP, WIN};
use crate::model::{Block, Model, rope_table, rotate};
use crate::search::ctc_greedy;

/// The K (after RoPE) and V of the past frames [frames, d], and the last GLU outputs [taps - 1, d].
struct LayerState {
    k: Vec<f32>,
    v: Vec<f32>,
    conv: Vec<f32>,
}

/// What is kept of one utterance between its chunks, so that a chunk is read once, when its audio arrives: each block's
/// state, the RoPE angles of the positions so far, and the two CTC heads' best token of every frame read.
pub struct Streamed {
    states: Vec<LayerState>,
    table: (Vec<f32>, Vec<f32>),
    /// The subsampled frames read.
    pub frames: usize,
    kana: Vec<usize>,
    text: Vec<usize>,
}

impl Model<'_> {
    fn stream_attention(&self, block: &Block, x: &[f32], rows: usize, p0: usize, state: &mut LayerState,
                        table: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let d = self.c.d;
        let heads = self.c.heads;
        let width = d / heads;
        let qkv = block.qkv.apply(&block.attn_norm.of(x), rows);
        let past = state.k.len() / d;
        let mut q = vec![0f32; rows * d];
        for t in 0..rows {
            let mut k = vec![0f32; d];
            for h in 0..heads {
                let base = t * 3 * d + h * width;
                rotate(&qkv[base..base + width], p0 + t, table, &mut q[t * d + h * width..t * d + (h + 1) * width]);
                rotate(&qkv[base + d..base + d + width], p0 + t, table, &mut k[h * width..(h + 1) * width]);
            }
            state.k.extend_from_slice(&k);
            state.v.extend_from_slice(&qkv[t * 3 * d + 2 * d..t * 3 * d + 3 * d]);
        }
        let m = past + rows;
        let scale = 1.0 / (width as f32).sqrt();
        let mut mixed = vec![0f32; rows * d];
        let (mut qh, mut kt, mut vh) = (vec![0f32; rows * width], vec![0f32; width * m], vec![0f32; m * width]);
        let mut scores = vec![0f32; rows * m];
        let mut out = vec![0f32; rows * width];
        for h in 0..heads {
            for t in 0..rows {
                qh[t * width..(t + 1) * width].copy_from_slice(&q[t * d + h * width..t * d + (h + 1) * width]);
            }
            for s in 0..m {
                for i in 0..width {
                    kt[i * m + s] = state.k[s * d + h * width + i];
                }
                vh[s * width..(s + 1) * width].copy_from_slice(&state.v[s * d + h * width..s * d + (h + 1) * width]);
            }
            scores.fill(0.0);
            accumulate(&qh, &kt, rows, width, m, &mut scores);
            for row in scores.chunks_exact_mut(m) {
                softmax(row, scale);
            }
            out.fill(0.0);
            accumulate(&scores, &vh, rows, m, width, &mut out);
            for t in 0..rows {
                mixed[t * d + h * width..t * d + (h + 1) * width].copy_from_slice(&out[t * width..(t + 1) * width]);
            }
        }
        let keep = self.c.left * self.c.chunk;
        if m > keep {
            state.k.drain(..(m - keep) * d);
            state.v.drain(..(m - keep) * d);
        }
        block.out.apply(&mixed, rows)
    }

    fn stream_conv(&self, block: &Block, x: &[f32], rows: usize, state: &mut LayerState) -> Vec<f32> {
        let d = self.c.d;
        let taps = self.c.kernel;
        let g = glu(&block.conv_up.apply(&block.conv_norm.of(x), rows), rows, d);
        let mut ext = std::mem::take(&mut state.conv);
        ext.extend_from_slice(&g);
        let mut y = Vec::with_capacity(rows * d);
        for _ in 0..rows {
            y.extend_from_slice(block.depthwise_b);
        }
        for (k, wk) in block.depthwise.chunks_exact(d).enumerate() {
            for t in 0..rows {
                let (ys, xs) = (&mut y[t * d..(t + 1) * d], &ext[(t + k) * d..(t + k + 1) * d]);
                for ((yv, xv), wv) in ys.iter_mut().zip(xs).zip(wk) {
                    *yv += xv * wv;
                }
            }
        }
        state.conv = ext[rows * d..].to_vec();
        debug_assert_eq!(state.conv.len(), (taps - 1) * d);
        block.conv_norm2.apply(&mut y);
        silu(&mut y);
        block.conv_down.apply(&y, rows)
    }

    /// The utterance chunk by chunk, as JSON: {kana, ctc, frames, chunks}, where kana and ctc are the two CTC heads' greedy
    /// texts and each chunk has its rows and the milliseconds of each stage.
    pub fn stream(&self, samples: &[f32], now: &dyn Fn() -> f64) -> serde_json::Value {
        self.stream_with(samples, now, &mut |_| {})
    }

    /// `stream`, giving `encoded` each chunk's encoder output [rows, d], for the check.
    pub fn stream_with(&self, samples: &[f32], now: &dyn Fn() -> f64, encoded: &mut dyn FnMut(&[f32])) -> serde_json::Value {
        if samples.len() < WIN {
            return json!({"kana": "", "frames": 0, "chunks": []});
        }
        let total = stream_frames(samples.len());
        let mut streamed = self.streamed();
        let mut chunks = Vec::new();
        while streamed.frames < total {
            let end = (streamed.frames + self.c.chunk).min(total);
            chunks.push(self.stream_chunk(&mut streamed, samples, end, now, encoded));
        }
        let (kana, ctc) = self.stream_texts(&streamed);
        json!({"kana": kana, "ctc": ctc, "frames": total, "chunks": chunks})
    }

    /// An utterance of which nothing has been read yet.
    pub fn streamed(&self) -> Streamed {
        let d = self.c.d;
        Streamed {
            states: (0..self.blocks.len())
                .map(|_| LayerState { k: Vec::new(), v: Vec::new(), conv: vec![0f32; (self.c.kernel - 1) * d] }).collect(),
            table: (Vec::new(), Vec::new()),
            frames: 0,
            kana: Vec::new(),
            text: Vec::new(),
        }
    }

    /// Reads every whole chunk that `samples`, the utterance from its start to now, hold past what `streamed` has read,
    /// and says whether there was one. A chunk reads no audio after its own, so the chunks read this way are the ones
    /// `stream` reads out of the whole utterance.
    pub fn stream_arrived(&self, streamed: &mut Streamed, samples: &[f32], now: &dyn Fn() -> f64,
                          encoded: &mut dyn FnMut(&[f32])) -> bool {
        let before = streamed.frames;
        while stream_frames(samples.len()) >= streamed.frames + self.c.chunk {
            let end = streamed.frames + self.c.chunk;
            self.stream_chunk(streamed, samples, end, now, encoded);
        }
        streamed.frames > before
    }

    /// Reads the subsampled frames from where `streamed` stopped up to `end`, out of the utterance's `samples` from its
    /// start, and gives the milliseconds of each stage. `encoded` gets the encoder's output [rows, d].
    fn stream_chunk(&self, streamed: &mut Streamed, samples: &[f32], end: usize, now: &dyn Fn() -> f64,
                        encoded: &mut dyn FnMut(&[f32])) -> serde_json::Value {
        let start = streamed.frames;
        let half = self.c.d / self.c.heads / 2;
        // A position's angles do not depend on how many positions the table holds, so a table that grows gives what one
        // made for the whole utterance would.
        if streamed.table.0.len() < end * half {
            streamed.table = rope_table((2 * end).max(self.c.chunk), half);
        }
        let t0 = now();
        let (f0, f1) = (4 * start, 4 * (end - 1) + 7);
        let (feats, n) = self.fbank.features(&samples[f0 * HOP..(f1 - 1) * HOP + WIN]);
        let t_fbank = now();
        let (mut x, rows) = self.subsample(&feats, n);
        debug_assert_eq!(rows, end - start);
        let t_sub = now();
        for (block, state) in self.blocks.iter().zip(streamed.states.iter_mut()) {
            let f = block.ff1.apply(&x, rows);
            add_scaled(&mut x, &f, 0.5);
            let a = self.stream_attention(block, &x, rows, start, state, &streamed.table);
            add(&mut x, &a);
            let c = self.stream_conv(block, &x, rows, state);
            add(&mut x, &c);
            let f = block.ff2.apply(&x, rows);
            add_scaled(&mut x, &f, 0.5);
        }
        self.norm.apply(&mut x);
        let t_enc = now();
        encoded(&x);
        streamed.kana.extend(self.kana_logits(&x, rows).chunks_exact(self.c.n_tokens).map(argmax));
        let mut lp = self.text_logits(&x, rows);
        for row in lp.chunks_exact_mut(self.c.n_text) {
            log_softmax(row);
        }
        streamed.text.extend(lp.chunks_exact(self.c.n_text).map(argmax));
        let t_heads = now();
        streamed.frames = end;
        json!({"rows": rows, "fbank": t_fbank - t0, "subsample": t_sub - t_fbank, "encoder": t_enc - t_sub,
               "heads": t_heads - t_enc, "total": t_heads - t0})
    }

    /// The two CTC heads' greedy texts of what `streamed` has read: the reading and the text to show.
    pub fn stream_texts(&self, streamed: &Streamed) -> (String, String) {
        (ctc_greedy(&streamed.kana).iter().map(|&c| self.tokens[c as usize].as_str()).collect(),
         ctc_greedy(&streamed.text).iter().map(|&c| self.shown[c as usize].as_str()).collect())
    }
}

/// The subsampled frames in `samples` samples: a log-mel frame every HOP, then two convolutions of 3 taps and stride 2.
fn stream_frames(samples: usize) -> usize {
    if samples < WIN {
        return 0;
    }
    let frames = (samples - WIN) / HOP + 1;
    let t1 = if frames >= 3 { (frames - 3) / 2 + 1 } else { 0 };
    if t1 >= 3 { (t1 - 3) / 2 + 1 } else { 0 }
}
