//! One utterance from audio to text, choosing among candidates as the chibi-asr repository's recognize does.
//!
//! The audio is read with the file's decoding.pad seconds of silence before and after it. The candidates are the decoder's beam search results, the display CTC's greedy text and its prefix beam search results,
//! in that order, with equal texts merged into the first. Each scores its decoder log-likelihood, plus w_ctc times its CTC
//! log-probability, plus b_len times its length, and the highest wins. A candidate the CTC cannot align gets a CTC log-probability of -1e9. The decoder's
//! greedy text is left out of the candidates, which did not change the error rate.
use chibi_core::ops::{argmax, log_softmax};
use serde_json::json;

use crate::decoder::Tree;
use crate::model::{Model, rope_table};
use crate::search::{beam_search, ctc_greedy, ctc_log_likelihood, prefix_beam};


/// Milliseconds per stage.
#[derive(Default, Clone, Copy)]
pub struct Times {
    pub fbank: f64,
    pub encoder: f64,
    pub heads: f64,
    pub prefix: f64,
    pub cross: f64,
    pub beam: f64,
    pub score: f64,
}

pub struct Candidate {
    pub text: String,
    pub dec: f64,
    pub ctc: f64,
    pub len: usize,
    pub source: String,
}

/// Row-major tensors: features [frames, 80], subsampled and encoded [T, d], kana_log_probs [T, kana tokens], and
/// decoder_first, the decoder's log-probabilities for the first token, [text tokens].
pub struct Stages {
    pub features: Vec<f32>,
    pub subsampled: Vec<f32>,
    pub encoded: Vec<f32>,
    pub kana_log_probs: Vec<f32>,
    pub decoder_first: Vec<f32>,
}

pub struct Output {
    pub kana: String,
    pub ctc: String,
    pub beam: Vec<(String, f32)>,
    pub prefix: Vec<(String, f64)>,
    pub cands: Vec<Candidate>,
    pub sel: String,
    pub frames: usize,
    pub times: Times,
    /// The decoder tree's nodes, those computed in the beam search, and those computed afterwards for the candidates.
    pub nodes: (usize, usize, usize),
}

impl Output {
    pub fn to_json(&self) -> serde_json::Value {
        let t = &self.times;
        json!({
            "kana": self.kana,
            "ctc": self.ctc,
            "beam": self.beam.iter().map(|(s, v)| json!([s, v])).collect::<Vec<_>>(),
            "prefix": self.prefix.iter().map(|(s, v)| json!([s, v])).collect::<Vec<_>>(),
            "cands": self.cands.iter().map(|c| json!([c.text, c.dec, c.ctc, c.len, c.source])).collect::<Vec<_>>(),
            "sel": self.sel,
            "frames": self.frames,
            "nodes": [self.nodes.0, self.nodes.1, self.nodes.2],
            "time": {"fbank": t.fbank, "encoder": t.encoder, "heads": t.heads, "prefix": t.prefix, "cross": t.cross,
                     "beam": t.beam, "score": t.score},
        })
    }
}

impl Model<'_> {
    /// The audio with decoding.pad seconds of silence on each side. Without the silence, on audio cut tightly around speech
    /// both CTC heads often write nothing and the rescoring takes the empty text. `stream` reads the audio as it is.
    fn padded(&self, samples: &[f32]) -> Vec<f32> {
        let pad = self.c.pad;
        let mut padded = vec![0.0; samples.len() + 2 * pad];
        padded[pad..pad + samples.len()].copy_from_slice(samples);
        padded
    }

    fn text(&self, tokens: &[u32]) -> String {
        tokens.iter().map(|&c| self.shown[c as usize].as_str()).collect()
    }

    /// 16 kHz audio in -1..1; `now` is a clock in milliseconds.
    pub fn recognize(&self, samples: &[f32], now: &dyn Fn() -> f64) -> Output {
        let mut times = Times::default();
        let start = now();
        let padded = self.padded(samples);
        let (feats, frames) = self.fbank.features(&padded);
        drop(padded);
        let t_fbank = now();
        times.fbank = t_fbank - start;
        let (x, t) = self.subsample(&feats, frames);
        drop(feats);
        let mut out = Output {
            kana: String::new(), ctc: String::new(), beam: Vec::new(), prefix: Vec::new(), cands: Vec::new(),
            sel: String::new(), frames: t, times, nodes: (0, 0, 0),
        };
        // Audio under about 1,500 samples leaves no frame after subsampling, and the encoder's attention panics on zero rows.
        if t == 0 {
            return out;
        }
        let enc = self.blocks(x, t);
        let t_enc = now();
        out.times.encoder = t_enc - t_fbank;
        let v = self.c.n_text;
        let kana_logits = self.kana_logits(&enc, t);
        let best: Vec<usize> = kana_logits.chunks_exact(self.c.n_tokens).map(argmax).collect();
        out.kana = ctc_greedy(&best).iter().map(|&c| self.tokens[c as usize].as_str()).collect();
        let mut lp = self.text_logits(&enc, t);
        for row in lp.chunks_exact_mut(v) {
            log_softmax(row);
        }
        let best: Vec<usize> = lp.chunks_exact(v).map(argmax).collect();
        let greedy = ctc_greedy(&best);
        out.ctc = self.text(&greedy);
        let t_heads = now();
        out.times.heads = t_heads - t_enc;
        let prefix = prefix_beam(&lp, t, v, self.c.ctc_beam, self.c.ctc_top, self.c.blank_skip);
        out.prefix = prefix.iter().map(|(q, s)| (self.text(q), *s)).collect();
        let t_prefix = now();
        out.times.prefix = t_prefix - t_heads;
        let dec = &self.decoder;
        let mem = dec.memory(&enc, t);
        let limit = ((t as f32 * self.c.length_ratio) as usize).max(self.c.min_length);
        let longest = prefix.iter().map(|(q, _)| q.len()).chain([greedy.len()]).max().unwrap_or(0);
        let table = rope_table(limit.max(longest) + 2, self.c.d / self.c.heads / 2);
        let t_cross = now();
        out.times.cross = t_cross - t_prefix;
        let mut tree = Tree::new(dec.layers(), self.c.d);
        // The CTC candidates go into the tree before the beam search, so that when it computes one of their nodes it also
        // writes the log-probabilities of their children.
        let mut listed: Vec<(u32, String)> = Vec::new();
        let ctc_nodes: Vec<(u32, String)> = std::iter::once((tree.insert(&greedy), "ctc".to_string()))
            .chain(prefix.iter().enumerate().map(|(j, (q, _))| (tree.insert(q), format!("ctcb{j}"))))
            .collect();
        let beams = beam_search(dec, &mut tree, &mem, &table, limit, self.c.beam);
        let beam_computed = tree.nodes.iter().filter(|n| n.computed).count();
        out.beam = beams.iter().map(|f| (self.text(&tree.tokens(f.node)), f.score)).collect();
        let t_beam = now();
        out.times.beam = t_beam - t_cross;
        for (j, f) in beams.iter().enumerate() {
            listed.push((f.node, format!("attb{j}")));
        }
        listed.extend(ctc_nodes);
        let mut cands: Vec<(u32, String)> = Vec::new();
        for (node, source) in listed {
            if let Some(c) = cands.iter_mut().find(|c| c.0 == node) {
                c.1 = format!("{}+{source}", c.1);
            } else {
                cands.push((node, source));
            }
        }
        let mut missing: Vec<u32> = Vec::new();
        let mut seen = vec![false; tree.nodes.len()];
        for (node, _) in &cands {
            for n in tree.path(*node) {
                if !tree.nodes[n as usize].computed && !seen[n as usize] {
                    seen[n as usize] = true;
                    missing.push(n);
                }
            }
        }
        missing.sort_by_key(|&n| tree.nodes[n as usize].depth);
        if !missing.is_empty() {
            dec.compute(&mut tree, &missing, &mem, &table, false);
        }
        let mut best_score = f64::NEG_INFINITY;
        for (node, source) in &cands {
            let tokens = tree.tokens(*node);
            let ctc = ctc_log_likelihood(&lp, t, v, &tokens);
            let ctc = if ctc > -1e8 { ctc } else { self.c.unaligned_ctc };
            let dec_score = tree.score(*node);
            let total = dec_score + self.c.w_ctc * ctc + self.c.b_len * tokens.len() as f64;
            let text = self.text(&tokens);
            if total > best_score {
                best_score = total;
                out.sel = text.clone();
            }
            out.cands.push(Candidate { text, dec: dec_score, ctc, len: tokens.len(), source: source.clone() });
        }
        out.nodes = (tree.nodes.len(), beam_computed, missing.len());
        out.times.score = now() - t_beam;
        out
    }

    /// What `recognize` computes before its searches, on the audio with its silence, for the check.
    pub fn stages(&self, samples: &[f32]) -> Stages {
        let (features, frames) = self.fbank.features(&self.padded(samples));
        let (subsampled, t) = self.subsample(&features, frames);
        if t == 0 {
            return Stages { features, subsampled, encoded: Vec::new(), kana_log_probs: Vec::new(), decoder_first: Vec::new() };
        }
        let encoded = self.blocks(subsampled.clone(), t);
        let mut kana_log_probs = self.kana_logits(&encoded, t);
        for row in kana_log_probs.chunks_exact_mut(self.c.n_tokens) {
            log_softmax(row);
        }
        let dec = &self.decoder;
        let mem = dec.memory(&encoded, t);
        let table = rope_table(4, self.c.d / self.c.heads / 2);
        let mut tree = Tree::new(dec.layers(), self.c.d);
        let decoder_first = dec.compute(&mut tree, &[0], &mem, &table, true)[..self.c.n_text].to_vec();
        Stages { features, subsampled, encoded, kana_log_probs, decoder_first }
    }
}
