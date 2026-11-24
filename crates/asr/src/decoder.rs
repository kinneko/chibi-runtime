//! model.py's attention decoder, computed over a tree of token sequences.
//!
//! Self-attention sees only earlier tokens, so candidates that begin with the same tokens share that much of the computation.
//! The beam search's hypotheses and the candidates to score are therefore nodes of one tree, and each node is computed once:
//! a node stands for the tokens from the root to it, takes its own token as input at its depth as position, and keeps each
//! layer's self-attention K and V for its descendants. The root is the start token, 0. Cross-attention's K and V are made once
//! per utterance (`Memory`).
//!
//! Computing a node gives the log-probabilities of the next token. From that row the node keeps the log-probability that the
//! sentence ends there (token 0), and each existing child keeps the log-probability of its own token. A candidate's decoder
//! log-likelihood is then the sum of these along its path plus its end.
use chibi_core::linear::{accumulate, linear_rows, row_of};
use chibi_core::ops::{add, dot, log_softmax, softmax};
use chibi_core::weights::Weights;

use crate::model::{Config, FeedForward, Linear, Lookup, Norm, rotate};

pub struct Layer<'a> {
    norm1: Norm<'a>,
    qkv: Linear<'a>,
    self_out: Linear<'a>,
    norm2: Norm<'a>,
    q: Linear<'a>,
    kv: Linear<'a>,
    cross_out: Linear<'a>,
    ff: FeedForward<'a>,
    qk_norm: Option<QkNorm<'a>>,
}

/// LayerNorms over each head of q and k, applied before RoPE in self-attention, as model.py applies them.
pub struct QkNorm<'a> {
    self_q: Norm<'a>,
    self_k: Norm<'a>,
    cross_q: Norm<'a>,
    cross_k: Norm<'a>,
}

pub struct Decoder<'a> {
    /// [vocab, d], shared with the output layer.
    embed: Weights<'a>,
    layers: Vec<Layer<'a>>,
    norm: Norm<'a>,
    d: usize,
    heads: usize,
    pub vocab: usize,
}

/// Cross-attention's K and V for one utterance: per layer and head, K transposed as [width, t] and V as [t, width].
pub struct Memory {
    kt: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: usize,
}

pub struct Node {
    pub parent: u32,
    pub token: u32,
    pub depth: u32,
    pub computed: bool,
    /// The log-probability of `token`, from the parent's row.
    pub lp: f32,
    /// The log-probability that the sentence ends here.
    pub lp_end: f32,
    pub children: Vec<(u32, u32)>,
}

pub const ROOT: u32 = 0;

pub struct Tree {
    pub nodes: Vec<Node>,
    /// Each computed node's K and V for every layer.
    cache: Vec<Vec<f32>>,
    stride: usize,
}

impl Tree {
    pub fn new(layers: usize, d: usize) -> Tree {
        let root = Node { parent: u32::MAX, token: 0, depth: 0, computed: false, lp: 0.0, lp_end: f32::NEG_INFINITY, children: Vec::new() };
        let stride = layers * 2 * d;
        Tree { nodes: vec![root], cache: vec![Vec::new()], stride }
    }

    /// The child of `parent` with `token`, made if it is not there.
    pub fn child(&mut self, parent: u32, token: u32) -> u32 {
        if let Some(&(_, c)) = self.nodes[parent as usize].children.iter().find(|(t, _)| *t == token) {
            return c;
        }
        let id = self.nodes.len() as u32;
        let depth = self.nodes[parent as usize].depth + 1;
        self.nodes.push(Node { parent, token, depth, computed: false, lp: f32::NAN, lp_end: f32::NAN, children: Vec::new() });
        self.nodes[parent as usize].children.push((token, id));
        self.cache.push(Vec::new());
        id
    }

    pub fn insert(&mut self, tokens: &[u32]) -> u32 {
        tokens.iter().fold(ROOT, |node, &t| self.child(node, t))
    }

    /// The nodes from the root to `id`.
    pub fn path(&self, id: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.nodes[id as usize].depth as usize + 1);
        let mut at = id;
        loop {
            out.push(at);
            if at == ROOT {
                break;
            }
            at = self.nodes[at as usize].parent;
        }
        out.reverse();
        out
    }

    /// The tokens `id` stands for, without the root's.
    pub fn tokens(&self, id: u32) -> Vec<u32> {
        self.path(id)[1..].iter().map(|&n| self.nodes[n as usize].token).collect()
    }

    /// The decoder log-likelihood of the candidate `id`, its end included. Every node on its path must be computed.
    pub fn score(&self, id: u32) -> f64 {
        let path = self.path(id);
        let within: f64 = path[1..].iter().map(|&n| f64::from(self.nodes[n as usize].lp)).sum();
        within + f64::from(self.nodes[id as usize].lp_end)
    }

    fn kv(&self, id: u32, layer: usize, d: usize) -> (&[f32], &[f32]) {
        let at = layer * 2 * d;
        let c = &self.cache[id as usize];
        (&c[at..at + d], &c[at + d..at + 2 * d])
    }

    pub fn bytes(&self) -> usize {
        self.cache.iter().map(|c| c.len() * 4).sum::<usize>() + self.nodes.len() * std::mem::size_of::<Node>()
    }
}

impl<'a> Decoder<'a> {
    pub fn new(l: &Lookup<'_, 'a>, c: &Config, ff: usize) -> Result<Decoder<'a>, String> {
        let d = c.d;
        let width = d / c.heads;
        let layers = (0..c.dec_layers).map(|k| {
            let p = format!("decoder.layers.{k}");
            let qk_norm = if c.qk_norm {
                Some(QkNorm {
                    self_q: l.norm(&format!("{p}.self_q_norm"), width)?,
                    self_k: l.norm(&format!("{p}.self_k_norm"), width)?,
                    cross_q: l.norm(&format!("{p}.cross_q_norm"), width)?,
                    cross_k: l.norm(&format!("{p}.cross_k_norm"), width)?,
                })
            } else {
                None
            };
            Ok(Layer {
                qk_norm,
                norm1: l.norm(&format!("{p}.norm1"), d)?,
                qkv: l.linear(&format!("{p}.qkv"), d, 3 * d)?,
                self_out: l.linear(&format!("{p}.self_out"), d, d)?,
                norm2: l.norm(&format!("{p}.norm2"), d)?,
                q: l.linear(&format!("{p}.q"), d, d)?,
                kv: l.linear(&format!("{p}.kv"), d, 2 * d)?,
                cross_out: l.linear(&format!("{p}.cross_out"), d, d)?,
                ff: l.ff(&format!("{p}.ff"), d, ff)?,
            })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Decoder {
            embed: l.tensor("decoder.embed.weight", &[c.n_text, d])?,
            layers,
            norm: l.norm("decoder.norm", d)?,
            d,
            heads: c.heads,
            vocab: c.n_text,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// The encoder's output [t, d] -> each layer's cross-attention K and V.
    pub fn memory(&self, enc: &[f32], t: usize) -> Memory {
        let (d, heads) = (self.d, self.heads);
        let width = d / heads;
        let mut kt = Vec::with_capacity(self.layers.len());
        let mut v = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut kv = layer.kv.apply(enc, t);
            if let Some(qk) = &layer.qk_norm {
                for row in kv.chunks_exact_mut(2 * d) {
                    qk.cross_k.apply(&mut row[..d]);
                }
            }
            let mut k_layer = vec![0f32; d * t];
            let mut v_layer = vec![0f32; d * t];
            for h in 0..heads {
                for s in 0..t {
                    for i in 0..width {
                        k_layer[(h * width + i) * t + s] = kv[s * 2 * d + h * width + i];
                    }
                    v_layer[h * t * width + s * width..h * t * width + (s + 1) * width]
                        .copy_from_slice(&kv[s * 2 * d + d + h * width..s * 2 * d + d + (h + 1) * width]);
                }
            }
            kt.push(k_layer);
            v.push(v_layer);
        }
        Memory { kt, v, t }
    }

    /// Computes the nodes `ids`, whose parents must be computed already or be among `ids`: each layer stores the K and V of
    /// every node before any of them attends, so a parent and its child can be computed together. Writes the nodes' end and
    /// children's log-probabilities, and with `keep` returns the next token's log-probabilities [ids.len(), vocab].
    pub fn compute(&self, tree: &mut Tree, ids: &[u32], mem: &Memory, table: &(Vec<f32>, Vec<f32>), keep: bool) -> Vec<f32> {
        let (d, heads) = (self.d, self.heads);
        let width = d / heads;
        let n = ids.len();
        let scale = 1.0 / (width as f32).sqrt();
        let paths: Vec<Vec<u32>> = ids.iter().map(|&id| tree.path(id)).collect();
        let mut y = vec![0f32; n * d];
        for (r, &id) in ids.iter().enumerate() {
            row_of(&self.embed, tree.nodes[id as usize].token as usize, d, &mut y[r * d..(r + 1) * d]);
        }
        let mut q = vec![0f32; n * d];
        let mut mixed = vec![0f32; n * d];
        let mut qh = vec![0f32; n * width];
        let mut out = vec![0f32; n * width];
        let mut scores = vec![0f32; n * mem.t];
        for (l, layer) in self.layers.iter().enumerate() {
            let mut qkv = layer.qkv.apply(&layer.norm1.of(&y), n);
            if let Some(qk) = &layer.qk_norm {
                for row in qkv.chunks_exact_mut(3 * d) {
                    qk.self_q.apply(&mut row[..d]);
                    qk.self_k.apply(&mut row[d..2 * d]);
                }
            }
            for (r, &id) in ids.iter().enumerate() {
                let p = tree.nodes[id as usize].depth as usize;
                let at = l * 2 * d;
                if tree.cache[id as usize].is_empty() {
                    tree.cache[id as usize] = vec![0f32; tree.stride];
                }
                let cache = &mut tree.cache[id as usize];
                for h in 0..heads {
                    let base = r * 3 * d + h * width;
                    rotate(&qkv[base..base + width], p, table, &mut q[r * d + h * width..r * d + (h + 1) * width]);
                    let mut k = [0f32; 128];
                    rotate(&qkv[base + d..base + d + width], p, table, &mut k[..width]);
                    cache[at + h * width..at + (h + 1) * width].copy_from_slice(&k[..width]);
                    cache[at + d + h * width..at + d + (h + 1) * width].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + width]);
                }
            }
            mixed.fill(0.0);
            for (r, path) in paths.iter().enumerate() {
                let mut weights = vec![0f32; path.len()];
                for h in 0..heads {
                    let qv = &q[r * d + h * width..r * d + (h + 1) * width];
                    for (j, &node) in path.iter().enumerate() {
                        weights[j] = dot(qv, &tree.kv(node, l, d).0[h * width..(h + 1) * width]);
                    }
                    softmax(&mut weights, scale);
                    let o = &mut mixed[r * d + h * width..r * d + (h + 1) * width];
                    for (j, &node) in path.iter().enumerate() {
                        let vv = &tree.kv(node, l, d).1[h * width..(h + 1) * width];
                        for (a, b) in o.iter_mut().zip(vv) {
                            *a += weights[j] * b;
                        }
                    }
                }
            }
            add(&mut y, &layer.self_out.apply(&mixed, n));
            let mut cq = layer.q.apply(&layer.norm2.of(&y), n);
            if let Some(qk) = &layer.qk_norm {
                qk.cross_q.apply(&mut cq);
            }
            for h in 0..heads {
                for r in 0..n {
                    qh[r * width..(r + 1) * width].copy_from_slice(&cq[r * d + h * width..r * d + (h + 1) * width]);
                }
                scores.fill(0.0);
                accumulate(&qh, &mem.kt[l][h * width * mem.t..(h + 1) * width * mem.t], n, width, mem.t, &mut scores);
                for row in scores.chunks_exact_mut(mem.t) {
                    softmax(row, scale);
                }
                out.fill(0.0);
                accumulate(&scores, &mem.v[l][h * mem.t * width..(h + 1) * mem.t * width], n, mem.t, width, &mut out);
                for r in 0..n {
                    mixed[r * d + h * width..r * d + (h + 1) * width].copy_from_slice(&out[r * width..(r + 1) * width]);
                }
            }
            add(&mut y, &layer.cross_out.apply(&mixed, n));
            let f = layer.ff.apply(&y, n);
            add(&mut y, &f);
        }
        self.norm.apply(&mut y);
        // Rows that are not returned are made 64 at a time and dropped, so that their memory stays small.
        let step = if keep { n.max(1) } else { 64 };
        let mut kept = Vec::new();
        for first in (0..n).step_by(step) {
            let count = step.min(n - first);
            let mut rows = linear_rows(&y[first * d..(first + count) * d], &self.embed, None, count, d, self.vocab);
            for (r, &id) in ids[first..first + count].iter().enumerate() {
                let row = &mut rows[r * self.vocab..(r + 1) * self.vocab];
                log_softmax(row);
                let node = &mut tree.nodes[id as usize];
                node.computed = true;
                node.lp_end = row[0];
                let children = node.children.clone();
                for (token, child) in children {
                    tree.nodes[child as usize].lp = row[token as usize];
                }
            }
            if keep {
                kept = rows;
            }
        }
        kept
    }
}
