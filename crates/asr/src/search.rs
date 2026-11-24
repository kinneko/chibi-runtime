//! Decoding as the chibi-asr repository's decoding.py does it, so that the candidates and their scores match the reference.
//!
//! - prefix_beam: decoding.ctc_prefix_beam over the display CTC, in float64. Each frame extends only by its top tokens and the
//!   blank, and a frame whose blank probability exceeds `blank_skip` only adds the blank.
//! - ctc_log_likelihood: the CTC forward, which is F.ctc_loss with its sign changed.
//! - beam_search: decoding.att_beam, up to `limit` tokens, with finished hypotheses ranked by log-likelihood / (length + 1).
use std::collections::HashMap;

use crate::decoder::{Decoder, Memory, ROOT, Tree};

pub fn ctc_greedy(best: &[usize]) -> Vec<u32> {
    let mut out = Vec::new();
    for (k, &c) in best.iter().enumerate() {
        if c != 0 && (k == 0 || c != best[k - 1]) {
            out.push(c as u32);
        }
    }
    out
}

fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

/// The indices of the `k` largest values, largest first; of equal values the smaller index comes first.
pub fn top_k(row: &[f32], k: usize) -> Vec<usize> {
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    for (i, &v) in row.iter().enumerate() {
        if best.len() == k && v <= best[k - 1].0 {
            continue;
        }
        let at = best.iter().position(|&(b, _)| v > b).unwrap_or(best.len());
        best.insert(at, (v, i));
        best.truncate(k);
    }
    best.into_iter().map(|(_, i)| i).collect()
}

/// The display CTC's log-probabilities [t, v] -> up to `beam` token sequences and their CTC log-probabilities, best first.
pub fn prefix_beam(lp: &[f32], t: usize, v: usize, beam: usize, top: usize, blank_skip: f64) -> Vec<(Vec<u32>, f64)> {
    // A prefix is a node of a tree of (parent, token), where node 0 is the empty prefix.
    let mut parent: Vec<(u32, u32)> = vec![(u32::MAX, 0)];
    let mut children: HashMap<(u32, u32), u32> = HashMap::new();
    let mut child = |parent: &mut Vec<(u32, u32)>, p: u32, c: u32| -> u32 {
        *children.entry((p, c)).or_insert_with(|| {
            parent.push((p, c));
            (parent.len() - 1) as u32
        })
    };
    let mut beams: Vec<(u32, f64, f64)> = vec![(0, 0.0, f64::NEG_INFINITY)];
    let skip = blank_skip.ln();
    for f in 0..t {
        let row = &lp[f * v..(f + 1) * v];
        let blank = f64::from(row[0]);
        if blank > skip {
            for b in beams.iter_mut() {
                *b = (b.0, log_add(b.1, b.2) + blank, f64::NEG_INFINITY);
            }
            continue;
        }
        let mut cand = top_k(row, top.min(v - 1));
        if !cand.contains(&0) {
            cand.push(0);
        }
        cand.sort_unstable();
        let mut next: Vec<(u32, f64, f64)> = Vec::new();
        let mut index: HashMap<u32, usize> = HashMap::new();
        let mut slot = |next: &mut Vec<(u32, f64, f64)>, id: u32| -> usize {
            *index.entry(id).or_insert_with(|| {
                next.push((id, f64::NEG_INFINITY, f64::NEG_INFINITY));
                next.len() - 1
            })
        };
        for &(prefix, pb, pnb) in &beams {
            let total = log_add(pb, pnb);
            for &c in &cand {
                let p = f64::from(row[c]);
                if c == 0 {
                    let s = slot(&mut next, prefix);
                    next[s].1 = log_add(next[s].1, total + p);
                    continue;
                }
                let ext = child(&mut parent, prefix, c as u32);
                let s = slot(&mut next, ext);
                if prefix != 0 && parent[prefix as usize].1 == c as u32 {
                    next[s].2 = log_add(next[s].2, pb + p);
                    let s = slot(&mut next, prefix);
                    next[s].2 = log_add(next[s].2, pnb + p);
                } else {
                    next[s].2 = log_add(next[s].2, total + p);
                }
            }
        }
        next.sort_by(|a, b| log_add(b.1, b.2).partial_cmp(&log_add(a.1, a.2)).unwrap());
        next.truncate(beam);
        beams = next;
    }
    let mut out: Vec<(Vec<u32>, f64)> = beams.iter().map(|&(id, pb, pnb)| {
        let mut tokens = Vec::new();
        let mut at = id;
        while at != 0 {
            tokens.push(parent[at as usize].1);
            at = parent[at as usize].0;
        }
        tokens.reverse();
        (tokens, log_add(pb, pnb))
    }).collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    out
}

/// The log-probability of `target` under lp [t, v]; -inf when the frames are too few to align it.
pub fn ctc_log_likelihood(lp: &[f32], t: usize, v: usize, target: &[u32]) -> f64 {
    let s = 2 * target.len() + 1;
    let label = |k: usize| if k.is_multiple_of(2) { 0 } else { target[k / 2] as usize };
    if t == 0 {
        return if target.is_empty() { 0.0 } else { f64::NEG_INFINITY };
    }
    let mut alpha = vec![f64::NEG_INFINITY; s];
    let mut next = vec![f64::NEG_INFINITY; s];
    alpha[0] = f64::from(lp[0]);
    if s > 1 {
        alpha[1] = f64::from(lp[label(1)]);
    }
    for f in 1..t {
        let row = &lp[f * v..(f + 1) * v];
        for k in 0..s {
            let mut a = alpha[k];
            if k >= 1 {
                a = log_add(a, alpha[k - 1]);
            }
            if k >= 2 && k % 2 == 1 && label(k) != label(k - 2) {
                a = log_add(a, alpha[k - 2]);
            }
            next[k] = if a == f64::NEG_INFINITY { a } else { a + f64::from(row[label(k)]) };
        }
        std::mem::swap(&mut alpha, &mut next);
    }
    if s > 1 { log_add(alpha[s - 1], alpha[s - 2]) } else { alpha[0] }
}

pub struct Finished {
    pub node: u32,
    /// Summed in float32, as decoding.att_beam sums it. A hypothesis stopped by the length limit has no end token in it.
    pub score: f32,
    pub len: usize,
}

fn normalized(f: &Finished) -> f64 {
    f64::from(f.score) / (f.len + 1) as f64
}

/// Up to `beam` finished hypotheses, best first.
pub fn beam_search(dec: &Decoder, tree: &mut Tree, mem: &Memory, table: &(Vec<f32>, Vec<f32>), limit: usize, beam: usize) -> Vec<Finished> {
    let v = dec.vocab;
    let mut live: Vec<(u32, f32)> = vec![(ROOT, 0.0)];
    let mut finished: Vec<Finished> = Vec::new();
    for step in 0..limit {
        let ids: Vec<u32> = live.iter().map(|h| h.0).collect();
        let rows = dec.compute(tree, &ids, mem, table, true);
        let mut cands: Vec<(f32, usize, usize)> = Vec::new();
        for (h, &(_, s)) in live.iter().enumerate() {
            let row = &rows[h * v..(h + 1) * v];
            for tok in top_k(row, 2 * beam) {
                cands.push((s + row[tok], h, tok));
            }
        }
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        cands.truncate(2 * beam);
        let mut next: Vec<(u32, f32)> = Vec::new();
        for &(sc, h, tok) in &cands {
            if sc == f32::NEG_INFINITY {
                break;
            }
            let src = live[h].0;
            if tok == 0 || step + 1 >= limit {
                let node = if tok == 0 { src } else { tree.child(src, tok as u32) };
                if tok != 0 {
                    tree.nodes[node as usize].lp = rows[h * v + tok];
                }
                finished.push(Finished { node, score: sc, len: tree.nodes[node as usize].depth as usize });
                continue;
            }
            if next.len() < beam {
                let c = tree.child(src, tok as u32);
                tree.nodes[c as usize].lp = rows[h * v + tok];
                next.push((c, sc));
            }
        }
        let best_done = finished.iter().map(normalized).fold(f64::NEG_INFINITY, f64::max);
        if next.is_empty() || (finished.len() >= beam && f64::from(next[0].1) / ((step + 2) as f64) < best_done) {
            break;
        }
        live = next;
    }
    finished.sort_by(|a, b| normalized(b).partial_cmp(&normalized(a)).unwrap());
    finished.truncate(beam);
    finished
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_matches_summing_every_alignment() {
        let p = [[0.5f32, 0.3, 0.2], [0.2, 0.6, 0.2], [0.6, 0.1, 0.3]];
        let lp: Vec<f32> = p.iter().flat_map(|r| r.iter().map(|x| x.ln())).collect();
        for target in [vec![], vec![1], vec![1, 2], vec![1, 1], vec![2, 1, 2], vec![1, 1, 1]] {
            let mut sum = 0f64;
            for a in 0..27usize {
                let path = [a / 9, a / 3 % 3, a % 3];
                if ctc_greedy(&path).iter().map(|&c| c as u32).collect::<Vec<_>>() == target {
                    sum += path.iter().enumerate().map(|(f, &c)| f64::from(p[f][c])).product::<f64>();
                }
            }
            let got = ctc_log_likelihood(&lp, 3, 3, &target);
            if sum == 0.0 {
                assert_eq!(got, f64::NEG_INFINITY, "{target:?}");
            } else {
                assert!((got - sum.ln()).abs() < 1e-6, "{target:?}: {got} vs {}", sum.ln());
            }
        }
    }

    #[test]
    fn top_k_keeps_the_largest_in_order() {
        assert_eq!(top_k(&[0.1, 0.5, -1.0, 0.5, 0.3], 3), vec![1, 3, 4]);
    }
}
