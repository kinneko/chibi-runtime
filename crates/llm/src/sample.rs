//! The next token, in the order of Hugging Face's generate: repetition penalty, temperature, top-k, top-p. Temperature 0
//! takes the most likely token, and top-k 0 keeps every token.

/// xorshift64*.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub struct Settings {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub penalty: f32,
}

pub fn choose(logits: &mut [f32], context: &[u32], s: &Settings, rng: &mut Rng) -> u32 {
    if s.penalty != 1.0 {
        let mut seen = vec![false; logits.len()];
        for &t in context {
            let t = t as usize;
            if t < logits.len() && !seen[t] {
                seen[t] = true;
                let l = logits[t];
                logits[t] = if l > 0.0 { l / s.penalty } else { l * s.penalty };
            }
        }
    }
    if s.temperature <= 0.0 {
        return chibi_core::ops::argmax(logits) as u32;
    }
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Tokens under 1e-6 of the most likely one are dropped before top-p, which keeps the sort short; the draw hardly changes.
    let floor = top - s.temperature * 13.8;
    let mut candidates: Vec<(f32, u32)> = logits.iter().enumerate().filter(|&(_, &l)| l >= floor)
        .map(|(i, &l)| (((l - top) / s.temperature).exp(), i as u32)).collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    if s.top_k > 0 && candidates.len() > s.top_k {
        // Tokens tied with the k-th stay, as in Hugging Face's top-k.
        let kth = candidates[s.top_k - 1].0;
        let tied = candidates.iter().take_while(|c| c.0 >= kth).count();
        candidates.truncate(tied);
    }
    let total: f32 = candidates.iter().map(|c| c.0).sum();
    let mut kept = 0;
    let mut cumulative = 0.0;
    for (p, _) in &candidates {
        cumulative += p / total;
        kept += 1;
        if cumulative >= s.top_p {
            break;
        }
    }
    let candidates = &candidates[..kept];
    let mass: f32 = candidates.iter().map(|c| c.0).sum();
    let mut draw = rng.next_f64() as f32 * mass;
    for &(p, id) in candidates {
        draw -= p;
        if draw <= 0.0 {
            return id;
        }
    }
    candidates[kept - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which tokens 2,000 draws at temperature 1 and top-p 1 ever give.
    fn drawn(logits: &[f32], top_k: usize) -> Vec<bool> {
        let s = Settings { temperature: 1.0, top_k, top_p: 1.0, penalty: 1.0 };
        let mut rng = Rng::new(7);
        let mut seen = vec![false; logits.len()];
        for _ in 0..2000 {
            seen[choose(&mut logits.to_vec(), &[], &s, &mut rng) as usize] = true;
        }
        seen
    }

    #[test]
    fn top_k_keeps_the_k_likeliest_and_those_tied_with_them() {
        assert_eq!(drawn(&[3.0, 2.0, 2.0, 1.0, 0.5], 2), [true, true, true, false, false]);
    }

    #[test]
    fn top_k_of_zero_keeps_every_token() {
        assert_eq!(drawn(&[3.0, 2.0, 2.0, 1.0, 0.5], 0), [true; 5]);
    }
}
