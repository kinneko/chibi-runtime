//! llm-jp's Unigram tokenizer with byte fallback, matching Hugging Face's tokenizers. Special tokens are split off first; each
//! remaining piece gets a leading ▁ and ▁ for its spaces; Viterbi keeps the first of equally scored paths, as `encode_optimized`
//! does. A character with no piece of its own scores the lowest score minus 10, and a run of such characters becomes byte tokens.
use std::collections::HashMap;

use chibi_core::gguf::Gguf;

pub struct Tokenizer {
    pieces: Vec<String>,
    ids: HashMap<String, u32>,
    scores: Vec<f64>,
    special: Vec<(String, u32)>,
    unk: u32,
    unk_score: f64,
    longest: usize,
    bytes: [u32; 256],
}

impl Tokenizer {
    /// The tokenizer of a layout-2 file.
    pub fn read(g: &Gguf) -> Result<Tokenizer, String> {
        let key = |name: &str| crate::layout::key(&format!("tokenizer.{name}"));
        let pieces = g.strings(&key("pieces"))?;
        let scores = g.f64s(&key("scores"))?;
        let unk = g.u32(&key("unk_id"))?;
        let special_ids = g.u32s(&key("special_ids"))?;
        if scores.len() != pieces.len() || std::iter::once(&unk).chain(&special_ids).any(|&id| id as usize >= pieces.len()) {
            return Err("the tokenizer's scores or ids do not match its pieces".into());
        }
        let mut special: Vec<(String, u32)> = special_ids.iter().map(|&id| (pieces[id as usize].clone(), id)).collect();
        special.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
        let mut ids = HashMap::with_capacity(pieces.len());
        for (i, p) in pieces.iter().enumerate() {
            ids.entry(p.clone()).or_insert(i as u32);
        }
        let mut bytes = [unk; 256];
        for (b, slot) in bytes.iter_mut().enumerate() {
            if let Some(&id) = ids.get(&format!("<0x{b:02X}>")) {
                *slot = id;
            }
        }
        let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let longest = pieces.iter().map(|p| p.len()).max().unwrap_or(1);
        Ok(Tokenizer { pieces, ids, scores, special, unk, unk_score: min - 10.0, longest, bytes })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The ids of `text`, without bos.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let found = self.special.iter().filter_map(|(k, id)| rest.find(k.as_str()).map(|at| (at, k.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            match found {
                Some((at, len, id)) => {
                    if at > 0 {
                        self.segment(&rest[..at], &mut out);
                    }
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.segment(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn segment(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let s = normalized.as_str();
        let n = s.len();
        // best[end] = (score, start, id)
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0));
        let starts: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        for &start in &starts {
            let Some((here, _, _)) = best[start] else { continue };
            let char_len = s[start..].chars().next().map(char::len_utf8).unwrap_or(1);
            let mut single = false;
            let mut end = start;
            for c in s[start..].chars() {
                end += c.len_utf8();
                if end - start > self.longest {
                    break;
                }
                if let Some(&id) = self.ids.get(&s[start..end]) {
                    let score = here + self.scores[id as usize];
                    if best[end].is_none_or(|(b, _, _)| score > b) {
                        best[end] = Some((score, start, id));
                    }
                    if end - start == char_len {
                        single = true;
                    }
                }
            }
            if !single {
                let end = start + char_len;
                let score = here + self.unk_score;
                if best[end].is_none_or(|(b, _, _)| score > b) {
                    best[end] = Some((score, start, self.unk));
                }
            }
        }
        let mut path = Vec::new();
        let mut at = n;
        while at > 0 {
            let (_, start, id) = best[at].expect("every position is reachable");
            path.push((start, at, id));
            at = start;
        }
        path.reverse();
        let mut i = 0;
        while i < path.len() {
            let (start, mut end, id) = path[i];
            if id != self.unk {
                out.push(id);
                i += 1;
                continue;
            }
            while i + 1 < path.len() && path[i + 1].2 == self.unk {
                i += 1;
                end = path[i].1;
            }
            let piece = &s[start..end];
            if piece.bytes().all(|b| self.bytes[b as usize] != self.unk) {
                out.extend(piece.bytes().map(|b| self.bytes[b as usize]));
            } else {
                out.push(self.unk);
            }
            i += 1;
        }
    }

    /// The text of `ids` as the tokenizer's decoders give it, special tokens left out: each run of byte pieces becomes its
    /// text where it is UTF-8 and one U+FFFD a byte where it is not, ▁ becomes a space, and one leading space is dropped.
    /// Replacing an invalid run as a whole keeps the bytes before the error from showing as text tokenizers does not give.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut text = String::new();
        let mut run = Vec::new();
        let flush = |run: &mut Vec<u8>, text: &mut String| {
            match std::str::from_utf8(run) {
                Ok(s) => text.push_str(&s.replace('▁', " ")),
                Err(_) => text.extend(std::iter::repeat_n('\u{FFFD}', run.len())),
            }
            run.clear();
        };
        for &id in ids {
            let Some(piece) = self.pieces.get(id as usize) else { continue };
            if self.special.iter().any(|(_, s)| *s == id) {
                continue;
            }
            if let Some(b) = byte_of(piece) {
                run.push(b);
                continue;
            }
            flush(&mut run, &mut text);
            text.push_str(&piece.replace('▁', " "));
        }
        flush(&mut run, &mut text);
        match text.strip_prefix(' ') {
            Some(rest) => rest.to_owned(),
            None => text,
        }
    }
}

/// The byte of a byte piece, <0xNN>.
fn byte_of(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 { u8::from_str_radix(hex, 16).ok() } else { None }
}
