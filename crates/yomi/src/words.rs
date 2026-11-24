//! English words read as kana in place of the Latin letters, before the model reads a sentence. The rules are those of
//! chibi-yomi's text.py: a word is four or more ASCII letters, since shorter ones can change their reading with their
//! case (IT and it), and a reading is katakana and ー that layer 1 reads on its own, so it does not start with ー.
use std::collections::HashMap;

/// The first line of a dictionary file.
pub const HEADER: &str = "chibi-yomi-words 1";

#[derive(Default)]
pub struct Words {
    /// Keyed by the word in lower case.
    readings: HashMap<String, String>,
}

/// -> the dictionary's key for `word`, or why the pair is not a word and its reading.
fn key(word: &str, reading: &str) -> Result<String, String> {
    let is_word = word.len() >= 4 && word.bytes().all(|b| b.is_ascii_alphabetic());
    let is_reading = !reading.is_empty() && reading.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'));
    if !is_word || !is_reading {
        return Err(format!("not a word of four or more letters and its katakana: {word:?} {reading:?}"));
    }
    crate::layer1::moras_of(reading).map_err(|e| format!("a reading layer 1 cannot read: {word:?} {reading:?} ({e})"))?;
    Ok(word.to_ascii_lowercase())
}

impl Words {
    /// Replaces the words with those of a dictionary file (the line chibi-yomi-words 1, then a word, a tab and its kana
    /// a line) and returns how many there are. A file that is not one leaves the words as they were.
    pub fn load(&mut self, tsv: &str) -> Result<usize, String> {
        let mut lines = tsv.lines();
        if lines.next() != Some(HEADER) {
            return Err(format!("the dictionary does not start with the line {HEADER}"));
        }
        let mut readings = HashMap::new();
        for (number, line) in (2..).zip(lines) {
            let (word, reading) = line
                .split_once('\t')
                .filter(|(_, reading)| !reading.contains('\t'))
                .ok_or_else(|| format!("line {number} of the dictionary is not a word, a tab and its reading"))?;
            let key = key(word, reading).map_err(|e| format!("line {number} of the dictionary is {e}"))?;
            readings.insert(key, reading.to_owned());
        }
        self.readings = readings;
        Ok(self.readings.len())
    }

    /// Adds a word or replaces its reading.
    pub fn add(&mut self, word: &str, reading: &str) -> Result<(), String> {
        self.readings.insert(key(word, reading)?, reading.to_owned());
        Ok(())
    }

    /// `text` with each whole run of Latin letters that is a known word, in any case, replaced by its kana.
    pub fn substitute(&self, text: &str) -> String {
        if self.readings.is_empty() {
            return text.to_owned();
        }
        let mut out = String::with_capacity(text.len());
        let mut run = String::new();
        let flush = |run: &mut String, out: &mut String| {
            out.push_str(self.readings.get(&run.to_ascii_lowercase()).map(String::as_str).unwrap_or(run));
            run.clear();
        };
        for c in text.chars() {
            if c.is_ascii_alphabetic() {
                run.push(c);
            } else {
                flush(&mut run, &mut out);
                out.push(c);
            }
        }
        flush(&mut run, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_after_the_header_is_a_word() {
        let mut words = Words::default();
        assert_eq!(words.load("chibi-yomi-words 1\nword\tワード\nwords\tワーズ\n"), Ok(2));
        assert_eq!(words.substitute("Wordとwordsを開く"), "ワードとワーズを開く");
    }

    #[test]
    fn a_file_that_is_not_a_dictionary_keeps_the_words() {
        let mut words = Words::default();
        words.load("chibi-yomi-words 1\nword\tワード\n").unwrap();
        for bad in ["word\tワード\n", "chibi-yomi-words 1\nwork\n", "chibi-yomi-words 1\nwork\tワーク\tx\n",
                    "chibi-yomi-words 1\nwork\tわーく\n", "chibi-yomi-words 1\nIT\tアイティー\n",
                    "chibi-yomi-words 1\nmail\tーメール\n"] {
            assert!(words.load(bad).is_err(), "{bad:?}");
        }
        assert_eq!(words.substitute("word"), "ワード");
    }

    #[test]
    fn only_whole_runs_of_letters_are_replaced() {
        let mut words = Words::default();
        words.add("word", "ワード").unwrap();
        assert_eq!(words.substitute("keyword、word2、WORD"), "keyword、ワード2、ワード");
        assert!(words.add("it", "イット").is_err());
    }
}
