//! A recording as it arrives, cut into utterances where the speaker pauses.
//!
//! The model reads one utterance: it was trained on utterances of up to 20 s, and `recognize` drops a last sentence that
//! the audio cuts short. A page that gives it a whole recording meets both, and one that calls `stream` on the recording
//! so far reads it all again for every caption. Here each utterance is streamed chunk by chunk as its audio arrives,
//! gets its final text from `recognize` once the speaker has paused, and the next one starts from nothing.
//!
//! The pauses are found by level, with no model: a block is speech when its peak is over a floor and over a share of
//! the loudest peak heard lately. The constants were set on synthetic speech in a quiet room (2026-12-21).
use serde_json::json;

use crate::model::Model;
use crate::recognize::Output;
use crate::stream::Streamed;

const RATE: usize = 16000;
/// The level is judged over blocks of 64 ms.
const BLOCK: usize = 1024;
const FLOOR: f32 = 0.015;
const SHARE: f32 = 0.08;
/// The loudest peak fades by half in about 30 s of blocks, so that one loud sound does not set the bar for good.
const FADE: f32 = 0.9985;
/// Seconds of quiet that end an utterance.
pub const PAUSE: f32 = 0.6;
/// Past LONG seconds an utterance ends at a shorter pause, and at LONGEST without one, to stay inside what the model
/// was trained on.
const PAUSE_WHEN_LONG: f32 = 0.2;
const LONG: usize = 10;
const LONGEST: usize = 15;
/// Samples kept from before the speech starts, so that its first sound is whole.
const LEAD: usize = 5 * BLOCK;
/// Fewer blocks of speech than this is a click or a cough, and is not read.
const FEWEST: usize = 3;

/// Finds where utterances start and end in blocks of audio. It holds the utterance being spoken.
pub struct Cutter {
    pause: usize,
    lead: Vec<f32>,
    /// The utterance so far, from LEAD before its first block of speech; empty between utterances.
    pub utterance: Vec<f32>,
    /// The sample of the recording at which `utterance` starts.
    pub start: usize,
    speech: usize,
    quiet: usize,
    loudest: f32,
    received: usize,
}

impl Cutter {
    /// `pause` is the seconds of quiet that end an utterance.
    pub fn new(pause: f32) -> Cutter {
        Cutter { pause: (pause * RATE as f32) as usize, lead: Vec::new(), utterance: Vec::new(), start: 0, speech: 0, quiet: 0,
                 loudest: 0.0, received: 0 }
    }

    /// Takes one block, and says whether the utterance has ended with it. The caller then reads `utterance` and calls
    /// `next`.
    pub fn block(&mut self, block: &[f32]) -> bool {
        self.received += block.len();
        let peak = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        self.loudest = peak.max(self.loudest * FADE);
        let speaking = peak > FLOOR.max(SHARE * self.loudest);
        if self.speech == 0 {
            if !speaking {
                self.lead.extend_from_slice(block);
                let over = self.lead.len().saturating_sub(LEAD);
                self.lead.drain(..over);
                return false;
            }
            self.utterance = std::mem::take(&mut self.lead);
            self.start = self.received - block.len() - self.utterance.len();
        }
        self.utterance.extend_from_slice(block);
        if speaking {
            self.speech += 1;
            self.quiet = 0;
        } else {
            self.quiet += block.len();
        }
        let pause = if self.utterance.len() > LONG * RATE { (PAUSE_WHEN_LONG * RATE as f32) as usize } else { self.pause };
        self.quiet >= pause || self.utterance.len() >= LONGEST * RATE
    }

    /// Whether the utterance held is worth reading: some speech, and more than a click.
    pub fn spoken(&self) -> bool {
        self.speech >= FEWEST
    }

    /// Forgets the utterance held, for the next one.
    pub fn next(&mut self) {
        self.utterance.clear();
        self.speech = 0;
        self.quiet = 0;
    }
}

/// One utterance that has ended: what `recognize` gave for it, its text (the one chosen, or the CTC's where the
/// rescoring chose none), where it lies in the recording in seconds, and the milliseconds `recognize` took.
pub struct Utterance {
    pub output: Output,
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub ms: f64,
}

/// What a stretch of the recording gave: the utterances that ended in it, and the caption of the one being spoken, which
/// is empty between utterances.
pub struct Heard {
    pub utterances: Vec<Utterance>,
    pub partial: String,
}

impl Heard {
    /// {utterances, partial}; an utterance is `recognize`'s JSON with text, start, end and ms added.
    pub fn to_json(&self) -> serde_json::Value {
        let utterances: Vec<serde_json::Value> = self.utterances.iter().map(|u| {
            let mut value = u.output.to_json();
            for (key, field) in [("text", json!(u.text)), ("start", json!(u.start)), ("end", json!(u.end)), ("ms", json!(u.ms))] {
                value[key] = field;
            }
            value
        }).collect();
        json!({"utterances": utterances, "partial": self.partial})
    }
}

/// A recording being listened to.
pub struct Listening {
    cutter: Cutter,
    /// Samples that do not yet fill a block.
    pending: Vec<f32>,
    streamed: Option<Streamed>,
    partial: String,
}

impl Listening {
    pub fn new(pause: f32) -> Listening {
        Listening { cutter: Cutter::new(pause), pending: Vec::new(), streamed: None, partial: String::new() }
    }
}

impl Model<'_> {
    /// More of the recording: 16 kHz audio in -1..1, in pieces of any length; `now` is a clock in milliseconds.
    pub fn listen(&self, listening: &mut Listening, samples: &[f32], now: &dyn Fn() -> f64) -> Heard {
        let mut utterances = Vec::new();
        listening.pending.extend_from_slice(samples);
        let whole = listening.pending.len() / BLOCK * BLOCK;
        let blocks: Vec<f32> = listening.pending.drain(..whole).collect();
        for block in blocks.chunks_exact(BLOCK) {
            if listening.cutter.block(block) {
                utterances.extend(self.settle(listening, now));
            } else if !listening.cutter.utterance.is_empty() {
                self.caption(listening, now);
            }
        }
        Heard { utterances, partial: listening.partial.clone() }
    }

    /// The end of the recording: the utterance being spoken ends here.
    pub fn listen_end(&self, listening: &mut Listening, now: &dyn Fn() -> f64) -> Heard {
        let rest = std::mem::take(&mut listening.pending);
        if !listening.cutter.utterance.is_empty() {
            listening.cutter.utterance.extend_from_slice(&rest);
        }
        let utterances = self.settle(listening, now).into_iter().collect();
        Heard { utterances, partial: String::new() }
    }

    /// Reads the whole chunks of the utterance that have arrived since the last caption.
    fn caption(&self, listening: &mut Listening, now: &dyn Fn() -> f64) {
        let streamed = listening.streamed.get_or_insert_with(|| self.streamed());
        if self.stream_arrived(streamed, &listening.cutter.utterance, now, &mut |_| {}) {
            listening.partial = self.stream_texts(streamed).1;
        }
    }

    /// The final text of the utterance held, if it is one, and a clean start for the next.
    fn settle(&self, listening: &mut Listening, now: &dyn Fn() -> f64) -> Option<Utterance> {
        let cutter = &mut listening.cutter;
        let mut utterance = None;
        if cutter.spoken() {
            let started = now();
            let output = self.recognize(&cutter.utterance, now);
            let text = if output.sel.is_empty() { output.ctc.clone() } else { output.sel.clone() };
            if !text.is_empty() {
                utterance = Some(Utterance {
                    output, text, start: cutter.start as f64 / RATE as f64,
                    end: (cutter.start + cutter.utterance.len()) as f64 / RATE as f64, ms: now() - started,
                });
            }
        }
        cutter.next();
        listening.streamed = None;
        listening.partial.clear();
        utterance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` blocks of a 200 Hz tone at `level`, or of silence at 0.
    fn blocks(count: usize, level: f32) -> Vec<Vec<f32>> {
        (0..count).map(|_| (0..BLOCK).map(|i| level * (i as f32 * 200.0 * std::f32::consts::TAU / RATE as f32).sin()).collect()).collect()
    }

    /// The first and last block of each utterance the cutter finds in `audio`, and whether it was worth reading.
    fn cuts(audio: &[Vec<f32>]) -> Vec<(usize, usize, bool)> {
        let mut cutter = Cutter::new(PAUSE);
        let mut found = Vec::new();
        for block in audio {
            if cutter.block(block) {
                found.push((cutter.start / BLOCK, (cutter.start + cutter.utterance.len()) / BLOCK, cutter.spoken()));
                cutter.next();
            }
        }
        found
    }

    #[test]
    fn two_sentences_with_a_pause_are_two_utterances() {
        let audio = [blocks(16, 0.0), blocks(32, 0.3), blocks(16, 0.0), blocks(32, 0.3), blocks(16, 0.0)].concat();
        // Each starts LEAD before its speech and ends with the block that completes the pause after it.
        let (lead, pause) = (LEAD / BLOCK, (PAUSE * RATE as f32 / BLOCK as f32).ceil() as usize);
        assert_eq!(cuts(&audio), [(16 - lead, 48 + pause, true), (64 - lead, 96 + pause, true)]);
    }

    #[test]
    fn a_gap_shorter_than_the_pause_does_not_cut_a_sentence() {
        let gap = (PAUSE * RATE as f32 / BLOCK as f32) as usize / 2;
        let audio = [blocks(24, 0.3), blocks(gap, 0.0), blocks(24, 0.3), blocks(16, 0.0)].concat();
        assert_eq!(cuts(&audio).len(), 1);
    }

    #[test]
    fn a_click_is_not_read() {
        let audio = [blocks(16, 0.0), blocks(1, 0.5), blocks(16, 0.0)].concat();
        let found = cuts(&audio);
        assert_eq!(found.len(), 1);
        assert!(!found[0].2);
    }

    #[test]
    fn speech_without_a_pause_is_cut_before_it_runs_too_long() {
        let found = cuts(&blocks(40 * RATE / BLOCK, 0.3));
        assert!(found.len() >= 2, "{found:?}");
        assert!(found.iter().all(|&(start, end, _)| (end - start) * BLOCK <= LONGEST * RATE + BLOCK), "{found:?}");
    }

    #[test]
    fn quiet_speech_after_loud_speech_is_still_speech() {
        // A share of the loudest peak sets the bar, so speech a third as loud as before stays over it.
        let audio = [blocks(32, 0.6), blocks(16, 0.0), blocks(32, 0.2), blocks(16, 0.0)].concat();
        assert_eq!(cuts(&audio).iter().filter(|c| c.2).count(), 2);
    }
}
