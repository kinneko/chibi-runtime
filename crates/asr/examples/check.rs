//! Compares the native build with the dumps of reference/asr/dump.py: for each utterance, the stages before the searches
//! (max |diff| over all utterances), then the two CTC heads' greedy texts, the decoder's beam, the CTC prefix beam, the
//! candidates with their scores, the chosen text, and the streaming encoder's output and greedy texts. The streaming
//! encoder is also given the audio as it arrives, which must give exactly what it gives for the whole utterance.
//!
//!   cargo run --release -p chibi-asr --example check-asr -- <model.gguf> <dump dir> [--limit N]
//!
//! The dump dir holds one folder per utterance, each with audio.npy, the stages' .npy files and meta.json.
use std::time::Instant;

use chibi_asr::model::Model;
use chibi_core::npy;
use serde_json::Value;

/// The largest |difference| and |value| of a stage over the utterances, and how many utterances had another shape.
#[derive(Default)]
struct Stage {
    diff: f64,
    largest: f64,
    shapes: usize,
}

impl Stage {
    fn add(&mut self, got: &[f32], want: &npy::Array) {
        if got.len() != want.values.len() {
            self.shapes += 1;
            return;
        }
        for (g, w) in got.iter().zip(&want.values) {
            self.diff = self.diff.max((*g as f64 - w).abs());
            self.largest = self.largest.max(w.abs());
        }
    }
}

fn texts(v: &Value) -> Vec<&str> {
    v.as_array().unwrap().iter().map(|x| x[0].as_str().unwrap()).collect()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs.get(xs.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let limit = args.iter().position(|a| a == "--limit").map(|i| args[i + 1].parse::<usize>().unwrap());
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let file = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let model = Model::new(&file).expect("load the model");
    let sha = file.str("chibi.checkpoint.sha256").expect("the file's checkpoint");
    let mut folders: Vec<_> = std::fs::read_dir(&args[2]).expect("read the dump dir").map(|e| e.unwrap().path())
        .filter(|p| p.join("meta.json").exists()).collect();
    folders.sort();
    folders.truncate(limit.unwrap_or(folders.len()));
    println!("kinds {:?}", model.kinds);

    let names = ["features", "subsampled", "encoded", "kana_log_probs", "decoder_first", "stream_encoded"];
    let mut stages: Vec<Stage> = names.iter().map(|_| Stage::default()).collect();
    let keys = ["kana", "ctc", "beam best", "beam all", "prefix", "cands", "sel", "stream kana", "stream ctc",
                "stream as the audio arrives"];
    let mut same = [0usize; 10];
    let (mut dec_diffs, mut ctc_diffs, mut wall, mut chunk_ms) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let clock = Instant::now();
    let now = || clock.elapsed().as_secs_f64() * 1000.0;
    for folder in &folders {
        let read = |name: &str| npy::read(&folder.join(format!("{name}.npy"))).unwrap();
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(folder.join("meta.json")).unwrap()).unwrap();
        if meta["checkpoint"]["sha256"] != sha {
            panic!("{} was dumped from checkpoint {}, and {} converted from {sha}", folder.display(), meta["checkpoint"]["sha256"], args[1]);
        }
        let audio = read("audio").f32s();
        let s = model.stages(&audio);
        for ((stage, name), got) in stages.iter_mut().zip(names).zip([&s.features, &s.subsampled, &s.encoded, &s.kana_log_probs, &s.decoder_first]) {
            stage.add(got, &read(name));
        }
        let start = now();
        let out = model.recognize(&audio, &now);
        wall.push(now() - start);
        let mut encoded = Vec::new();
        let stream = model.stream_with(&audio, &now, &mut |x| encoded.extend_from_slice(x));
        chunk_ms.extend(stream["chunks"].as_array().unwrap().iter().filter(|c| c["rows"] == 16).map(|c| c["total"].as_f64().unwrap()));
        if folder.join("stream_encoded.npy").exists() {
            stages[5].add(&encoded, &read("stream_encoded"));
        }
        // As `listen` reads an utterance: each whole chunk once, when its audio has arrived, 1,024 samples at a time.
        let (mut streamed, mut arriving) = (model.streamed(), Vec::new());
        for arrived in (1024..=audio.len()).step_by(1024) {
            model.stream_arrived(&mut streamed, &audio[..arrived], &now, &mut |x| arriving.extend_from_slice(x));
        }
        let whole = streamed.frames > 0 && encoded.get(..arriving.len()) == Some(&arriving[..]);
        let beam: Vec<&str> = out.beam.iter().map(|(s, _)| s.as_str()).collect();
        let prefix: Vec<&str> = out.prefix.iter().map(|(s, _)| s.as_str()).collect();
        let cands: Vec<&str> = out.cands.iter().map(|c| c.text.as_str()).collect();
        let want_cands: Vec<&str> = meta["candidates"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap()).collect();
        let checks = [
            out.kana == meta["kana"], out.ctc == meta["ctc"],
            beam.first().copied().unwrap_or("") == texts(&meta["beams"]).first().copied().unwrap_or(""),
            beam == texts(&meta["beams"]), prefix == texts(&meta["prefix"]), cands == want_cands, out.sel == meta["text"],
            stream["kana"] == meta["stream"]["kana"], stream["ctc"] == meta["stream"]["ctc"], whole,
        ];
        for (s, c) in same.iter_mut().zip(checks) {
            *s += usize::from(c);
        }
        for (c, w) in out.cands.iter().zip(meta["candidates"].as_array().unwrap()) {
            if c.text == w["text"].as_str().unwrap() {
                dec_diffs.push((c.dec - w["decoder"].as_f64().unwrap()).abs());
                if c.ctc > -1e8 {
                    ctc_diffs.push((c.ctc - w["ctc"].as_f64().unwrap()).abs());
                }
            }
        }
    }
    let count = folders.len();
    println!("{count} utterances, max |diff| from PyTorch:");
    for (name, s) in names.iter().zip(&stages) {
        let shapes = if s.shapes > 0 { format!(", {} of another shape", s.shapes) } else { String::new() };
        println!("  {name}: {:.2e}, values up to {:.2}{shapes}", s.diff, s.largest);
    }
    println!("the same as PyTorch:");
    for (key, s) in keys.iter().zip(same) {
        println!("  {key}: {s} / {count}");
    }
    println!("candidate scores: decoder max |diff| {:.2e} (median {:.1e}), CTC max |diff| {:.2e}",
             dec_diffs.iter().copied().fold(0.0, f64::max), median(dec_diffs), ctc_diffs.iter().copied().fold(0.0, f64::max));
    println!("native: {:.0} ms per utterance, {:.1} ms per full streaming chunk (medians)", median(wall), median(chunk_ms));
}
