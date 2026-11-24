//! Compares the native build with PyTorch on the dumps of reference/tts/dump.py, given PyTorch's noise: for each
//! utterance the encoder's output, the duration predictor's output and the durations, then, with PyTorch's durations
//! where they differ, the prosody and its voicing, F0, the acoustic features and the audio. Prints a line an utterance,
//! each stage's largest difference over them, and one JSON line: the utterances whose durations match, the worst SNR of
//! the audio and the worst relative difference of F0.
//!
//! Against dumps of the checkpoint's own weights a quantized file shows the quantization's effect; against dumps made
//! with its weights (dump.py --weights-of) it shows the runtime's own errors.
//!
//!   cargo run --release -p chibi-tts --example check-tts -- <model.gguf> <dump dir>
//!
//! The dump dir holds dump.py's folder of each utterance. A model converted from another checkpoint than the dumps' is
//! refused.
use chibi_core::npy;
use chibi_tts::model::{Model, Options};
use serde_json::Value;

/// A stage's largest |difference| over the utterances, and the largest |value| of PyTorch's.
#[derive(Default)]
struct Worst {
    diff: f64,
    value: f64,
}

impl Worst {
    fn add(&mut self, name: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{name} has {} values, PyTorch's {}", got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            self.diff = self.diff.max((*a as f64 - *b as f64).abs());
            self.value = self.value.max((*b as f64).abs());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: check-tts <model.gguf> <dump dir>");
        std::process::exit(2);
    }
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let file = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let sha = file.str("chibi.checkpoint.sha256").expect("the GGUF names its checkpoint").to_string();
    let weights = file.str("chibi.weights").expect("the GGUF names its weights").to_string();
    let model = Model::new(&file).expect("load the model");
    let mut folders: Vec<_> = std::fs::read_dir(&args[2]).expect("read the dump dir").map(|e| e.unwrap().path())
        .filter(|p| p.join("meta.json").exists()).collect();
    folders.sort();
    assert!(!folders.is_empty(), "{} holds no dump", args[2]);
    let metas: Vec<Value> = folders.iter()
        .map(|f| serde_json::from_str(&std::fs::read_to_string(f.join("meta.json")).unwrap()).expect("read meta.json")).collect();
    for (folder, meta) in folders.iter().zip(&metas) {
        if meta["checkpoint"]["sha256"].as_str() != Some(sha.as_str()) {
            eprintln!("{} is of checkpoint {}, the model of {sha}", folder.display(), meta["checkpoint"]["sha256"]);
            std::process::exit(1);
        }
        // The checkpoint's own weights, or those of a file of this storage (dump.py --weights-of).
        if !matches!(meta["weights"].as_str(), Some(w) if w == "f32" || w == weights) {
            eprintln!("{} has PyTorch run with {} weights, the model is {weights}", folder.display(), meta["weights"]);
            std::process::exit(1);
        }
    }
    let theirs = metas[0]["weights"].as_str().unwrap();
    println!("{} ({weights}) against {} utterances of {}, PyTorch with {theirs} weights", args[1], folders.len(), args[2]);

    let names = ["hidden", "predicted", "prosody", "f0", "acoustic", "audio"];
    let mut worst: Vec<Worst> = names.iter().map(|_| Worst::default()).collect();
    let (mut same, mut tokens, mut equal_tokens, mut worst_snr, mut worst_f0) = (0, 0, 0, f64::INFINITY, 0f64);
    for (folder, meta) in folders.iter().zip(&metas) {
        let read = |stage: &str| npy::read(&folder.join(format!("{stage}.npy"))).unwrap();
        let (ids, stress, want_durations) = (read("ids").usizes(), read("stress").usizes(), read("durations").usizes());
        // Padded with zeros, so that a run whose durations differ from PyTorch's has noise for every sample; the audio of
        // such a run is not compared.
        let c = &model.config;
        let mut noise = read("noise").f32s();
        noise.resize(c.max_frames * c.hop, 0.0);
        let phase = folder.join("phase_white.npy").exists().then(|| {
            let mut white = read("phase_white").f32s();
            white.resize((c.hop / c.synth_hop * c.max_frames + 3 + 2 * c.phase_smooth) * (c.synth_fft / 2 + 1), 0.0);
            white
        });
        let options = Options {
            voice: meta["voice_index"].as_u64().unwrap() as usize, speed: meta["speed"].as_f64().unwrap() as f32,
            pitch_shift: meta["pitch_shift"].as_f64().unwrap() as f32, pitch_range: meta["pitch_range"].as_f64().unwrap() as f32,
            seed: meta["seed"].as_u64().unwrap() as u32,
        };
        let run = |durations: Option<&[usize]>| model.stages(&ids, &stress, &options, Some(&noise), phase.as_deref(), durations).expect("synthesize");
        let (own, own_stages) = run(None);
        let symbols: Vec<&str> = meta["symbols"].as_str().unwrap().split(' ').collect();
        let want_predicted = read("predicted").f32s();
        // Each token whose frames differ, with PyTorch's frames before rounding, or its presence logit where that decides.
        let differ: Vec<String> = (0..ids.len()).filter(|&t| own.durations[t] != want_durations[t]).map(|t| {
            let why = if own.durations[t] == 0 || want_durations[t] == 0 {
                format!("presence logit {:.3}", want_predicted[2 * t + 1])
            } else {
                format!("{:.3} unrounded", want_predicted[2 * t].clamp(0.0, 400f32.ln_1p()).exp_m1() / options.speed)
            };
            format!("{} {} for {} ({why})", symbols[t], own.durations[t], want_durations[t])
        }).collect();
        tokens += ids.len();
        equal_tokens += ids.len() - differ.len();
        same += differ.is_empty() as usize;
        worst[0].add("hidden", &own_stages.hidden, &read("hidden").f32s());
        worst[1].add("predicted", &own_stages.predicted, &want_predicted);
        let (out, stages) = if differ.is_empty() { (own, own_stages) } else { run(Some(&want_durations)) };
        let (want_prosody, want_f0, want_audio) = (read("prosody").f32s(), read("f0").f32s(), read("audio").f32s());
        worst[2].add("prosody", &stages.prosody, &want_prosody);
        worst[3].add("f0", &out.f0, &want_f0);
        worst[4].add("acoustic", &stages.acoustic, &read("acoustic").f32s());
        worst[5].add("audio", &out.audio, &want_audio);
        let frames = want_f0.len();
        let voiced = (0..frames).filter(|&t| (stages.prosody[3 * t + 1] > 0.0) == (want_prosody[3 * t + 1] > 0.0)).count();
        let f0 = out.f0.iter().zip(&want_f0).map(|(a, b)| ((a - b).abs() / b) as f64).fold(0.0, f64::max);
        let signal: f64 = want_audio.iter().map(|v| (*v as f64).powi(2)).sum();
        let error: f64 = want_audio.iter().zip(&out.audio).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
        let snr = 10.0 * (signal / error.max(1e-30)).log10();
        worst_snr = worst_snr.min(snr);
        worst_f0 = worst_f0.max(f0);
        let name = folder.file_name().unwrap().to_string_lossy();
        println!("{name:<14} {:<6} speed {:.2} shift {:+.2} range {:.1}: durations {}/{}, voicing {voiced}/{frames} frames, F0 {f0:.1e}, audio SNR {snr:.1} dB",
                 meta["voice"].as_str().unwrap(), options.speed, options.pitch_shift, options.pitch_range, ids.len() - differ.len(), ids.len());
        if !differ.is_empty() {
            println!("{:<14} frames differ at {}; the later stages take PyTorch's durations", "", differ.join(", "));
        }
    }
    println!("durations: {equal_tokens}/{tokens} tokens equal PyTorch's, all of them in {same}/{} utterances", folders.len());
    for (name, w) in names.iter().zip(&worst) {
        println!("{name:<10} max |diff| {:.2e}, PyTorch's values up to {:.3}", w.diff, w.value);
    }
    println!("{{\"utterances\": {}, \"same_durations\": {same}, \"worst_snr_db\": {worst_snr:.2}, \"worst_f0\": {worst_f0:e}}}", folders.len());
}
