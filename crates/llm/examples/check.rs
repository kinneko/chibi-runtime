//! Compares the native build with the dump of reference/llm/dump.py: the tokenizer on its texts and id sequences, the
//! hidden states and logits at every position of its prompts and their greedy replies, and the evaluation's greedy
//! replies, which are fed as the page feeds them, keeping what the cache shares with the reply before.
//!
//!   cargo run --release -p chibi-llm --example check-llm -- <model.gguf> <dump dir>
//!
//! <dump dir> is the <out dir>/<checkpoint name> that dump.py wrote.
use std::path::{Path, PathBuf};
use std::time::Instant;

use chibi_core::npy;
use chibi_core::ops::argmax;
use chibi_llm::{Chat, sample};
use serde_json::Value;

fn array(dir: &Path, name: &str) -> npy::Array {
    npy::read(&dir.join(format!("{name}.npy"))).unwrap_or_else(|e| panic!("{e}"))
}

/// The values of `name` cut where `offsets` says.
fn cut(dir: &Path, name: &str, offsets: &str) -> Vec<Vec<f64>> {
    let values = array(dir, name).values;
    array(dir, offsets).usizes().windows(2).map(|w| values[w[0]..w[1]].to_vec()).collect()
}

fn sequences(dir: &Path, name: &str, offsets: &str) -> Vec<Vec<u32>> {
    cut(dir, name, offsets).into_iter().map(|s| s.into_iter().map(|v| v as u32).collect()).collect()
}

fn strings(dir: &Path, name: &str) -> Vec<String> {
    let bytes = cut(dir, name, &format!("{name}_offsets"));
    bytes.into_iter().map(|b| String::from_utf8(b.into_iter().map(|v| v as u8).collect()).expect("UTF-8")).collect()
}

/// The meta.json of a dump folder, once it names the checkpoint the model file was converted from.
fn meta(dir: &Path, sha: &str) -> Value {
    let text = std::fs::read_to_string(dir.join("meta.json")).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let meta: Value = serde_json::from_str(&text).expect("meta.json");
    let want = meta["checkpoint"]["sha256"].as_str().unwrap_or("none");
    if want != sha {
        eprintln!("{} is a dump of the checkpoint {want}; the model file was converted from {sha}", dir.display());
        std::process::exit(1);
    }
    meta
}

/// The largest |a - b| and the largest |b|.
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0f32, 0f32), |(d, m), (x, y)| (d.max((x - y).abs()), m.max(y.abs())))
}

/// Greedy tokens up to eos or `most`, and the milliseconds a token took.
fn greedy(chat: &mut Chat, logits: Vec<f32>, most: usize) -> (Vec<u32>, f64) {
    let settings = sample::Settings { temperature: 0.0, top_k: 0, top_p: 1.0, penalty: 1.0 };
    let clock = Instant::now();
    let (tokens, steps) = chat.generate(logits, most, &settings, &mut sample::Rng::new(0),
                                        &|| clock.elapsed().as_secs_f64() * 1000.0).expect("generate");
    (tokens, steps.iter().sum::<f64>() / steps.len().max(1) as f64)
}

fn texts(chat: &Chat, dir: &Path, meta: &Value) {
    let (texts, ids, decoded) = (strings(dir, "text"), sequences(dir, "ids", "id_offsets"), strings(dir, "decoded"));
    let (mut same, mut same_text, mut shown) = (vec![false; texts.len()], 0, 0);
    for (k, text) in texts.iter().enumerate() {
        let got = chat.tokenizer.encode(text);
        same[k] = got == ids[k];
        if !same[k] && shown < 5 {
            shown += 1;
            println!("tokenize differs: {text:?}\n  want {:?}\n  got  {got:?}", ids[k]);
        }
        let text = chat.tokenizer.decode(&ids[k]);
        if text == decoded[k] {
            same_text += 1;
        } else if shown < 5 {
            shown += 1;
            println!("decoding differs: {:?}\n  want {:?}\n  got  {text:?}", ids[k], decoded[k]);
        }
    }
    let groups: Vec<String> = meta["groups"].as_array().unwrap().iter().map(|g| {
        let (a, b) = (g[1].as_u64().unwrap() as usize, g[2].as_u64().unwrap() as usize);
        format!("{} {} / {}", g[0].as_str().unwrap(), same[a..b].iter().filter(|&&s| s).count(), b - a)
    }).collect();
    println!("texts: {} / {} give the same ids ({}), {same_text} / {} the same decoding of their ids ({} tokens)",
             same.iter().filter(|&&s| s).count(), texts.len(), groups.join(", "), texts.len(),
             ids.iter().map(Vec::len).sum::<usize>());
}

fn decode(chat: &Chat, dir: &Path) {
    let (sequences, want) = (sequences(dir, "ids", "id_offsets"), strings(dir, "text"));
    let mut same = 0;
    for (ids, want) in sequences.iter().zip(&want) {
        let got = chat.tokenizer.decode(ids);
        if &got == want {
            same += 1;
        } else {
            println!("decoding differs: {ids:?}\n  want {want:?}\n  got  {got:?}");
        }
    }
    println!("decode: {same} / {} id sequences give the same text", sequences.len());
}

/// One prompt from an empty cache; the hidden states' largest differences and values go into `hidden`.
fn prompt(chat: &mut Chat, dir: &Path, meta: &Value, most: usize, hidden: &mut Vec<(f32, f32)>) {
    let ids = array(dir, "ids").u32s();
    let n = meta["prompt_tokens"].as_u64().unwrap() as usize;
    let same_ids = chat.tokenizer.encode(meta["prompt"].as_str().unwrap()) == ids[..n];
    let (want, want_hidden) = (array(dir, "logits").f32s(), array(dir, "hidden"));
    let size = ids.len() * want_hidden.shape[2];
    hidden.resize(want_hidden.shape[0], (0.0, 0.0));
    let want_hidden = want_hidden.f32s();
    let mut states = Vec::new();
    chat.reset();
    let all = chat.model.forward_hidden(&ids, &mut chat.cache, true, |h| states.push(h.to_vec()));
    assert_eq!(states.len(), hidden.len());
    for (l, state) in states.iter().enumerate() {
        let (d, m) = diff(state, &want_hidden[l * size..(l + 1) * size]);
        hidden[l] = (hidden[l].0.max(d), hidden[l].1.max(m));
    }
    let (every, values) = diff(&all, &want);
    let vocab = chat.model.config.vocab;
    let row = &want[(n - 1) * vocab..n * vocab];
    chat.reset();
    let start = Instant::now();
    let logits = chat.prefill(&ids[..n]).expect("prefill");
    let prefill = start.elapsed().as_secs_f64() * 1000.0;
    let (last, same_top) = (diff(&logits, row).0, argmax(&logits) == argmax(row));
    let (tokens, step) = greedy(chat, logits, most);
    let name = dir.file_name().unwrap().to_string_lossy();
    println!("{name}, {n} + {} tokens: prompt ids same {same_ids}, max |logit diff| {every:.2e} at every position \
              (values up to {values:.1}), {last:.2e} at the last, same argmax {same_top}, greedy same {} | {} | \
              prefill {prefill:.0} ms, {step:.1} ms/token (native)",
             ids.len() - n, tokens == ids[n..], chat.tokenizer.decode(&tokens));
}

fn replies(chat: &mut Chat, dir: &Path, meta: &Value, most: usize) {
    let (prompts, want_greedy) = (sequences(dir, "ids", "id_offsets"), sequences(dir, "greedy", "greedy_offsets"));
    let want = array(dir, "logits").f32s();
    let vocab = chat.model.config.vocab;
    let (mut same_ids, mut same_top, mut same, mut fed, mut steps) = (0, 0, 0, 0, 0.0);
    let (mut worst, mut values) = (0f32, 0f32);
    chat.reset();
    for (k, ids) in prompts.iter().enumerate() {
        same_ids += (chat.tokenizer.encode(meta["prompts"][k].as_str().unwrap()) == *ids) as usize;
        let (logits, n) = chat.prefill_reusing(ids).expect("prefill");
        let row = &want[k * vocab..(k + 1) * vocab];
        let (d, m) = diff(&logits, row);
        (worst, values, fed) = (worst.max(d), values.max(m), fed + n);
        same_top += (argmax(&logits) == argmax(row)) as usize;
        let (tokens, step) = greedy(chat, logits, most);
        steps += step;
        if tokens == want_greedy[k] {
            same += 1;
        } else {
            println!("reply differs: {} {:?}\n  want {}\n  got  {}", meta["cards"][k].as_str().unwrap(),
                     meta["utterances"][k].as_str().unwrap(), meta["replies"][k].as_str().unwrap(),
                     chat.tokenizer.decode(&tokens));
        }
    }
    let k = prompts.len();
    println!("replies: {same} / {k} greedy replies the same, prompt ids same {same_ids} / {k}, same argmax {same_top} / \
              {k}, max |last logit diff| {worst:.2e} (values up to {values:.1}) | {:.0} tokens fed a prompt, \
              {:.1} ms/token (native)", fed as f64 / k as f64, steps / k as f64);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = chibi_core::memory::leak_aligned(&std::fs::read(&args[1]).expect("read the GGUF"));
    let dump = PathBuf::from(&args[2]);
    let file = chibi_core::gguf::read(bytes).expect("read the GGUF");
    let sha = file.str("chibi.checkpoint.sha256").expect("the checkpoint's sha256").to_owned();
    let mut chat = Chat::new(bytes).expect("load the model");
    println!("kinds {:?}", chat.model.kinds);
    let defaults: Value = serde_json::from_str(&chat.defaults).unwrap();
    let most = defaults["sampling"]["max_new_tokens"].as_u64().unwrap() as usize;

    let dir = dump.join("texts");
    texts(&chat, &dir, &meta(&dir, &sha));
    let dir = dump.join("decode");
    meta(&dir, &sha);
    decode(&chat, &dir);

    let mut folders: Vec<PathBuf> = std::fs::read_dir(dump.join("prompts")).expect("the prompts")
        .map(|e| e.unwrap().path()).filter(|p| p.join("meta.json").exists()).collect();
    folders.sort();
    let mut hidden = Vec::new();
    for dir in &folders {
        prompt(&mut chat, dir, &meta(dir, &sha), most, &mut hidden);
    }
    let layers: Vec<String> = hidden.iter().enumerate().map(|(l, (d, m))| {
        format!("{} {d:.1e} ({m:.1})", if l == 0 { "embeddings".to_owned() } else { l.to_string() })
    }).collect();
    println!("hidden states over the prompts, max |diff| (max |value|) after each layer: {}", layers.join(", "));

    let dir = dump.join("replies");
    replies(&mut chat, &dir, &meta(&dir, &sha), most);
}
