<p align="center"><img src="assets/banner.png" alt="chibi-runtime" width="768"></p>

<p align="center">The chibi speech and language models in the browser, as small WebAssembly modules written in Rust.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#your-own-model">Your own model</a> · <a href="#another-reader">Another reader</a> · <a href="#development">Development</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Models: asr, tts, yomi and llm" src="assets/badges/models.svg">
  <img alt="WebAssembly: 178 to 302 KB per model" src="assets/badges/wasm.svg">
  <img alt="SIMD on one thread" src="assets/badges/simd.svg">
  <img alt="Rust 2024 edition" src="assets/badges/rust.svg">
</p>

Each npm release pins the Hugging Face revision, size and SHA-256 of every model and dictionary in its catalog.

## Benchmarks

Each model in Chrome on an Apple M5, on one thread: chibi-asr on 500 sentences of JSUT, chibi-tts reading sentences with
chibi-yomi, and chibi-llm replying to 60 prompts. The SIMD column is for browsers without relaxed SIMD.

<table><tr>
<td><img src="assets/benchmarks-speed.png" alt="Times faster than real time in the browser" width="420"></td>
<td><img src="assets/benchmarks-memory.png" alt="WebAssembly memory and model file size" width="420"></td>
</tr></table>

| Model | Weights | Relaxed SIMD | SIMD | Memory | Model file | Module |
|---|---|---|---|---|---|---|
| chibi-asr | int8 | 29.7× real time | 20.6× real time | 61.3 MB | 30.0 MB | 302 KB |
| chibi-tts with chibi-yomi | int4 | 103.2× real time | 47.2× real time | 10.3 MB | 3.1 MB | 178 KB |
| chibi-yomi | int4 | 4.4 ms per sentence | 14.2 ms | 11.1 MB | 6.8 MB | 225 KB |
| chibi-llm | int8 | 16.1 ms per token | 16.3 ms | 88.9 MB | 71.3 MB | 199 KB |

Times faster than real time is the length of the audio divided by the time it took. chibi-asr's includes the half second
of silence it reads on each side of an utterance, and chibi-llm reads a prompt at 1.16 ms per token (1.87 ms with SIMD).

## Architecture

<p align="center"><img src="assets/architecture.png" alt="How chibi-runtime runs the models in a page" width="900"></p>

Each model is a WebAssembly module that runs one model file on one thread, with relaxed SIMD where the browser has it
and SIMD elsewhere; chibi-tts reads its text with chibi-yomi's module. The modules share chibi-core, which reads GGUF
files and multiplies matrices with weights in float32, float16, int8 or int4. Nothing is sent to a server.

## Install

```sh
npm install chibi-runtime
```

The package holds the four modules (1.9 MB in all). In the browser it needs WebAssembly SIMD; Node.js 22 or later also
runs it.

## Quick start

Each model has its own entry, so that a bundler takes only the modules a page uses. `load` fetches the model file from
Hugging Face by name and keeps it in the browser's cache. It checks the size and SHA-256 on every load. If a cached
file fails either check, the loader discards it and tries the download once more.

```js
import { load as loadAsr } from "chibi-runtime/asr";
import { load as loadTts } from "chibi-runtime/tts";
import { load as loadLlm } from "chibi-runtime/llm";

const recognizer = await loadAsr("chibi-asr");               // int8; "chibi-asr:int4" for the smaller file
const result = JSON.parse(recognizer.recognize(samples));    // samples: an Int16Array at 16 kHz
console.log(result.sel, result.kana);                        // the text, and its reading in katakana

const speaker = await loadTts("chibi-tts");                  // reads the text with chibi-yomi
const { audio, sampleRate } = speaker.speak("今日はいい天気ですね。", { voice: "mio" });

const chat = await loadLlm("chibi-llm");
const reply = chat.reply(card, [{ role: "user", content: "ただいま、今日めっちゃ疲れた。" }]);   // card: the character
```

A name alone means int8 for chibi-asr and chibi-llm and int4 for chibi-tts and chibi-yomi; `:int8` or `:int4` picks the
other. `chibi-runtime/yomi` gives chibi-yomi's Reader on its own. Run each model in a Web Worker, as `web/*.worker.mjs`
does, so that the page stays responsive.

`recognize` reads one utterance: chibi-asr was trained on utterances of up to 20 s, and it drops a last sentence that
the audio cuts short. For a microphone, a `Listener` takes the recording as it arrives. It ends an utterance where the
speaker pauses and gives its final text there, and it reads each 0.64 s of audio once, so a long recording costs no
more per caption than a short one:

```js
const listener = recognizer.listen();                         // listen(0.8) waits for a longer pause than 0.6 s

// For each piece of the microphone's audio, an Int16Array at 16 kHz of any length:
const { utterances, partial } = JSON.parse(listener.push(samples));
for (const u of utterances) console.log(u.text, u.kana);      // the utterances that ended in this piece
caption.textContent = partial;                                // the one being spoken, so far

// When the recording stops, the utterance being spoken ends there:
const rest = JSON.parse(listener.finish()).utterances;
listener.free();
```

An utterance is what `recognize` gives for it, with its `text`, its `start` and `end` in the recording in seconds, and
the `ms` it took. The pauses are found by the level of the audio, with no other model. An utterance that passes 10 s
ends at a pause of 0.2 s, and at 15 s without one. `web/asr.worker.mjs` and `web/mic.worklet.js` show a microphone
feeding one.

To serve the files from your own server, download them in the layout of the Hugging Face repositories, at the revision
`catalog` gives for each, and pass the folder as `base`. Every file a model needs then comes from there, chibi-yomi's
dictionary included, and is checked all the same:

```sh
hf download simulacra-inc/chibi-tts chibi-runtime/chibi-tts-int4.gguf --revision <revision> --local-dir models/chibi-tts
hf download simulacra-inc/chibi-yomi chibi-runtime/chibi-yomi-int4.gguf words.tsv --revision <revision> --local-dir models/chibi-yomi
```

```js
const speaker = await loadTts("chibi-tts", { base: "/models" });
```

`hub` names a mirror of Hugging Face with the same paths and API instead.

## Your own model

A model you trained or fine-tuned with chibi-asr, chibi-tts (`add-voice` too), chibi-yomi or chibi-llm runs the same
way. Convert its checkpoint with the model's converter in `reference/` of a clone of this repository (uv sets up its
environment), upload the file to a repository on the Hub under `chibi-runtime/`, as the catalog's repositories have it,
and load the repository by its ID:

```sh
cd reference/tts
uv run python convert.py <your checkpoint> chibi-tts-int4.gguf --weights q4
hf upload you/your-chibi-tts chibi-tts-int4.gguf chibi-runtime/chibi-tts-int4.gguf
```

```js
const speaker = await loadTts("you/your-chibi-tts");          // main; { revision } for a branch, tag or commit
```

The converter takes any checkpoint whose config.json the pinned reference package reads, and refuses the others; for
chibi-llm, convert what `chibi-llm vocab` writes. For a repository ID, `load` gets the size and hash from the Hub
(SHA-256 for LFS files, Git blob ID otherwise). Use a trusted Hub and repository and set `revision` to a full commit
ID to keep the model fixed. A chibi-yomi repository may hold its own `words.tsv`; without
one, the Reader uses chibi-yomi's dictionary. To try a file before uploading it, pass its bytes, as in
`loadTts(new Uint8Array(await file.arrayBuffer()))`. Verify any bytes you pass directly before calling `load`.
Writing `base_model: simulacra-inc/chibi-tts` and the tag
`chibi-runtime` in the repository's card lets others find it.

## Another reader

chibi-tts speaks what a reader gives it for each sentence, and the reader need not be chibi-yomi: `load` takes any object
with `read_layer1(sentence)` as `reader`, and then does not fetch chibi-yomi. `layer1` makes what `read_layer1` returns
from a reading written in kana, with `'` after the mora where the pitch falls in its accent phrase, `/` between accent
phrases and `_` at a pause:

```js
import { load, layer1 } from "chibi-runtime/tts";

const reader = {
  read_layer1(sentence) {
    const reading = g2p(sentence);               // yours: 箸を持って、橋を渡る。 -> ハ'シヲ/モ'ッテ_ハシ'ヲ/ワタル
    return layer1(reading, { sentence });        // the sentence gives the final mark: 。 ？ or ！
  },
};
const speaker = await load("chibi-tts", { reader });
```

A phrase without `'` is flat, and `'` at a phrase's end is a fall after its last mora. Hiragana reads as katakana. Write a
long vowel with ー (トーキョー); トウキョウ is spoken as it is written. chibi-tts takes its accents from the reader, so a
reading without them sounds flat. `read_layer1` is called for one sentence at a time, in NFKC (？ as ?), and returns at
once, not a promise. What it returns is `{ symbols, pitch }`, the phones between `<bos>` and `<eos>` with the pitch of
each one's mora, which `Layer1` in `js/tts.d.ts` describes for a reader that makes it itself.

[chibi-runtime-mecari](mecari/), a package of its own, is such a reader, made of
[Mecari](https://github.com/google/mecari), Google's Japanese pronunciation and pitch-accent predictor:

```js
import { load } from "chibi-runtime/tts";
import { loadMecari } from "chibi-runtime-mecari";

const speaker = await load("chibi-tts", { reader: await loadMecari() });
```

It has the build of Mecari's demo page in it, and fetches one of Mecari's models (25 MB) from
[simulacra-inc/mecari-web](https://huggingface.co/simulacra-inc/mecari-web), a copy of Google's files at a fixed
revision, and checks it as chibi-runtime checks a model.

Mecari reads a sentence of 30 characters in 3.1 ms where chibi-yomi takes 8.2 ms, and takes 182 MB of memory where
chibi-yomi takes 77 MB (Node.js 22 on an Apple M5, 1,000 sentences, 2026-12-20). chibi-yomi is the default, at a
quarter of the download. On 17,575 sentences close to chibi-yomi's own training text, the two gave the same phones for
92%; their accents were not compared. The page in `examples/mecari/` speaks a text with each, side by side.

## Development

```sh
git clone https://github.com/simulacra-inc/chibi-runtime.git
cd chibi-runtime
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
node tools/build.mjs        # dist/<model>/web/<simd|relaxed>/
node tools/mecari.mjs       # mecari/google/, the files of Google's that chibi-runtime-mecari runs
npm install --prefix mecari # chibi-runtime, linked, for mecari/'s tests
node --test                # model downloads, cache checks and readings
node tools/serve.mjs        # http://127.0.0.1:8800/, a page that tries the models
```

`rust-toolchain.toml` names the Rust that built the published package, and `Cargo.toml` the wasm-bindgen. With them,
the build of a release's tag gives the same bytes as its package on any path, from 0.3.0 on, which you can check:

```sh
git checkout v0.3.0 && node tools/build.mjs
npm pack chibi-runtime@0.3.0 && tar xzf chibi-runtime-0.3.0.tgz
diff -r dist package/dist   # prints nothing
```

The page lists the model files written in `models.local.json`, which stays out of Git:

```json
[{ "id": "tts-small", "family": "tts", "label": "int4", "path": "~/models/chibi-tts-int4.gguf" }]
```

The model repositories, [chibi-asr](https://github.com/simulacra-inc/chibi-asr),
[chibi-tts](https://github.com/simulacra-inc/chibi-tts), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) and
[chibi-llm](https://github.com/simulacra-inc/chibi-llm), give the checkpoints and the Python package that is the
reference for what each model computes. `reference/<model>/` pins that package by commit and converts a checkpoint to
this repository's GGUF file, and its `dump.py` writes what the reference computes on fixed inputs, which a check
compares the runtime with:

```sh
cd reference/asr
uv run python convert.py ~/chibi-asr/runs/base out/chibi-asr-int8.gguf --weights q8
uv run python dump.py ~/chibi-asr/runs/base out/clips clips/*.wav
cd ../..
cargo run --release -p chibi-asr --example check-asr -- reference/asr/out/chibi-asr-int8.gguf reference/asr/out/clips
node tools/bench/browser.mjs asr --file model=<model.gguf> --file audio=<audio.bin> --file meta=<audio.json>
```

With float32 files the runtimes give what the reference gives: the same texts, readings, durations and replies.

## Acknowledgements

- The model files use the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) format of ggml (MIT) and its
  Q8_0 and Q4_1 blocks.
- [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) and [serde_json](https://github.com/serde-rs/json) (MIT or
  Apache-2.0).
- The page uses [M PLUS Rounded 1c](https://fonts.google.com/specimen/M+PLUS+Rounded+1c) (SIL Open Font License).
- The benchmarks use [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) basic5000.

## License

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). Each model's weights have the license of its repository.
