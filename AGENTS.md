# AGENTS.md

Rust runtimes that run the chibi models (chibi-asr, chibi-tts, chibi-yomi, chibi-llm) in the browser as WebAssembly with
SIMD, on one thread. Each model repository trains its model and gives checkpoints (`model.safetensors` and a `config.json`
with every constant) and a Python package that is the reference for what the model computes, text processing included.
This repository converts the checkpoints to its own GGUF form, runs them, and checks them against that reference. Nothing
of GGUF, wasm or the browser belongs in a model repository.

## Layout

- `reference/<model>/`: a uv environment that pins the model repository by commit; `pins.py` names the released
  checkpoints by hash, `convert.py` writes one GGUF file from a checkpoint (any the reference package reads, such as a
  user's fine-tuned one; `--pinned` takes only those pins.py names), `dump.py` writes each stage's tensors on fixed
  inputs to `out/`.
  `reference/common/` holds the GGUF writer, the quantization and the dump folder (one .npy file a stage and a meta.json
  that names the checkpoint by the sha256 convert.py writes).
- `crates/core/`: what two or more runtimes use. `crates/<model>/`: one runtime, with `src/layout.rs` declaring its file's
  keys and tensors, `src/web.rs` its wasm interface, and `examples/check.rs` (`--example check-<model>`) comparing it with
  the dumps.
- `js/` is the npm package chibi-runtime (with `dist/`, as `package.json` lists): `catalog.mjs` names each model's files
  on Hugging Face with their size and SHA-256, `fetch.mjs` fetches and checks them, and `asr.mjs`, `tts.mjs`, `yomi.mjs`
  and `llm.mjs` each load one model. `layer1.mjs` is a port of `crates/yomi/src/layer1.rs`: a change to either changes
  the other in the same commit, and `tools/check/layer1.mjs` compares the two and writes `test/layer1.json`.
- `web/` is the page that tries the models, `examples/` holds pages that show one use, and `tools/` builds, serves,
  measures and writes the catalog. The figures and badges in `assets/` are drawn outside the repository.
- `mecari/` is the npm package chibi-runtime-mecari, Google's Mecari as a reader of chibi-tts; `mecari/AGENTS.md` says how
  it is updated and released. chibi-runtime-lexibit, another reader, is its author's package
  (github.com/sizumita/lexibit-yomi), and no copy of it is kept here.
- `target/`, `dist/`, `mecari/google/` and `reference/*/out/` are generated. Model files and audio stay out of Git.

## GGUF

- One file per model holds everything that works only with its weights: the weights, constants, vocabularies, the
  phoneme symbols in id order, the voice names. A dictionary works with any version of the weights and is replaced or
  extended by users, so it is a file of its own with a versioned format, attached through the runtime's API.
- `general.architecture` names the model and `chibi.layout` the version of its layout. The identity is in GGUF's `general.*`
  keys. Each constant of the checkpoint's config.json that the runtime uses or checks is one typed key named by its path,
  such as `chibi-asr.decoding.beam`; constants only training uses are left out. A reader asks for the architecture and the
  layout first, then refuses a missing or mistyped key and a tensor too many or too few. Every tensor keeps its checkpoint
  name.
- Matrices keep the checkpoint's `[outputs, inputs]`, so Q8_0 and Q4_1 blocks run along the inputs. A matrix's inputs are
  reordered only where a runtime builds its input patches in another order, so that each output adds its inputs as it
  always did; a float32 file then gives bit-identical outputs whatever the layout. The tensors that are quantized are the
  matrices whose inputs are a multiple of 32, less the small output layers and convolution kernels each converter keeps
  in float32.
- A layout and its converter change in one commit; a new layout raises `chibi.layout` and every file is converted again.
  Every runtime reads layout 2, which `reference/<model>/convert.py` writes (2026-11-24).

## Code

- The model repository's package is the reference. A runtime that disagrees with a dump is fixed; a model that should
  compute otherwise changes in its repository first.
- A change not meant to change outputs keeps them bit-identical; compare the old and the new build on the same inputs.
- A change meant to change outputs is a commit of its own and passes the model's evaluation: greedy replies and eval loss
  for chibi-llm, CER for chibi-asr, the user's listening for chibi-tts.
- A change for speed or memory gives the numbers before and after from `tools/bench` in its commit message. A change to
  `crates/core` runs every model's check and bench.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part, not to meet a
  line count.
- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint that keeps outputs matching the reference, or why the simpler way was rejected.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-<model> holds the model repository's checkpoint at its top and this
  repository's files under `chibi-runtime/`: `chibi-<model>-int8.gguf` and `chibi-<model>-int4.gguf`. A release of the
  npm package fetches them at the revision it was checked with:

  ```sh
  node tools/catalog.mjs stage <dir> asr=<checkpoint> tts=<checkpoint> yomi=<checkpoint> llm=<checkpoint>
  hf upload simulacra-inc/chibi-asr <dir>/chibi-asr/chibi-runtime chibi-runtime     # and each other model
  node tools/catalog.mjs pin
  node tools/bench/browser.mjs package --file ...                                  # the staged files, by name
  npm pack                                       # then install the tarball in an empty project and try it
  npm publish chibi-runtime-<version>.tgz        # the tarball that was tried, not a new build
  ```

- The package's `dist/` is what `node tools/build.mjs` gives at its tag, with the Rust of `rust-toolchain.toml` and the
  wasm-bindgen of `Cargo.toml`, so that anyone can rebuild it and compare. A newer Rust is a commit of its own.
- `stage` converts the pinned checkpoints (`convert.py --pinned`) and writes the files' sizes and hashes into
  `js/catalog.mjs`; `pin` refuses a file on Hugging Face that differs from them and writes each repository's revision.
  The package's version began at the models' 0.1.0 and goes on by itself: a release that adds to or changes the
  interface raises the minor version, one that only fixes or speeds it up raises the patch. Its Git tag is `v<version>`.
- A package runs only code it holds. What it fetches when it runs is data, a model or a dictionary, checked against
  the size and SHA-256 the package names; a reviewer of the package reads all it can run.
- The reader packages use `fetchBytes` and `fetchChecked` of the package's root, and `layer1` (with `long`) and `load`'s
  `reader` of `chibi-runtime/tts`; they have no `read_layer1_with_words`, so a Speaker with one refuses `words`. Before a
  release that changes one of these, try both in `examples/readers/`, release chibi-runtime-mecari with it, and tell
  chibi-runtime-lexibit's author what changes.

## Workflow

- Before committing: `cargo test --release`, `node tools/build.mjs`, and the check and bench of each model the change
  touches. Speed is measured in headless Chromium on the Mac; phones at milestones.
- Commit to main as the work goes, with one English sentence in the imperative and a body that says what and why.
- No docs/: AGENTS.md and README.md are the documentation, and both stay short. What concerns one folder goes in that
  folder's own README.md or AGENTS.md, and why something changed goes in the commit message.
