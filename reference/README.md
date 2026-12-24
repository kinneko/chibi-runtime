# The reference

The model repositories, [chibi-asr](https://github.com/simulacra-inc/chibi-asr),
[chibi-tts](https://github.com/simulacra-inc/chibi-tts), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) and
[chibi-llm](https://github.com/simulacra-inc/chibi-llm), give the checkpoints and the Python package that is the
reference for what each model computes. `<model>/` pins that package by commit. Its `convert.py` writes a checkpoint as
this repository's GGUF file, and its `dump.py` writes what the reference computes on fixed inputs, which a check compares
the runtime with:

```sh
cd reference/asr
uv run python convert.py ~/chibi-asr/runs/base out/chibi-asr-int8.gguf --weights q8
uv run python dump.py ~/chibi-asr/runs/base out/clips clips/*.wav
cd ../..
cargo run --release -p chibi-asr --example check-asr -- reference/asr/out/chibi-asr-int8.gguf reference/asr/out/clips
node tools/bench/browser.mjs asr --file model=<model.gguf> --file audio=<audio.bin> --file meta=<audio.json>
```
