# chibi-runtime-mecari

[Mecari](https://github.com/google/mecari), Google's Japanese pronunciation and pitch-accent predictor, as the reader
of chibi-tts in [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime), in place of chibi-yomi.

```sh
npm install chibi-runtime chibi-runtime-mecari
```

```js
import { load } from "chibi-runtime/tts";
import { loadMecari } from "chibi-runtime-mecari";

const speaker = await load("chibi-tts", { reader: await loadMecari() });
```

`loadMecari` fetches Mecari's model `mecari_prons_pitch` (25 MB) from
[simulacra-inc/mecari-web](https://huggingface.co/simulacra-inc/mecari-web) at the revision `files.mjs` names, checks
its size and SHA-256, and keeps it in Cache Storage. `base` takes it from `mecari-web/models/` of your own folder,
`hub` from a mirror of Hugging Face, and `cache: false` keeps nothing. The reader also has `analyze(sentence)`, Mecari's
tokens, and `reading(sentence)`, the kana it gives chibi-tts.

## What is in the package

Google publishes no package of Mecari. The script and the WebAssembly file of
[Mecari's demo page](https://google.github.io/mecari/) are in `google/`, with Google's license:

| File | What it is |
| --- | --- |
| `google/mecari_wasm_wrapper.mjs` | `mecari_wasm_wrapper.js`, unchanged but for its first line (`#!/usr/bin/env node`), inside a function that the module exports |
| `google/mecari_wasm_wrapper.wasm` | Mecari, compiled to WebAssembly, unchanged |
| `google/LICENSE` | The license of google/mecari (Apache-2.0) |

They are copied from simulacra-inc/mecari-web, whose README says which commit of google/mecari the demo page was built
from, when `npm pack` runs `tools/mecari.mjs` of chibi-runtime, and that script checks each file against the SHA-256
in `files.mjs`. The package runs no code it fetches, and a Content-Security-Policy needs only `'wasm-unsafe-eval'` for
it, as for chibi-runtime.

This package is not made or endorsed by Google.
