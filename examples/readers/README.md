# chibi-tts with each reader

A page that speaks each sentence of a text three times, read by chibi-yomi, by
[Mecari](https://github.com/google/mecari) and by [LexiBit-Yomi](https://github.com/sizumita/lexibit-yomi), and marks the
accent phrases that Mecari or LexiBit-Yomi reads differently from chibi-yomi. chibi-runtime-mecari, in `mecari/`, and
chibi-runtime-lexibit, from npm at the version `package.json` names, are the readers (see "Another reader" in the
[README](../../README.md#another-reader)); this page is `page.mjs` and `index.html`.

```sh
node tools/build.mjs                  # dist/
node tools/mecari.mjs                 # mecari/google/, Google's script and .wasm
npm ci --prefix examples/readers      # chibi-runtime-lexibit
node tools/serve.mjs                  # then http://127.0.0.1:8800/examples/readers/
```

The first load fetches 38 MB from Hugging Face: chibi-tts, chibi-yomi, Mecari's model, and LexiBit-Yomi's standard model
and dictionary.

## How the readers were measured

For the table in the main README, the download is the model and its dictionary, the time is the mean over 1,000 sentences
of 30 characters, and the memory is the WebAssembly module's (Node.js 22 on an Apple M5, chibi-runtime 0.4.0,
chibi-runtime-mecari 0.1.1 and chibi-runtime-lexibit 0.1.1, 2026-12-24). LexiBit-Yomi's smaller model,
`loadLexiBit({ variant: "fast" })`, takes 1.9 MB, 1.2 ms and 28 MB.

On 17,575 sentences close to chibi-yomi's own training text, chibi-yomi and Mecari gave the same phones for 92%; their
accents were not compared. LexiBit-Yomi leaves out a character it cannot read, such as Hangul, and its `read` lists it in
`unknowns`.

For a newer LexiBit-Yomi, raise the version in `package.json`, run `npm install` here, try the page, and measure again.

## How Mecari's output becomes a reading

Mecari gives each word's pronunciation in parts, and for each part whether it starts an accent phrase and after which of
its moras the pitch falls. `reading` in `mecari/index.mjs` writes that as `layer1` takes it:

| Mecari | Reading |
| --- | --- |
| a part that starts an accent phrase | `/` before it |
| a fall after the part's n-th mora | `'` after that mora; only the first fall of a phrase is kept |
| `sil-…`, which 、 。 and ？ are read as | `_`, a pause |
| `∅`, which 「 」 and ！ are read as | nothing |

The model writes long vowels with ー and the particles は, へ and を as わ, え and お, which is how `layer1` reads kana.
