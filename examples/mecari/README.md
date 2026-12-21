# chibi-tts with Mecari

A page that speaks each sentence of a text twice, once read by chibi-yomi and once read by
[Mecari](https://github.com/google/mecari), Google's Japanese pronunciation and pitch-accent predictor, and marks the
accent phrases the two read differently. chibi-runtime-mecari, in `mecari/`, is the reader (see "Another reader" in the
[README](../../README.md#another-reader)); this page is `page.mjs` and `index.html`.

```sh
node tools/mecari.mjs       # mecari/google/, Google's script and .wasm
node tools/serve.mjs        # then http://127.0.0.1:8800/examples/mecari/
```

The first load fetches 35 MB from Hugging Face: chibi-tts, chibi-yomi and Mecari's model.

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
