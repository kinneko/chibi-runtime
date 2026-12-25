# chibi-runtime-mecari

This package drives the build of Mecari's demo page, whose interface is not a published one, so it is tried again with
each newer build. `files.mjs` names that build's files and the model, and `../tools/mecari.mjs` copies the script and the
.wasm into `google/`, which is generated.

## A newer build of Mecari

simulacra-inc/mecari-web on Hugging Face is a copy of Google's files, unchanged: the script and .wasm of Mecari's demo
page and the model `mecari_prons_pitch`, laid out as on that page, with a README that says which commit and release each
is from.

1. Upload the newer files there as a new commit. Never rewrite the history: released packages fetch the older revisions.
2. Write the revision and the files' sizes and hashes into `files.mjs`, and run `node tools/mecari.mjs`.
3. Try `examples/readers/`.

## Release

- As chibi-runtime is, from this folder: `npm pack`, which runs `tools/mecari.mjs`, then the tarball tried in an empty
  project with chibi-runtime, then published.
- The version goes by chibi-runtime's rule, and the Git tag is `mecari-v<version>`.
- The peer dependency names the oldest chibi-runtime the package works with and no newest one, so that a release of
  chibi-runtime needs none of this package.
