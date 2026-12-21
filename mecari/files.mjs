// The files of simulacra-inc/mecari-web this package is made of, at the revision they were checked at. tools/mecari.mjs
// copies the script, the .wasm and Google's LICENSE into google/ when the package is packed; the model is fetched when
// a page loads Mecari.
export default {
  repository: "simulacra-inc/mecari-web",
  revision: "41b8a8faf84375525da1f8103066c6da9a260897",
  script: { file: "mecari_wasm_wrapper.js", size: 122851, sha256: "fbe89a8e06d1f5d9e489d2cc743d406f877d68fb1ed5dcecf58fca666ed03bc9" },
  wasm: { file: "mecari_wasm_wrapper.wasm", size: 3898491, sha256: "69c14d61eba02209a4a400afef22d891a5647f79cde2496fe0b2b48e3bcadc1e" },
  license: { file: "LICENSE", size: 11357, sha256: "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4" },
  model: { file: "models/mecari_prons_pitch.bin.xz", size: 25312888, sha256: "661a8400f6e15a846ba435a8cb00023c32d87fa724ef3b0850cb06c93bcef3d8" },
};
