// Mecari (https://github.com/google/mecari), Google's Japanese pronunciation and pitch-accent predictor, as the reader
// of chibi-tts in place of chibi-yomi:
//
//   const speaker = await load("chibi-tts", { reader: await loadMecari() });
//
// Google publishes no package of Mecari. This drives the build of its demo page (mecari_wasm_wrapper.js and .wasm)
// with the model mecari_prons_pitch, which writes long vowels with ー and は as わ, and gives the accent phrases and
// where the pitch falls in each. That build's interface is the demo's own and its files are replaced with each build
// of the page, so the script and the .wasm are in this package, in google/, as simulacra-inc/mecari-web has them at
// the revision files.mjs names; the model is fetched from there.
import { fetchBytes, fetchChecked } from "chibi-runtime";
import { layer1 } from "chibi-runtime/tts";
import files from "./files.mjs";

const MODEL = "mecari_prons_pitch";
const HUB = "https://huggingface.co";

// Whether layer1 reads a ー after the kana of a phrase: as the last vowel before it, or as ん once more after ん.
const lengthens = (kana) => /[^んンっッー']/.test(kana) || /[んン][ー']*$/.test(kana);

/**
 * The reading of what Mecari gave for a sentence, as layer1 takes it: きょ'ーわ/い'ー/て'んきですね. `tokens` is
 * analyze's: each with `parts`, {moras, falls, starts, pause, silent}.
 */
export function reading(tokens) {
  const phrases = [];
  let open = false;
  for (const part of tokens.flatMap((token) => token.parts)) {
    if (part.pause || part.silent) {
      // A pause ends the phrase before it. A mark that is not spoken (「, !) leaves the phrase as it is.
      if (part.pause && phrases.length) {
        phrases[phrases.length - 1].pause = true;
        open = false;
      }
      continue;
    }
    // Mecari gives a lone ー as a pause but ーー as it is written; a ー with no vowel or ん before it in its phrase is
    // left out, since layer1 has nothing to lengthen and would refuse the whole sentence.
    const before = part.starts || !open ? "" : phrases[phrases.length - 1].kana;
    const moras = [];
    let falls = part.falls;
    part.moras.forEach((mora, j) => {
      if (mora !== "ー" || lengthens(before + moras.join(""))) moras.push(mora);
      else if (j < part.falls) falls -= 1;
    });
    if (!moras.length) {
      if (part.starts) open = false;
      continue;
    }
    if (part.starts || !open) {
      phrases.push({ kana: "", fallen: false, pause: false });
      open = true;
    }
    const phrase = phrases[phrases.length - 1];
    // A phrase has one fall; Mecari gives each part of it its own, and after the first the pitch is already low.
    if (falls > 0 && !phrase.fallen) {
      phrase.kana += `${moras.slice(0, falls).join("")}'${moras.slice(falls).join("")}`;
      phrase.fallen = true;
    } else {
      phrase.kana += moras.join("");
    }
  }
  return phrases.map((phrase, i) => phrase.kana + (i + 1 === phrases.length ? "" : phrase.pause ? "_" : "/")).join("");
}

// In Node the script asks for require and __dirname to read its .wasm file, which instantiateWasm below gives it
// instead.
async function wrapper() {
  const { default: define } = await import("./google/mecari_wasm_wrapper.mjs");
  if (!globalThis.process?.versions?.node) return define();
  // The module's name is a variable so that a bundler for the browser leaves it alone.
  const name = "node:module";
  const { createRequire } = await import(/* webpackIgnore: true */ /* @vite-ignore */ name);
  return define(createRequire(import.meta.url), import.meta.filename, import.meta.dirname);
}

const trimmed = (url) => String(url).replace(/\/+$/, "");

/**
 * A reader of Mecari, for load's `reader`. Its model is fetched from `base` (in <base>/mecari-web/) or `hub`, checked
 * against files.mjs, and kept in Cache Storage unless `cache` is false; `progress` gets the fraction received. The
 * reader also has analyze(sentence), Mecari's tokens, and reading(sentence), the kana that read_layer1 makes layer 1 of.
 */
export async function loadMecari({ base, hub = HUB, cache, progress } = {}) {
  const where = base ? `${trimmed(base)}/mecari-web/${files.model.file}`
                     : `${trimmed(hub)}/${files.repository}/resolve/${files.revision}/${files.model.file}`;
  const [start, binary, model] = await Promise.all([
    wrapper(),
    fetchBytes(new URL(`./google/${files.wasm.file}`, import.meta.url)),
    fetchChecked(where, files.model, { cache, progress }),
  ]);
  const wasm = await new Promise((resolve, reject) => {
    start({
      // The build takes no wasmBinary, and would fetch the .wasm file from beside the script.
      instantiateWasm(imports, done) {
        WebAssembly.instantiate(binary, imports).then(({ instance, module }) => done(instance, module), reject);
      },
    }).then(resolve, reject);
  });
  const engine = new wasm.MecariWebDemoEngine();
  const check = (status, what) => {
    try {
      if (!status.ok) throw new Error(`Mecari, ${what}: ${status.message}`);
    } finally {
      status.delete();
    }
  };

  const decompressor = new wasm.StreamingXzDecompressor();
  try {
    const step = 1 << 20;
    for (let at = 0; at < model.length; at += step) {
      const piece = model.subarray(at, at + step);
      const pointer = wasm.AllocBuffer(piece.length);
      if (!pointer) throw new Error("Mecari is out of memory");
      try {
        wasm.HEAPU8.set(piece, pointer);
        check(decompressor.feedChunkPtr(pointer, piece.length), "decompressing the model");
      } finally {
        wasm.FreeBuffer(pointer);
      }
    }
    check(engine.loadModelFromDecompressor(MODEL, decompressor), "loading the model");
  } finally {
    decompressor.delete();
  }

  const moras = (pronunciation) => {
    const vector = wasm.MecariWebDemoEngine.splitIntoMorasForRuby(pronunciation);
    try {
      return Array.from({ length: vector.size() }, (_, i) => vector.get(i));
    } finally {
      vector.delete();
    }
  };

  /** Mecari's tokens for a sentence: [{surface, parts: [{pronunciation, moras, falls, starts, pause, silent}]}]. */
  function analyze(sentence) {
    const result = engine.analyze(MODEL, sentence);
    try {
      if (!result.ok) check(result.status, `reading ${sentence}`);
      const value = result.value;
      const vector = value.tokens;
      try {
        const tokens = [];
        for (let i = 0; i < vector.size(); i++) {
          const token = vector.get(i);
          const raw = token.pronParts;
          const parts = [];
          for (let j = 0; j < raw.size(); j++) {
            const part = raw.get(j);
            const pronunciation = part.pronunciation;
            // Mecari's special pronunciations: sil-… is a pause, ∅ a mark that is not spoken, * one it has no reading for.
            const special = Boolean(wasm.MecariWebDemoEngine.isSpecialPronunciation(pronunciation));
            parts.push({
              pronunciation,
              moras: special ? [] : moras(pronunciation),
              falls: part.hasAccent ? part.accentType : 0,
              starts: Boolean(part.phraseStart),
              pause: special && pronunciation.startsWith("sil"),
              silent: special && !pronunciation.startsWith("sil"),
            });
          }
          raw.delete();
          tokens.push({ surface: token.surface, parts });
          token.delete();
        }
        return tokens;
      } finally {
        vector.delete();
        value.delete();
      }
    } finally {
      result.delete();
    }
  }

  return {
    analyze,
    reading: (sentence) => reading(analyze(sentence)),
    read_layer1(sentence) {
      const kana = reading(analyze(sentence));
      // What has nothing to read is not spoken, as with chibi-yomi.
      return kana ? layer1(kana, { sentence }) : { symbols: [], pitch: [] };
    },
  };
}
