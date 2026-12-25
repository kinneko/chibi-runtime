// chibi-tts from the npm package: its build for this browser, a model file, and a Speaker that reads Japanese
// text with chibi-yomi and speaks it, sentence by sentence, as chibi-tts's demo does.
import { modelFile } from "./fetch.mjs";
import { finished, reader as symbolReader, sentences, shorter } from "./frontend.js";
import { initialised, place, relaxed } from "./load.mjs";
import { load as loadReader } from "./yomi.mjs";

/** chibi-tts's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/tts/web/relaxed/chibi_tts.js"), new URL("../dist/tts/web/relaxed/chibi_tts_bg.wasm", import.meta.url))
  : initialised(await import("../dist/tts/web/simd/chibi_tts.js"), new URL("../dist/tts/web/simd/chibi_tts_bg.wasm", import.meta.url));

const PITCH = ["", "L", "H", "F"];
// The model sometimes peaks above 1.0, which would clip in a 16-bit file; the whole clip is then scaled down.
const PEAK = 0.99;

export { layer1 } from "./layer1.mjs";

// A reader's layer 1 that is not of the layout would be spoken all the same, as other sounds than the text's.
function checked(layer) {
  const { symbols, pitch } = layer;
  if (!Array.isArray(symbols) || !Array.isArray(pitch) || symbols.length !== pitch.length) {
    throw new Error(`the reader's layer 1 needs as many pitch values as symbols; it has ${symbols?.length} symbols and ${pitch?.length} pitch values`);
  }
  if (symbols[0] !== "<bos>" || symbols[symbols.length - 1] !== "<eos>") {
    throw new Error("the reader's layer 1 starts with <bos> and ends with <eos>");
  }
  const wrong = pitch.find((value) => !Number.isInteger(value) || value < 0 || value >= PITCH.length);
  if (wrong !== undefined) throw new Error(`the reader's layer 1 has the pitch value ${wrong}; a pitch value is 0, 1, 2 or 3`);
  return layer;
}

// The frames that a `durations` function gave, for the runtime, where a wrong value would become 0 or another number.
function framesOf(given, count) {
  if (!Array.isArray(given) && !ArrayBuffer.isView(given)) throw new Error("durations returns the frames of each symbol, an array");
  if (given.length !== count) throw new Error(`durations returns the frames of each symbol: ${count}, not ${given.length}`);
  const wrong = given.findIndex((value) => !Number.isInteger(value) || value < 0 || value > 0xffffffff);
  if (wrong >= 0) throw new Error(`durations returns whole numbers of frames from 0; it gave ${given[wrong]} for symbol ${wrong}`);
  return Uint32Array.from(given);
}

export class Speaker {
  /**
   * `synthesizer` is chibi-tts's Synthesizer. `reader` reads a sentence: chibi-yomi's Reader with its dictionary set,
   * or any object whose read_layer1(sentence) gives layer 1 of layout ja-l1-1, {symbols, pitch}, or its JSON, and
   * too_long: true for a sentence it reads only in shorter pieces. One that takes words given with a text has
   * read_layer1_with_words(sentence, words) too.
   */
  constructor(synthesizer, reader) {
    this.synthesizer = synthesizer;
    this.reader = reader;
    this.voices = synthesizer.voices();
    this.sampleRate = synthesizer.sample_rate();
    this.maxTokens = synthesizer.max_tokens();
    this.pitchValues = synthesizer.pitch_values();
    this.symbols = synthesizer.symbols();
    this.frameMs = 1000 * synthesizer.hop() / this.sampleRate;
    this.frontend = symbolReader(this.symbols);
  }

  /**
   * A sentence's utterances, {sentence, ids, stress, text}: one, or more where it is longer than the reader or the model
   * takes, each with its own piece as `sentence`.
   * `words` are the readings of words for this sentence alone, [[word, reading], ...].
   */
  utterances(sentence, { words = [] } = {}) {
    const read = this.#read(sentence.normalize("NFKC").trim(), words);
    const layer = typeof read === "string" ? JSON.parse(read) : read;
    if (layer.too_long) return this.#pieces(sentence, words);
    // chibi-yomi gives no symbols for a sentence with nothing to read.
    const result = layer.symbols.length ? this.frontend.fromLayer1(checked(layer).symbols, layer.pitch, this.pitchValues) : null;
    if (!result) return [];
    if (result.ids.length <= this.maxTokens - 12) {
      return [{ sentence, ids: result.ids, stress: result.stress, text: result.symbols.map((s, i) => s + PITCH[result.stress[i]]).join(" ") }];
    }
    return this.#pieces(sentence, words);
  }

  #read(sentence, words) {
    if (!words.length) return this.reader.read_layer1(sentence);
    // Without this error the words would be read as if they had not been given.
    if (!this.reader.read_layer1_with_words) throw new Error("this Speaker's reader takes no words: it has no read_layer1_with_words");
    return this.reader.read_layer1_with_words(sentence, words);
  }

  /** The utterances of a sentence that is too long as it is, in smaller pieces. */
  #pieces(sentence, words) {
    const parts = shorter(sentence);
    if (!parts.length) throw new Error(`too long to speak, and too short to split: ${sentence}`);
    return parts.flatMap((part) => this.utterances(part, { words }));
  }

  /**
   * The samples of one utterance. `voice` is a name of `voices` or its index. `durations({sentence, symbols, frames})`
   * is given the frames the model chose for each symbol, at `speed`, and returns those to speak with.
   */
  synthesize(utterance, { voice = 0, speed = 1, durations } = {}) {
    const index = typeof voice === "number" ? voice : this.voices.indexOf(voice);
    if (index < 0 || index >= this.voices.length) throw new Error(`no voice ${voice}; the voices are ${this.voices.join(", ")}`);
    const timing = durations && ((frames) => framesOf(durations({
      sentence: utterance.sentence, symbols: Array.from(utterance.ids, (id) => this.symbols[id]), frames: Array.from(frames),
    }), frames.length));
    return this.synthesizer.synthesize(Uint32Array.from(utterance.ids), Uint32Array.from(utterance.stress), index, speed, 0, 1, 0,
                                       new Float32Array(0), new Float32Array(0), timing);
  }

  /**
   * Text, split into sentences, as {audio (Float32Array), sampleRate, phonemes: [{sentence, text}]}. `options` are those of
   * utterances and of synthesize. A word that cannot be used throws before any audio is made.
   */
  speak(text, options = {}) {
    const chunks = [];
    const phonemes = [];
    for (const sentence of sentences(finished(text))) {
      for (const utterance of this.utterances(sentence, options)) {
        chunks.push(this.synthesize(utterance, options));
        phonemes.push({ sentence, text: utterance.text });
      }
    }
    if (!chunks.length) throw new Error("chibi-tts reads Japanese sentences only.");
    const audio = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
      audio.set(chunk, offset);
      offset += chunk.length;
    }
    limitPeak(audio);
    return { audio, sampleRate: this.sampleRate, phonemes };
  }
}

/** Scales the whole clip down where it peaks above PEAK. */
export function limitPeak(audio) {
  let loudest = 0;
  for (const v of audio) loudest = Math.max(loudest, Math.abs(v));
  if (loudest > PEAK) for (let i = 0; i < audio.length; i++) audio[i] *= PEAK / loudest;
}

/**
 * A Speaker of `model`: "chibi-tts" or "chibi-tts:int8", a repository on the Hub laid out as chibi-tts's, or the file's
 * bytes. `reader` reads the text, as Speaker's does; by default chibi-yomi int4 with its dictionary, from `base` or
 * `hub` as the voice model is, and with a `reader` given chibi-yomi is not fetched. The other options say where the
 * voice model comes from.
 */
export async function load(model = "chibi-tts", { reader, ...options } = {}) {
  const { base, hub, cache } = options;
  const [tts, chosen, bytes] = await Promise.all([runtime(), reader ?? loadReader("chibi-yomi", { base, hub, cache }),
                                                  modelFile("chibi-tts", model, options)]);
  place(tts, bytes);
  return new Speaker(tts.Synthesizer.from_reserved(), chosen);
}
