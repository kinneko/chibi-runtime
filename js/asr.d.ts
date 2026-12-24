import type { FetchOptions, Model } from "./index.js";
import type * as Asr from "../dist/asr/web/simd/chibi_asr.js";

/** chibi-asr's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Asr>;
/** A Recognizer of `model`, "chibi-asr" by default. */
export declare function load(model?: Model, options?: FetchOptions): Promise<Asr.Recognizer>;

/** One utterance of a recording, in what `JSON.parse` gives of a Listener's `push` or `finish`. */
export interface Utterance {
  /** The text: `sel`, or `ctc` where the rescoring chose none. */
  text: string;
  /** The reading in katakana. */
  kana: string;
  /** Where the utterance starts and ends in the recording, in seconds. */
  start: number;
  end: number;
  /** The milliseconds `recognize` took. */
  ms: number;
  /** The rest of what `recognize` gives: sel, ctc, beam, prefix, cands, frames, nodes, time. */
  [key: string]: unknown;
}

/**
 * What `JSON.parse` gives of a Listener's `push` or `finish`. An utterance ends at a pause of the length given to
 * `listen`, 0.6 s by default; past 10 s it ends at a pause of 0.2 s, and at 15 s without one.
 */
export interface Heard {
  /** The utterances that ended in this piece of the recording. */
  utterances: Utterance[];
  /** The text so far of the utterance being spoken; empty between utterances. */
  partial: string;
}
