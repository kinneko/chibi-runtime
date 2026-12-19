import type { FetchOptions, Model } from "./index.js";
import type * as Tts from "../dist/tts/web/simd/chibi_tts.js";
import type { Reader } from "../dist/yomi/web/simd/chibi_yomi.js";

export interface Utterance { ids: number[]; stress: number[]; text: string }
export interface SpeakOptions { voice?: string | number; speed?: number }

/**
 * A sentence as layer 1 of chibi-tts's layout ja-l1-1. `symbols` starts with <bos> and ends with <eos>; between them
 * come the phones (a i u e o, N, cl, and consonants such as k, sh, ky), <sp> between accent phrases, _ at a pause, and
 * _, ? or ! for the sentence's final mark. `pitch` has a value for each symbol: 1 for a low mora's phones, 2 for a high
 * mora's, 3 for a high mora's that the pitch falls after, 0 for what is not a phone. Vowels are not devoiced; the
 * Speaker does that by rule.
 */
export interface Layer1 { symbols: string[]; pitch: number[] }

/**
 * What reads a sentence for a Speaker: chibi-yomi's Reader, or any object that gives a sentence's layer 1 or its JSON.
 * The sentence comes in NFKC (？ as ?), one at a time, and the answer is not a promise.
 */
export interface SentenceReader { read_layer1(sentence: string): Layer1 | string }

export declare class Speaker<R extends SentenceReader = Reader> {
  constructor(synthesizer: Tts.Synthesizer, reader: R);
  readonly synthesizer: Tts.Synthesizer;
  readonly reader: R;
  readonly voices: string[];
  readonly sampleRate: number;
  /** A sentence's utterances: one, or more where it has more phonemes than the model takes. */
  utterances(sentence: string): Utterance[];
  /** The samples of one utterance. */
  synthesize(utterance: Utterance, options?: SpeakOptions): Float32Array;
  /** Text, split into sentences, spoken. */
  speak(text: string, options?: SpeakOptions): { audio: Float32Array; sampleRate: number; phonemes: { sentence: string; text: string }[] };
}

/** chibi-tts's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Tts>;
/**
 * A Speaker of `model`, "chibi-tts" by default, reading with `reader`, or with chibi-yomi int4 from `base` or `hub`
 * where none is given.
 */
export declare function load<R extends SentenceReader = Reader>(model?: Model, options?: FetchOptions & { reader?: R }): Promise<Speaker<R>>;

/**
 * Layer 1 of a sentence's `reading`: kana with ' after the mora where the pitch falls in its accent phrase (none for a
 * flat phrase), / between accent phrases and _ at a pause, such as ハ'シオ/モッテ_ハシ'オ/ワタル. `sentence` is the
 * text, for its final mark; `long` says of each mora whether it is long, as chibi-yomi's read gives it. An Error for a
 * character that is not kana.
 */
export declare function layer1(reading: string, options?: { sentence?: string; long?: boolean[] }): Layer1;

/** Scales the whole clip down where it peaks above 0.99, which would clip in a 16-bit file. */
export declare function limitPeak(audio: Float32Array): void;
