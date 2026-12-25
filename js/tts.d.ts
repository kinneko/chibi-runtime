import type { FetchOptions, Model } from "./index.js";
import type * as Tts from "../dist/tts/web/simd/chibi_tts.js";
import type { Reader } from "../dist/yomi/web/simd/chibi_yomi.js";

/** `sentence` is the text it speaks: a sentence, or a piece of one that is too long. */
export interface Utterance { sentence: string; ids: number[]; stress: number[]; text: string }
/** What the model chose for an utterance: `frames` has the length of each of `symbols` in frames of the Speaker's `frameMs`. */
export interface Timing { sentence: string; symbols: string[]; frames: number[] }
export interface SpeakOptions {
  voice?: string | number;
  speed?: number;
  /**
   * Changes how long each symbol is spoken. It is called for every utterance, with the frames at `speed`, and returns as many
   * whole numbers. The symbols are those of `Layer1` with devoiced vowels as A I U E O; <bos> and <eos> are the silence
   * around the utterance. A symbol of 0 frames is not spoken, which is what the model gives <sp> and _ where it makes no
   * pause. An Error for anything else, and what it throws is thrown. It must not call the Speaker.
   */
  durations?: (timing: Timing) => ArrayLike<number>;
}

/**
 * Words with their readings, in katakana with ー for a long vowel. ' comes after the mora the pitch falls after, as in
 * フカ'ツ, or at the start where it does not fall ('サクラ); without ' chibi-yomi decides, unlike in `layer1`, where a phrase
 * without it is flat.
 */
export type Words = readonly (readonly [word: string, reading: string])[];
/**
 * `words` are for this text alone and come before the dictionary's. The text is split into sentences first, so a word with
 * 。 in it is not found. An Error where the reader takes no words or the Reader's word_error gives a reason for one.
 */
export interface WordOptions { words?: Words }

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
 * The sentence comes in NFKC (？ as ?), one at a time, and the answer is not a promise. `too_long: true`, with no symbols,
 * is for a sentence longer than the reader takes: the Speaker asks again with smaller pieces of it. No symbols without it
 * mean that there is nothing to read. A reader that takes the words given with a text has read_layer1_with_words, which is
 * called in place of read_layer1 when there are any, and throws for a word it cannot use whether or not the sentence has it.
 */
export interface SentenceReader {
  read_layer1(sentence: string): Layer1 & { too_long?: boolean } | string;
  read_layer1_with_words?(sentence: string, words: Words): Layer1 & { too_long?: boolean } | string;
}

export declare class Speaker<R extends SentenceReader = Reader> {
  constructor(synthesizer: Tts.Synthesizer, reader: R);
  readonly synthesizer: Tts.Synthesizer;
  readonly reader: R;
  readonly voices: string[];
  readonly sampleRate: number;
  /** The milliseconds of a frame, which `durations` counts in. */
  readonly frameMs: number;
  /** A sentence's utterances: one, or more where it is longer than the reader or the model takes. */
  utterances(sentence: string, options?: WordOptions): Utterance[];
  /** The samples of one utterance. */
  synthesize(utterance: Utterance, options?: SpeakOptions): Float32Array;
  /** Text, split into sentences, spoken. */
  speak(text: string, options?: SpeakOptions & WordOptions): { audio: Float32Array; sampleRate: number; phonemes: { sentence: string; text: string }[] };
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
