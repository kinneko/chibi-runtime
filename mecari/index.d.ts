import type { FetchOptions } from "chibi-runtime";
import type { Layer1 } from "chibi-runtime/tts";

/**
 * A part of a word as Mecari reads it. `moras` is its pronunciation in hiragana, mora by mora; `falls` is the mora the
 * pitch falls after, counted from 1, or 0 for none; `starts` says it begins an accent phrase. A mark has no moras: it is
 * a `pause` (、 。 ？) or `silent` (「 」 ！, or what Mecari has no reading for).
 */
export interface MecariPart { pronunciation: string; moras: string[]; falls: number; starts: boolean; pause: boolean; silent: boolean }
export interface MecariToken { surface: string; parts: MecariPart[] }

export interface MecariReader {
  /** Mecari's tokens for a sentence. */
  analyze(sentence: string): MecariToken[];
  /** A sentence's reading as `layer1` of chibi-runtime/tts takes it, such as きょ'ーわ/い'ー/て'んきですね. */
  reading(sentence: string): string;
  /** What a Speaker asks of its reader; no symbols for a sentence with nothing to read. */
  read_layer1(sentence: string): Layer1;
}

/** The reading of Mecari's tokens, as `layer1` of chibi-runtime/tts takes it. */
export declare function reading(tokens: MecariToken[]): string;

/**
 * Mecari, Google's Japanese pronunciation and pitch-accent predictor, as a reader for chibi-runtime/tts's `load`. The
 * build of Mecari's demo page is in this package; its model (25 MB) comes from simulacra-inc/mecari-web on Hugging
 * Face at the revision files.mjs names, or from <base>/mecari-web/, and is checked against files.mjs.
 */
export declare function loadMecari(options?: Pick<FetchOptions, "base" | "hub" | "cache" | "progress">): Promise<MecariReader>;
