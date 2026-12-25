import assert from "node:assert/strict";
import test from "node:test";
import { layer1, Speaker } from "../js/tts.mjs";

const symbols = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!", "a", "i", "u", "e", "o"];
const synthesizer = {
  voices: () => ["one"], sample_rate: () => 24000, hop: () => 240, max_tokens: () => 100, pitch_values: () => 4, symbols: () => symbols,
  // Five frames a symbol, and a sample a frame with the symbol's id.
  synthesize: (ids, stress, voice, speed, shift, range, seed, noise, white, timing) => {
    const frames = new Uint32Array(ids.length).fill(5);
    return Float32Array.from([...(timing ? timing(frames) : frames)].flatMap((count, i) => Array(count).fill(ids[i] / 100)));
  },
};

// A reader of at most `most` characters, which reads every character as ア.
const speaker = (most) => new Speaker(synthesizer, {
  read_layer1: (sentence) => [...sentence].length > most
    ? { symbols: [], pitch: [], error: "too long", too_long: true }
    : layer1("ア".repeat([...sentence].length)),
});
const vowels = (utterances) => utterances.map(({ text }) => text.match(/a[LHF]/g).length);

test("a sentence longer than the reader reads is split, and all of it is spoken", () => {
  assert.deepEqual(vowels(speaker(6).utterances("あああ、あああああ")), [4, 5]);
  assert.deepEqual(vowels(speaker(6).utterances("あ".repeat(20))), [5, 5, 5, 5]);
});

test("a sentence that cannot be split short enough is an error, not silence", () => {
  assert.throws(() => speaker(0).utterances("ああ"));
});

test("words given with a text reach the reader with every piece of it, and are an error for a reader that takes none", () => {
  const words = [["あ", "イ"]];
  const seen = [];
  const { reader } = speaker(6);
  const taking = new Speaker(synthesizer, { ...reader, read_layer1_with_words: (sentence, given) => {
    seen.push(given);
    return reader.read_layer1(sentence);
  } });
  taking.utterances("あああ、あああああ", { words });
  assert.deepEqual(seen, [words, words, words]);
  assert.throws(() => speaker(6).utterances("あ", { words }), /takes no words/);
  assert.deepEqual(vowels(speaker(6).utterances("あ", { words: [] })), [1]);
});

test("durations gets each utterance's symbols with their frames, and its answer is what is spoken", () => {
  const seen = [];
  const { audio } = speaker(6).speak("ああ。あ。", { durations: ({ sentence, symbols, frames }) => {
    seen.push([sentence, symbols.length === frames.length]);
    return frames.map((count, i) => (symbols[i] === "a" ? count - 3 : 0));
  } });
  assert.deepEqual(seen, [["ああ。", true], ["あ。", true]]);
  assert.deepEqual([...audio], Array(10).fill(Math.fround(symbols.indexOf("a") / 100)));
});

test("an answer of durations that is not whole frames for each symbol is an error, not other sounds", () => {
  const wrong = [() => undefined, ({ frames }) => frames.slice(1), ({ frames }) => frames.map((n) => n * 0.5),
                 ({ frames }) => frames.map((n) => -n), ({ frames }) => frames.map(() => NaN)];
  for (const durations of wrong) assert.throws(() => speaker(6).speak("あ。", { durations }), /durations returns/);
});
