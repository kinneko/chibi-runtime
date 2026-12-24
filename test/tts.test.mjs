import assert from "node:assert/strict";
import test from "node:test";
import { layer1, Speaker } from "../js/tts.mjs";

const symbols = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!", "a", "i", "u", "e", "o"];
const synthesizer = { voices: () => ["one"], sample_rate: () => 24000, max_tokens: () => 100, pitch_values: () => 4, symbols: () => symbols };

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
