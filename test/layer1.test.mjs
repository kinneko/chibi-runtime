import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Speaker, layer1 } from "../js/tts.mjs";

// What the chibi-yomi runtime read and gave as layer 1, recorded by tools/check/layer1.mjs --write.
const recorded = JSON.parse(await readFile(new URL("layer1.json", import.meta.url), "utf8"));

test("the port gives the layer 1 that the chibi-yomi runtime gives of the same reading", () => {
  for (const { text, tokens, long, symbols, pitch } of recorded) {
    assert.deepEqual(layer1(tokens, { sentence: text, long }), { symbols, pitch }, text);
  }
});

test("a reading in hiragana is the one in katakana", () => {
  assert.deepEqual(layer1("はし'を/わたる", { sentence: "橋を渡る。" }), layer1("ハシ'ヲ/ワタル", { sentence: "橋を渡る。" }));
});

// chibi-tts's symbols in id order, as its model file gives them.
const SYMBOLS = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!", "a", "i", "u", "e", "o", "A", "I", "U", "E", "O",
                 "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v", "N", "cl", "sh", "ch", "ts",
                 "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy", "kw", "gw"];
const synthesizer = { voices: () => ["a"], sample_rate: () => 24000, hop: () => 240, max_tokens: () => 256, pitch_values: () => 4, symbols: () => SYMBOLS };
const speaker = (read) => new Speaker(synthesizer, { read_layer1: read });

test("a Speaker speaks the reading of a reader that is not chibi-yomi", () => {
  const read = (sentence) => layer1("ハシ'ヲ/ワタル", { sentence });
  const [utterance] = speaker(read).utterances("橋を渡る。");
  assert.equal(utterance.text, "<bos> hL aL shF iF oL <sp> wL aL tH aH rH uH _ <eos>");
  assert.deepEqual(utterance.ids, utterance.text.split(" ").map((s) => SYMBOLS.indexOf(s.replace(/[LHF]$/, ""))));
  assert.deepEqual(speaker((sentence) => JSON.stringify(read(sentence))).utterances("橋を渡る。"), [utterance]);
});

test("a Speaker refuses a reader's layer 1 that is not of the layout", () => {
  const good = layer1("ハシ'ヲ/ワタル");
  assert.throws(() => speaker(() => ({ symbols: good.symbols, pitch: good.pitch.slice(1) })).utterances("橋"), /pitch values/);
  assert.throws(() => speaker(() => ({ symbols: good.symbols.slice(1), pitch: good.pitch.slice(1) })).utterances("橋"), /<bos>/);
  assert.throws(() => speaker(() => ({ symbols: good.symbols, pitch: good.pitch.map((p) => p * 2) })).utterances("橋"), /pitch value/);
});
