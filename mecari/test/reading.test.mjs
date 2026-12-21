import assert from "node:assert/strict";
import test from "node:test";
import { reading } from "../index.mjs";
import { layer1 } from "chibi-runtime/tts";

// Tokens as loadMecari's analyze gives them, written shortly: "と|ー|きょ|ー 3 S" is a part of four moras whose pitch
// falls after the third and which starts an accent phrase; "P" is a pause and "X" a mark that is not spoken.
function tokens(...words) {
  return words.map((word) => {
    const [moras, falls, flag] = word.split(" ");
    const mark = moras === "P" || moras === "X";
    return { surface: "", parts: [{ moras: mark ? [] : moras.split("|"), falls: Number(falls ?? 0), starts: flag === "S",
                                    pause: moras === "P", silent: moras === "X" }] };
  });
}

// What Mecari gave for each sentence (mecari_prons_pitch of models-20261217).
const tokyo = tokens("と|ー|きょ|ー 3 S", "と", "に", "い|き 0 S", "ま|す 1", "か", "P");
const bridge = tokens("は|し 1 S", "お", "も|っ 1 S", "て", "P", "は|し 0 S", "お", "わ|た|る 0 S", "P");
const quoted = tokens("X", "は|い 1 S", "X", "X", "と", "い|っ 0 S", "た", "P");

test("a fall is written after the mora that Mecari counts within the part", () => {
  assert.equal(reading(tokyo), "とーきょ'ーとに/いきま'すか");
});

test("a pause ends an accent phrase, and the sentence's last one is not written", () => {
  assert.equal(reading(bridge), "は'しお/も'って_はしお/わたる");
});

test("a mark that is not spoken leaves the phrase around it whole", () => {
  assert.equal(reading(quoted), "は'いと/いった");
});

test("a phrase keeps only its first fall", () => {
  assert.equal(reading(tokens("あ|め 1 S", "が", "ふ|る 1")), "あ'めがふる");
});

test("what follows a pause is a new phrase, whether or not Mecari says it starts one", () => {
  assert.equal(reading(tokens("は|い 1 S", "P", "そ|ー 1", "で|す")), "は'い_そ'ーです");
});

test("a ー with no vowel before it in its phrase is left out, and the fall moves with the moras", () => {
  assert.equal(reading(tokens("は|い 1 S", "P", "ー|ー 0 S", "P", "い|ー|え 0 S")), "は'い_いーえ");
  assert.equal(reading(tokens("ー|あ|め 2 S", "ー", "が")), "あ'めーが");
  assert.equal(reading(tokens("ん|ー 0 S")), "んー");
  assert.equal(reading(tokens("ー|ー 0 S")), "");
});

test("a sentence of marks alone has no reading", () => {
  assert.equal(reading(tokens("X", "P")), "");
});

test("layer 1 of a reading has Mecari's phrases, pause and falls", () => {
  const { symbols, pitch } = layer1(reading(bridge), { sentence: "箸を持って、橋を渡る。" });
  assert.equal(symbols.map((symbol, i) => symbol + ["", "L", "H", "F"][pitch[i]]).join(" "),
               "<bos> hF aF shL iL oL <sp> mF oF clL tL eL _ hL aL shH iH oH <sp> wL aL tH aH rH uH _ <eos>");
});
