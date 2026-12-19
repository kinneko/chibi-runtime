// Compares js/layer1.mjs with the chibi-yomi runtime it is a port of: for each sentence, the layer 1 the port makes of
// the runtime's reading against the layer 1 the runtime gives.
//
//   node tools/check/layer1.mjs <chibi-yomi.gguf> <words.tsv> [sentences.txt] [--write]
//
// The sentences are one a line, or those of test/layer1.json. --write records the runtime's answers there, for
// test/layer1.test.mjs to compare the port with where there is no model file.
import { readFile, writeFile } from "node:fs/promises";
import { layer1 } from "../../js/layer1.mjs";
import { load } from "../../js/yomi.mjs";

const RECORD = new URL("../../test/layer1.json", import.meta.url);
const flags = process.argv.slice(2).filter((a) => a.startsWith("--"));
const [model, words, list] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
if (!model || !words) {
  console.error("usage: node tools/check/layer1.mjs <chibi-yomi.gguf> <words.tsv> [sentences.txt] [--write]");
  process.exit(2);
}

const sentences = list
  ? (await readFile(list, "utf8")).split("\n").map((line) => line.trim()).filter((line) => line)
  : JSON.parse(await readFile(RECORD, "utf8")).map((row) => row.text);
const reader = await load(new Uint8Array(await readFile(model)), { words: await readFile(words, "utf8") });

const rows = [];
let unread = 0, different = 0;
for (const sentence of sentences) {
  const text = sentence.normalize("NFKC").trim();
  const read = JSON.parse(reader.read(text));
  const runtime = JSON.parse(reader.read_layer1(text));
  if (read.error || runtime.error) {
    unread += 1;
    continue;
  }
  const row = { text, tokens: read.tokens, long: read.long, symbols: runtime.symbols, pitch: runtime.pitch };
  rows.push(row);
  const port = layer1(read.tokens, { sentence: text, long: read.long });
  if (JSON.stringify(port) !== JSON.stringify({ symbols: runtime.symbols, pitch: runtime.pitch })) {
    different += 1;
    if (different <= 10) console.log(`${text}\n  reading ${read.tokens}\n  runtime ${runtime.symbols.join(" ")}\n          ${runtime.pitch.join(" ")}\n  port    ${port.symbols.join(" ")}\n          ${port.pitch.join(" ")}`);
  }
}
console.log(`${rows.length} sentences compared, ${different} different; ${unread} the runtime could not read`);
if (flags.includes("--write")) {
  await writeFile(RECORD, "[\n" + rows.map((row) => "  " + JSON.stringify(row)).join(",\n") + "\n]\n");
  console.log(`wrote ${rows.length} sentences to test/layer1.json`);
}
process.exit(different ? 1 : 0);
