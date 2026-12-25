// The page: each sentence of a text, read by chibi-yomi, Mecari and LexiBit-Yomi, and spoken by chibi-tts with each
// reading. ?models=<url> fetches every file from a folder laid out as the Hugging Face repositories are (chibi-tts/,
// chibi-yomi/, mecari-web/ and lexibit-yomi/), not from the Hub.
import { loadLexiBit } from "chibi-runtime-lexibit";
import { loadMecari } from "../../mecari/index.mjs";
import { load, Speaker } from "chibi-runtime/tts";

const EXAMPLES = [
  "箸を持って、橋を渡る。今日はいい天気ですね！",
  "2026年12月20日、東京都に行きますか？",
  "chibi-ttsはWebアプリにすぐ組み込める、小さな音声合成モデルです。",
  "雨が降ってきたので、飴を買いに行った。",
  "まもなく、二番線に電車がまいります。黄色い線の内側まで、お下がりください。",
];
// chibi-yomi is first: the others' phrases are compared with its.
const READERS = [["yomi", "chibi-yomi"], ["mecari", "Mecari"], ["lexibit", "LexiBit-Yomi"]];
const OTHERS = { mecari: loadMecari, lexibit: loadLexiBit };

const $ = (selector) => document.querySelector(selector);
const text = $('[name="text"]');
const go = $('[name="go"]');
const results = $(".results");
const status = $(".status");
const audio = $("audio");
const base = new URLSearchParams(location.search).get("models") ?? undefined;

let speakers = null;
let voice = 0;
let playing = null;

const say = (message, error = false) => {
  status.textContent = message;
  status.classList.toggle("error", error);
};
const katakana = (kana) => kana.replace(/[\u3041-\u3096]/g, (c) => String.fromCharCode(c.charCodeAt(0) + 0x60));
const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve)));

/** 16-bit PCM WAVE. */
function wave(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + 2 * samples.length));
  const ascii = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, 36 + 2 * samples.length, true); ascii(8, "WAVE"); ascii(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, rate, true);
  view.setUint32(28, 2 * rate, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); ascii(36, "data");
  view.setUint32(40, 2 * samples.length, true);
  samples.forEach((v, i) => view.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(v * 32767))), true));
  return new Blob([view], { type: "audio/wav" });
}

// What a reader reads a sentence as: layer 1, which is what chibi-tts speaks, the time that took, and the reading in kana.
function timed(reader, sentence) {
  const started = performance.now();
  const layer = reader.read_layer1(sentence);
  return { layer: typeof layer === "string" ? JSON.parse(layer) : layer, ms: performance.now() - started };
}
function read(id, sentence) {
  const { reader } = speakers[id];
  const reading = id === "yomi" ? JSON.parse(reader.read(sentence)).tokens.replaceAll("？", "") : katakana(reader.reading(sentence));
  return { ...timed(reader, sentence), reading };
}

/** Each accent phrase of layer 1 as its phones with their pitch, which is the same for two readings spoken alike. */
function phrases({ symbols, pitch }) {
  const out = [[]];
  symbols.forEach((symbol, i) => {
    if (symbol === "<bos>" || symbol === "<eos>") return;
    if (pitch[i] === 0) out.push([]);
    else out[out.length - 1].push(symbol + pitch[i]);
  });
  return out.filter((phrase) => phrase.length).map((phrase) => phrase.join(" "));
}

/** Of two lists, which items are not in their longest common subsequence. */
function differing(a, b) {
  const longest = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      longest[i][j] = a[i] === b[j] ? longest[i + 1][j + 1] + 1 : Math.max(longest[i + 1][j], longest[i][j + 1]);
    }
  }
  const inA = a.map(() => true), inB = b.map(() => true);
  for (let i = 0, j = 0; i < a.length && j < b.length;) {
    if (a[i] === b[j]) inA[i++] = inB[j++] = false;
    else if (longest[i + 1][j] >= longest[i][j + 1]) i += 1;
    else j += 1;
  }
  return [inA, inB];
}

function kana(reading, differs) {
  const box = Object.assign(document.createElement("div"), { className: "kana" });
  const parts = reading.split(/([/_])/).filter(Boolean);
  let index = 0;
  for (const part of parts) {
    if (part === "/") continue;
    if (part === "_") {
      box.append(Object.assign(document.createElement("span"), { className: "pause", textContent: "_" }));
      continue;
    }
    const span = document.createElement("span");
    if (differs?.[index]) span.className = "differs";
    part.split("'").forEach((piece, i) => {
      if (i) span.append(Object.assign(document.createElement("i"), { textContent: "'" }));
      span.append(piece);
    });
    box.append(span);
    index += 1;
  }
  return box;
}

const ICONS = `<svg class="when-paused" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5Z"/></svg>
<svg class="when-playing" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4.5" width="4" height="15" rx="1.2"/><rect x="14" y="4.5" width="4" height="15" rx="1.2"/></svg>`;

function playButton(name, clip) {
  const button = Object.assign(document.createElement("button"), { type: "button", className: "icon play", innerHTML: ICONS });
  button.setAttribute("aria-label", `Play as ${name} reads it`);
  button.addEventListener("click", () => {
    if (playing === button) {
      audio.pause();
      return;
    }
    playing?.classList.remove("playing");
    playing = button;
    button.classList.add("playing");
    audio.src = clip;
    audio.play();
  });
  return button;
}
const stopped = () => {
  playing?.classList.remove("playing");
  playing = null;
};
audio.addEventListener("ended", stopped);
audio.addEventListener("pause", stopped);

function metrics(values) {
  $(".metrics").replaceChildren(...values.map(([name, value, key]) => {
    const div = document.createElement("div");
    div.append(Object.assign(document.createElement("dt"), { textContent: name }),
               Object.assign(document.createElement("dd"), { textContent: value, className: key ? "key" : "" }));
    return div;
  }));
}

const failed = (error) => {
  say(error.message, true);
  go.disabled = false;
};

async function speak() {
  const sentences = text.value.match(/[^。！？!?\n]+[。！？!?」』）)]*/g)?.map((s) => s.trim()).filter(Boolean) ?? [];
  if (!sentences.length) return;
  go.disabled = true;
  audio.pause();
  for (const old of results.querySelectorAll("button")) URL.revokeObjectURL(old.dataset.clip);
  results.replaceChildren();
  const readMs = Object.fromEntries(READERS.map(([id]) => [id, 0]));
  let phrasesRead = 0, phrasesAlike = 0;
  for (const shown of sentences) {
    say(`Reading ${shown}`);
    await nextFrame();
    const sentence = shown.normalize("NFKC");
    const box = Object.assign(document.createElement("div"), { className: "sentence" });
    box.append(Object.assign(document.createElement("p"), { textContent: shown }));
    const readings = {};
    for (const [id] of READERS) {
      try {
        readings[id] = read(id, sentence);
        readMs[id] += readings[id].ms;
      } catch (error) {
        readings[id] = { error };
      }
    }
    const keys = READERS.map(([id]) => (readings[id].layer?.symbols.length ? phrases(readings[id].layer) : null));
    // Each other reader's phrases are marked where they differ from chibi-yomi's, and chibi-yomi's where any other differs.
    const marks = READERS.map(() => null);
    if (keys.every(Boolean)) {
      marks[0] = keys[0].map(() => false);
      for (let i = 1; i < keys.length; i++) {
        const [inFirst, inOther] = differing(keys[0], keys[i]);
        marks[i] = inOther;
        inFirst.forEach((differs, j) => { marks[0][j] ||= differs; });
      }
      phrasesRead += keys[0].length;
      phrasesAlike += marks[0].filter((differs) => !differs).length;
      if (!marks.flat().includes(true)) box.classList.add("same");
    }
    READERS.forEach(([id, name], i) => {
      const row = Object.assign(document.createElement("div"), { className: "row" });
      row.append(Object.assign(document.createElement("span"), { className: "who", textContent: name }));
      const { reading, layer, error } = readings[id];
      if (error || !layer.symbols.length) {
        row.append(Object.assign(document.createElement("div"), { className: "kana", textContent: error ? `${error.message}` : "not read" }));
      } else {
        // A phrase is marked only where the reading has as many phrases as layer 1.
        const count = reading.split(/[/_]/).filter(Boolean).length;
        row.append(kana(reading, count === keys[i].length ? marks[i] : null));
        try {
          const spoken = speakers[id].speak(sentence, { voice });
          const clip = URL.createObjectURL(wave(spoken.audio, spoken.sampleRate));
          const button = playButton(name, clip);
          button.dataset.clip = clip;
          row.append(button);
        } catch (failure) {
          row.append(Object.assign(document.createElement("span"), { className: "who", textContent: "–", title: failure.message }));
        }
      }
      box.append(row);
    });
    results.append(box);
    box.scrollIntoView({ block: "nearest" });
  }
  metrics([
    ...READERS.map(([id, name]) => [name, `${readMs[id].toFixed(0)} ms`]),
    ["Phrases alike", phrasesRead ? `${phrasesAlike} / ${phrasesRead}` : "–", true],
  ]);
  say("");
  go.disabled = false;
}

function voices(names) {
  const seg = $(".voices");
  seg.replaceChildren(...names.map((name, i) => {
    const button = Object.assign(document.createElement("button"), { type: "button", textContent: name, className: i === voice ? "on" : "" });
    button.addEventListener("click", () => {
      voice = i;
      for (const other of seg.children) other.classList.toggle("on", other === button);
      if (speakers && !go.disabled) speak().catch(failed);
    });
    return button;
  }));
}

function bar(name) {
  const element = $(`[data-bar="${name}"]`);
  return {
    at(fraction) {
      element.classList.remove("waiting");
      element.querySelector(".fill").style.width = `${Math.round(fraction * 100)}%`;
      element.querySelector("output").textContent = `${Math.round(fraction * 100)}%`;
    },
    done(ms) {
      element.classList.remove("waiting");
      element.classList.add("done");
      element.querySelector(".fill").style.width = "";
      element.querySelector("output").textContent = `${(ms / 1000).toFixed(1)} s`;
    },
  };
}

async function loadAll() {
  go.disabled = true;
  $(".loading").hidden = false;
  results.dataset.empty = "";
  say("Loading");
  const started = performance.now();
  const where = base ? { base } : {};
  const withBar = async (name, start) => {
    const shown = bar(name);
    const loaded = await start({ ...where, progress: (f) => shown.at(f) });
    shown.done(performance.now() - started);
    return loaded;
  };
  const [withYomi, ...readers] = await Promise.all([
    // chibi-yomi is the reader where none is given.
    withBar("chibi", (options) => load("chibi-tts", options)),
    ...Object.entries(OTHERS).map(([id, start]) => withBar(id, start)),
  ]);
  // The voice model is loaded once; a Speaker of it for each other reader.
  const others = Object.keys(OTHERS).map((id, i) => [id, new Speaker(withYomi.synthesizer, readers[i])]);
  speakers = { yomi: withYomi, ...Object.fromEntries(others) };
  voices(withYomi.voices);
  // The first text is slower: the browser compiles the busy code fully only once it has run.
  for (const speaker of Object.values(speakers)) speaker.speak("こんにちは。");
  $(".loading").hidden = true;
  go.textContent = "Read";
  go.disabled = false;
  say("");
  await speak();
}

text.value = EXAMPLES[0];
$(".chip-row").replaceChildren(...EXAMPLES.map((example) => {
  const chip = Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: example });
  chip.addEventListener("click", () => {
    text.value = example;
    if (speakers && !go.disabled) speak().catch(failed);
  });
  return chip;
}));
go.addEventListener("click", () => (speakers ? speak() : loadAll()).catch(failed));
