// The TTS tab: a text read by chibi-tts, with chibi-yomi deciding the readings and the accent. The clip plays only when
// its play button is pressed.
import { buildName, chips, details, mb, metrics, models, ms, picker, say, worker } from "./page.mjs";

const EXAMPLES = [
  "はじめまして、これはブラウザの中で動く、小さな音声合成のモデルです。",
  "今日は何をしますか？ 一緒に散歩に行きませんか？",
  "雨が降ってきたので、飴を買いに行った。橋の端を、箸を持って歩く。",
  "2、3日で1500円の本が届きます。電話番号は03-1234-5678です。",
  "まもなく、二番線に電車がまいります。黄色い線の内側まで、お下がりください。",
];

/** 16-bit PCM WAVE. */
function wave(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + 2 * samples.length));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + 2 * samples.length, true); text(8, "WAVE"); text(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, rate, true);
  view.setUint32(28, 2 * rate, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, "data");
  view.setUint32(40, 2 * samples.length, true);
  samples.forEach((v, i) => view.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(v * 32767))), true));
  return new Blob([view], { type: "audio/wav" });
}

function drawWave(canvas, samples) {
  const ratio = devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const g = canvas.getContext("2d");
  g.scale(ratio, ratio);
  g.fillStyle = getComputedStyle(canvas).color;
  const bars = Math.floor(width / 3);
  const step = samples.length / bars;
  for (let b = 0; b < bars; b++) {
    let peak = 0;
    for (let i = Math.floor(b * step); i < (b + 1) * step; i++) peak = Math.max(peak, Math.abs(samples[i]));
    const h = Math.max(1.5, peak * height);
    g.fillRect(b * 3, (height - h) / 2, 2, h);
  }
}

export function mount(section) {
  const field = (name) => section.querySelector(`[name="${name}"]`);
  const audio = section.querySelector("audio");
  let tts = null;
  let model = null;
  let last = null;
  let voice = 0;
  let busy = false;
  field("text").value = EXAMPLES[0];

  const show = () => {
    metrics(section, [
      { name: "First audio", value: last ? ms(last.firstMs) : "–" },
      { name: "Synthesis", value: last ? ms(last.totalMs) : "–" },
      { name: "Real time", value: last ? `x${(last.seconds * 1000 / last.totalMs).toFixed(0)}` : "–", key: true },
      { name: "Audio", value: last ? `${last.seconds.toFixed(1)} s` : "–" },
    ]);
    const memory = (last ?? model).memoryMB;
    details(section, [["Model", model.label], ["Reader", model.yomiLabel], ["Files", mb(model.bytes)],
                      ["Load", `${ms(model.fetchMs)} fetch · ${ms(model.loadMs)} setup`], ["English words", `${model.words}`],
                      ["Memory", `${memory.tts.toFixed(1)} MB voice · ${memory.yomi.toFixed(1)} MB reader`], ["Build", buildName]]);
  };

  const voices = (names) => {
    const seg = section.querySelector(".voices");
    voice = Math.min(voice, names.length - 1);
    seg.replaceChildren(...names.map((name, i) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: name, className: i === voice ? "on" : "" });
      b.addEventListener("click", () => {
        voice = i;
        for (const other of seg.children) other.classList.toggle("on", other === b);
      });
      return b;
    }));
  };

  const answer = (data) => {
    if (data.type === "status") say(section, data.text);
    else if (data.type === "loaded") {
      model = { ...model, ...data };
      voices(data.voices);
      say(section, "");
      field("speak").disabled = false;
      show();
    } else if (data.type === "done") {
      busy = false;
      field("speak").disabled = false;
      last = { ...data, seconds: data.audio.length / data.sampleRate };
      URL.revokeObjectURL(audio.src);
      audio.src = URL.createObjectURL(wave(data.audio, data.sampleRate));
      field("download").href = audio.src;
      section.querySelector(".clip").hidden = false;
      drawWave(section.querySelector("canvas"), data.audio);
      const list = section.querySelector(".phonemes");
      list.replaceChildren(...data.phonemes.map(({ sentence, text }) => {
        const item = document.createElement("div");
        item.innerHTML = `<div class="sentence"></div><div class="phones"></div>`;
        item.firstChild.textContent = sentence;
        item.lastChild.textContent = text;
        return item;
      }));
      say(section, "");
      show();
    } else if (data.type === "error") {
      busy = false;
      field("speak").disabled = !model?.voices;
      say(section, data.message, true);
    }
  };

  const speak = () => {
    const text = field("text").value.trim();
    if (!text || !model?.voices || busy) return;
    busy = true;
    field("speak").disabled = true;
    say(section, "Synthesizing");
    tts.postMessage({ type: "speak", text, voice, speed: Number(field("speed").value) });
  };

  models("yomi").then((readers) => {
    if (readers.length === 0) {
      say(section, "List a chibi-yomi model in models.local.json to read text", true);
      return;
    }
    picker(section, "tts", ({ url, label }) => {
      tts?.terminate();
      [model, last] = [{ label, yomiLabel: readers[0].label }, null];
      field("speak").disabled = true;
      say(section, `Loading ${label}`);
      tts = worker(new URL("./tts.worker.mjs", import.meta.url), answer);
      tts.postMessage({ type: "load", url, yomi: { url: readers[0].url, words: readers[0].with.words } });
    });
  });

  field("speak").addEventListener("click", speak);
  field("text").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) speak();
  });
  field("speed").addEventListener("input", () => { field("speed-value").textContent = `x${Number(field("speed").value).toFixed(2)}`; });
  field("play").addEventListener("click", () => (audio.paused ? audio.play() : audio.pause()));
  audio.addEventListener("play", () => field("play").classList.add("playing"));
  audio.addEventListener("pause", () => field("play").classList.remove("playing"));
  chips(section, EXAMPLES.map((text) => ({ label: text.slice(0, 14) + (text.length > 14 ? "…" : ""), choose: () => { field("text").value = text; speak(); } })));
}
