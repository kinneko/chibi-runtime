// The Yomi tab: chibi-yomi's reading of each sentence, and its layer 1 with the pitch of each phoneme raised or lowered.
import { buildName, chips, details, mb, metrics, ms, picker, say, turn, worker } from "./page.mjs";

const EXAMPLES = [
  "雨が降ってきたので、飴を買いに行った。",
  "橋の端を、箸を持って歩く。",
  "2、3日で1500円の本が届きます。",
  "明日の東京は晴れのち曇り。",
  "Chromeでブラウザのタブを開く。",
];
// Layer 1's pitch: none, low, high, high with a fall after it.
const PITCH = ["", "low", "high", "fall"];

export function mount(section) {
  const field = (name) => section.querySelector(`[name="${name}"]`);
  let yomi = null;
  let model = null;
  let last = null;

  const show = () => {
    const per = last && last.results.length ? last.totalMs / last.results.length : 0;
    metrics(section, [
      { name: "Sentences", value: last ? `${last.results.length}` : "–" },
      { name: "Characters", value: last ? `${last.characters}` : "–" },
      { name: "Per sentence", value: last ? ms(per) : "–", key: true },
      { name: "Memory", value: `${(last ?? model).memoryMB.toFixed(1)} MB` },
    ]);
    details(section, [["Model", model.label], ["File", mb(model.bytes)], ["Load", `${ms(model.fetchMs)} fetch · ${ms(model.loadMs)} setup`],
                      ["English words", `${model.words}`], ["Build", buildName]]);
  };

  const render = (result) => {
    const view = turn(section, "model");
    view.set(result.reading || result.sentence, result.sentence, `${ms(result.ms)}${result.error ? ` · ${result.error}` : ""}`);
    const marks = document.createElement("div");
    marks.className = "marks";
    result.symbols.forEach((symbol, i) => {
      const s = Object.assign(document.createElement("span"), { textContent: symbol, className: PITCH[result.pitch[i]] });
      marks.append(s);
    });
    view.item.querySelector(".text").after(marks);
  };

  const answer = (data) => {
    if (data.type === "status") say(section, data.text);
    else if (data.type === "loaded") {
      model = { ...model, ...data };
      say(section, "");
      field("read").disabled = false;
      show();
    } else if (data.type === "read") {
      last = data;
      data.results.forEach(render);
      say(section, "");
      show();
    } else if (data.type === "error") say(section, data.message, true);
  };

  const read = (text) => {
    if (!text || !model?.words) return;
    yomi.postMessage({ type: "read", text });
  };

  picker(section, "yomi", ({ url, label, extra }) => {
    if (!extra?.words) {
      say(section, `${label} has no English word list listed with it`, true);
      return;
    }
    yomi?.terminate();
    [model, last] = [{ label }, null];
    field("read").disabled = true;
    say(section, `Loading ${label}`);
    yomi = worker(new URL("./yomi.worker.mjs", import.meta.url), answer);
    yomi.postMessage({ type: "load", url, words: extra.words });
  });

  section.querySelector("form").addEventListener("submit", (e) => {
    e.preventDefault();
    read(field("text").value.trim());
    field("text").value = "";
  });
  chips(section, EXAMPLES.map((text) => ({ label: text, choose: () => read(text) })));
}
