// The tabs, each at its own #fragment, and what they share: the status line, the metrics, the panels, the model picker, the
// output's turns and the chips under the card.
import { build } from "../js/load.mjs";

const NAMES = ["llm", "asr", "tts", "yomi"];
const TABS = {
  llm: () => import("./llm.mjs"),
  asr: () => import("./asr.mjs"),
  tts: () => import("./tts.mjs"),
  yomi: () => import("./yomi.mjs"),
};

const remember = (key, value) => {
  try {
    if (value === undefined) return localStorage.getItem(`chibi-runtime:${key}`);
    localStorage.setItem(`chibi-runtime:${key}`, value);
  } catch {
    return null;
  }
  return value;
};

export const buildName = build === "relaxed" ? "relaxed SIMD" : "SIMD";
export const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;
export const ms = (value) => `${value.toFixed(value < 10 ? 1 : 0)} ms`;

// The list beside web/, as tools/serve.mjs serves it or a copy of the page has it. Its addresses are taken from where it
// lies, since a worker would take an address relative to its own script.
const LIST = new URL("../models.json", import.meta.url);
const whole = (url) => new URL(url, LIST).href;
let catalog = null;
/** The files the list names for `family`; none where the page is served without that list. */
export async function models(family) {
  catalog ??= fetch(LIST).then((r) => (r.ok ? r.json() : []), () => [])
    .then((list) => list.map((m) => ({ ...m, url: whole(m.url), with: Object.fromEntries(Object.entries(m.with ?? {}).map(([name, url]) => [name, whole(url)])) })));
  return (await catalog).filter((m) => m.family === family);
}

export function say(section, text, error = false) {
  const status = section.querySelector(".status");
  status.textContent = text;
  status.classList.toggle("error", error);
}

/** The four numbers under the output: [{name, value, key}], where `key` marks the one to colour. */
export function metrics(section, items) {
  section.querySelector("dl.metrics").replaceChildren(...items.map(({ name, value, key }) => {
    const cell = document.createElement("div");
    cell.innerHTML = "<dt></dt><dd></dd>";
    cell.firstChild.textContent = name;
    cell.lastChild.textContent = value;
    cell.lastChild.classList.toggle("key", Boolean(key));
    return cell;
  }));
}

export function details(section, pairs) {
  section.querySelector("dl.details").replaceChildren(...pairs.flatMap(([name, value]) => {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    return [dt, dd];
  }));
}

/** A turn in the output, `kind` "user" or "model": its element, and setters for its text, the line under it and its meta. */
export function turn(section, kind, pending = false) {
  const output = section.querySelector(".output");
  const item = document.createElement("div");
  item.className = `turn ${kind}${pending ? " pending" : ""}`;
  item.innerHTML = `<div class="text"></div><div class="sub" hidden></div><div class="meta" hidden></div>`;
  const [text, sub, meta] = item.children;
  output.append(item);
  output.scrollTop = output.scrollHeight;
  return {
    item,
    set(words, below = "", info = "") {
      text.textContent = words;
      sub.textContent = below;
      sub.hidden = !below;
      meta.textContent = info;
      meta.hidden = !info;
      output.scrollTop = output.scrollHeight;
    },
    settle() { item.classList.remove("pending"); },
  };
}

export function clearTurns(section) {
  for (const t of section.querySelectorAll(".output .turn")) t.remove();
}

export function chips(section, items) {
  section.querySelector(".chip-row").replaceChildren(...items.map(({ label, choose }) => {
    const chip = Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: label });
    chip.addEventListener("click", choose);
    return chip;
  }));
}

/**
 * A pill select of the listed models, with a last choice that opens a GGUF file. `choose` gets {url, label, size, extra},
 * `extra` being the files listed with the model; it is called
 * for the remembered or first listed model as the picker is made.
 */
export async function picker(section, family, choose) {
  const box = section.querySelector(".picker");
  const select = Object.assign(document.createElement("select"), { className: "pill" });
  select.setAttribute("aria-label", "Model");
  const file = Object.assign(document.createElement("input"), { type: "file", accept: ".gguf", hidden: true });
  const listed = await models(family);
  for (const m of listed) select.append(new Option(m.label, m.id));
  select.append(new Option("Open GGUF…", ""));
  box.append(select, file);
  let current = "";
  select.addEventListener("change", () => {
    if (select.value === "") {
      select.value = current;
      file.click();
      return;
    }
    current = select.value;
    remember(`${family}-model`, current);
    const m = listed.find((x) => x.id === current);
    choose({ url: m.url, label: m.label, size: m.size, extra: m.with });
  });
  file.addEventListener("change", () => {
    const f = file.files[0];
    if (!f) return;
    const option = new Option(f.name, `file:${f.name}`);
    select.insertBefore(option, select.lastElementChild);
    select.value = current = option.value;
    choose({ url: URL.createObjectURL(f), label: f.name, size: f.size });
  });
  const kept = listed.find((m) => m.id === remember(`${family}-model`)) ?? listed[0];
  if (kept) {
    select.value = current = kept.id;
    choose({ url: kept.url, label: kept.label, size: kept.size, extra: kept.with });
  } else {
    say(section, "Open a GGUF file to start");
  }
}

/** A worker for one model. A new model gets a new worker, so the old model's memory goes with the old worker. */
export function worker(url, onMessage) {
  const w = new Worker(url, { type: "module" });
  w.addEventListener("message", ({ data }) => onMessage(data));
  w.addEventListener("error", (e) => onMessage({ type: "error", message: e.message || "The worker did not start" }));
  return w;
}

/** The toggles that open a panel over the output; one panel is open at a time. */
function panels(section) {
  const toggles = [...section.querySelectorAll(".toggle[data-opens]")];
  for (const toggle of toggles) {
    toggle.addEventListener("click", () => {
      const open = toggle.getAttribute("aria-expanded") !== "true";
      for (const t of toggles) {
        const on = open && t === toggle;
        t.setAttribute("aria-expanded", String(on));
        section.querySelector(`.panel[data-panel="${t.dataset.opens}"]`).hidden = !on;
      }
    });
  }
}

const mounted = new Set();
/** Shows the tab at #<name>; a fragment that names no tab shows the last one used, or the first. */
async function show(name, mode = "push") {
  if (!NAMES.includes(name)) [name, mode] = [NAMES.includes(remember("tab")) ? remember("tab") : NAMES[0], "replace"];
  for (const b of document.querySelectorAll(".tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const s of document.querySelectorAll("section.tab")) s.hidden = s.id !== name;
  remember("tab", name);
  if (location.hash !== `#${name}`) history[mode === "push" ? "pushState" : "replaceState"](null, "", `#${name}`);
  if (mounted.has(name) || !TABS[name]) return;
  mounted.add(name);
  const section = document.getElementById(name);
  panels(section);
  (await TABS[name]()).mount(section);
}

addEventListener("popstate", () => show(location.hash.slice(1), "replace"));
document.querySelector(".tabs").addEventListener("click", (e) => {
  const tab = e.target.closest("button")?.dataset.tab;
  if (tab) show(tab);
});
show(location.hash.slice(1), "replace");
