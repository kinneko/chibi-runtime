// The ASR tab: the microphone or an audio file, written down by chibi-asr. While recording, the streaming CTC shows the
// utterance being spoken, without its reading; where the speaker pauses, recognize gives that utterance's CTC, the
// decoder's best and the rescored text, any of which can be shown afterwards.
import { buildName, chips, details, mb, metrics, models, ms, picker, say, turn, worker } from "./page.mjs";

const RATE = 16000;
const MODES = { sel: (r) => r.sel, beam: (r) => r.beam[0]?.[0] ?? "", ctc: (r) => r.ctc };

/** How many characters at the start of two texts are the same. */
function agreed(a, b) {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) n++;
  return n;
}

/**
 * The text of an utterance while it is spoken. A caption comes with each 0.64 s chunk and ends in 。 only because the
 * audio stops there for now, which goes. What two captions in a row agree on is shown as said; the rest is fainter. New
 * characters come in one at a time, so that the text runs on between captions instead of jumping at each. A caption no
 * longer than the text shown is let be; the final text puts right what it would have.
 */
function liveText(view) {
  const text = view.item.querySelector(".text");
  const said = document.createElement("span");
  const saying = Object.assign(document.createElement("span"), { className: "saying" });
  text.replaceChildren(said, saying);
  let previous = "";
  let target = "";
  let shown = 0;
  let timer = 0;
  const draw = () => {
    const sure = Math.min(shown, agreed(previous, target));
    said.textContent = target.slice(0, sure);
    saying.textContent = target.slice(sure, shown);
  };
  return {
    update(words) {
      const next = words.replace(/[。、．，！？!?]+$/u, "");
      if (next.length <= target.length) return;
      previous = target;
      target = next;
      shown = Math.min(shown, agreed(previous, target));
      clearInterval(timer);
      timer = setInterval(() => {
        if (shown < target.length) shown++;
        else clearInterval(timer);
        draw();
      }, 40);
      draw();
    },
    stop() {
      clearInterval(timer);
    },
  };
}

/** Any audio file as 16 kHz mono 16-bit samples. */
async function decode(bytes) {
  const decoded = await new OfflineAudioContext(1, RATE, RATE).decodeAudioData(bytes);
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * RATE), RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const f = (await offline.startRendering()).getChannelData(0);
  return Int16Array.from(f, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32767))));
}

export function mount(section) {
  const field = (name) => section.querySelector(`[name="${name}"]`);
  let asr = null;
  let model = null;
  let last = null;
  let partial = null;
  let live = null;
  let caption = null;
  let mic = null;
  let mode = "sel";
  const results = [];

  const show = () => {
    metrics(section, [
      { name: "Audio", value: last ? `${last.seconds.toFixed(1)} s` : "–" },
      { name: "Transcribe", value: last ? ms(last.ms) : "–" },
      { name: "Real time", value: last ? `x${(last.seconds * 1000 / last.ms).toFixed(0)}` : "–", key: true },
      { name: "Memory", value: `${(last ?? model).memoryMB.toFixed(1)} MB` },
    ]);
    const rows = [["Model", model.label], ["File", mb(model.bytes)], ["Load", `${ms(model.fetchMs)} fetch · ${ms(model.loadMs)} setup`],
                  ["Weights", Object.entries(model.kinds).map(([k, n]) => `${k} × ${n}`).join(", ")]];
    if (partial) rows.push(["Streaming", `a 0.64 s chunk in ${ms(partial.ms)}`]);
    rows.push(["Build", buildName]);
    details(section, rows);
  };

  const paint = (entry) => {
    const { result, seconds } = entry.data;
    entry.view.set(MODES[mode](result) || "(nothing recognized)", result.kana, `${entry.data.source} · ${seconds.toFixed(1)} s · ${ms(entry.data.ms)}`);
  };

  const answer = (data) => {
    if (data.type === "status") say(section, data.text);
    else if (data.type === "loaded") {
      model = { ...model, ...data };
      say(section, "");
      field("record").disabled = false;
      show();
    } else if (data.type === "partial") {
      if (!live) {
        live = turn(section, "model", true);
        caption = liveText(live);
      }
      caption.update(data.ctc);
      partial = data;
      show();
    } else if (data.type === "final") {
      caption?.stop();
      const entry = { data, view: live ?? turn(section, "model") };
      [live, caption] = [null, null];
      entry.view.settle();
      results.push(entry);
      paint(entry);
      last = data;
      say(section, "");
      show();
    } else if (data.type === "stopped") {
      // A caption whose utterance was too short to read has no final text coming.
      caption?.stop();
      live?.item.remove();
      [live, caption] = [null, null];
    } else if (data.type === "error") say(section, data.message, true);
  };

  const recording = (on) => {
    field("record").textContent = on ? "Stop" : "Record";
    field("record").dataset.state = on ? "stop" : "";
  };

  const stopMic = () => {
    mic.stream.getTracks().forEach((t) => t.stop());
    mic.context.close();
    mic = null;
    asr.postMessage({ type: "stop" });
    recording(false);
  };

  const startMic = async () => {
    const noise = field("noise").getAttribute("aria-pressed") === "true";
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: noise, autoGainControl: true },
    });
    const context = new AudioContext({ sampleRate: RATE });
    await context.audioWorklet.addModule(new URL("./mic.worklet.js", import.meta.url));
    const node = new AudioWorkletNode(context, "mic");
    const pipe = new MessageChannel();
    node.port.postMessage({ port: pipe.port1 }, [pipe.port1]);
    asr.postMessage({ type: "port", port: pipe.port2 }, [pipe.port2]);
    asr.postMessage({ type: "start" });
    // The worklet runs only while connected to the output; a gain of 0 keeps the microphone out of the speakers.
    const silent = context.createGain();
    silent.gain.value = 0;
    context.createMediaStreamSource(stream).connect(node).connect(silent).connect(context.destination);
    mic = { stream, context };
    recording(true);
  };

  const transcribe = async (bytes, name) => {
    if (!model?.kinds) return;
    say(section, `Reading ${name}`);
    const samples = await decode(bytes);
    asr.postMessage({ type: "audio", samples, name }, [samples.buffer]);
  };

  picker(section, "asr", ({ url, label }) => {
    if (mic) stopMic();
    asr?.terminate();
    [model, last, partial, live] = [{ label }, null, null, null];
    field("record").disabled = true;
    say(section, `Loading ${label}`);
    asr = worker(new URL("./asr.worker.mjs", import.meta.url), answer);
    asr.postMessage({ type: "load", url });
  });

  for (const button of section.querySelectorAll(".seg [data-mode]")) {
    button.addEventListener("click", () => {
      mode = button.dataset.mode;
      for (const b of section.querySelectorAll(".seg [data-mode]")) b.classList.toggle("on", b === button);
      results.forEach(paint);
    });
  }
  field("noise").addEventListener("click", () => {
    field("noise").setAttribute("aria-pressed", String(field("noise").getAttribute("aria-pressed") !== "true"));
  });
  field("record").addEventListener("click", () => {
    if (mic) stopMic();
    else startMic().catch((e) => say(section, `Could not open the microphone. Check the browser's permission (${e.message})`, true));
  });
  field("open").addEventListener("click", () => field("file").click());
  field("file").addEventListener("change", async () => {
    const f = field("file").files[0];
    field("file").value = "";
    if (f) await transcribe(await f.arrayBuffer(), f.name);
  });
  models("audio").then((samples) => chips(section, samples.map((s) => ({
    label: s.label,
    choose: async () => transcribe(await (await fetch(s.url)).arrayBuffer(), s.label),
  }))));
}
