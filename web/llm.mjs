// The LLM tab: a conversation in the chat format the model file gives, with the character described before the first
// utterance, as chibi-llm was trained.
import { prompt as render } from "../js/llm.mjs";
import { buildName, chips, clearTurns, details, mb, metrics, ms, picker, say, turn, worker } from "./page.mjs";

const CARD = "名前はミオ、年齢は十九歳、一人称はわたし、口調はやわらかいくだけた口調（〜だね、〜かな、〜よ）、性格は明るく落ち着いていて、やさしい、好きなものは温かいお茶、部屋で育てている小さな観葉植物、苦手なものは朝早く起きること。";
const EXAMPLES = ["ただいま、今日めっちゃ疲れた。", "明日の天気わかる？", "最近ハマってるものある？", "ちょっと聞いてほしいことがあるんだけど。", "おやすみ。"];

export function mount(section) {
  const field = (name) => section.querySelector(`[name="${name}"]`);
  field("card").value = CARD;
  let llm = null;
  let model = null;
  let last = null;
  let turns = [];
  let pending = null;

  // The package's prompt, as chibi_llm.infer.prompt writes it, with the turns kept that the settings give.
  const prompt = () => render({ ...model.defaults.chat, turns: Number(field("keep").value) }, field("card").value,
                              turns.filter((t, i) => i === turns.length - 1 || t.reply !== undefined)
                                .flatMap((t) => [{ role: "user", content: t.user }, ...(t.reply === undefined ? [] : [{ role: "assistant", content: t.reply }])]));

  const show = () => {
    metrics(section, [
      { name: "Prompt", value: last ? `${last.fed}` : "–" },
      { name: "Prefill", value: last ? ms(last.prefillMs) : "–" },
      { name: "Per token", value: last ? ms(last.msPerToken) : "–", key: true },
      { name: "Memory", value: `${(last ?? model).memoryMB.toFixed(1)} MB` },
    ]);
    details(section, [["Model", model.label], ["File", mb(model.bytes)], ["Load", `${ms(model.fetchMs)} fetch · ${ms(model.loadMs)} setup`],
                      ["Last reply", last ? `${last.fed} prompt tokens fed · ${last.tokens} tokens made` : "–"],
                      ["Weights", Object.entries(model.kinds).map(([k, n]) => `${k} × ${n}`).join(", ")], ["Build", buildName]]);
  };

  const sending = (on) => {
    field("send").textContent = on ? "Stop" : "Send";
    field("send").dataset.state = on ? "stop" : "";
    field("send").type = on ? "button" : "submit";
  };

  const answer = (data) => {
    if (data.type === "status") say(section, data.text);
    else if (data.type === "loaded") {
      model = { ...model, ...data };
      const s = data.defaults.sampling;
      Object.entries({ temperature: s.temperature, topK: s.top_k, topP: s.top_p, penalty: s.repetition_penalty,
                       max: s.max_new_tokens, keep: data.defaults.chat.turns }).forEach(([name, value]) => { field(name).value = value; });
      say(section, "");
      field("send").disabled = false;
      show();
    } else if (data.type === "token" && pending) {
      pending.reply.set(data.text);
    } else if (data.type === "done" && pending) {
      pending.turn.reply = data.text;
      pending.reply.set(data.text, "", `${data.tokens} tokens · ${ms(data.msPerToken)}/token`);
      pending.reply.settle();
      pending = null;
      last = data;
      sending(false);
      show();
    } else if (data.type === "error") {
      pending = null;
      sending(false);
      say(section, data.message, true);
    }
  };

  const send = (text) => {
    if (!text || !model?.kinds || pending) return;
    const t = { user: text };
    turns.push(t);
    turn(section, "user").set(text);
    pending = { turn: t, reply: turn(section, "model", true) };
    sending(true);
    llm.postMessage({ type: "reply", prompt: prompt(), temperature: Number(field("temperature").value),
                      topK: Number(field("topK").value), topP: Number(field("topP").value),
                      penalty: Number(field("penalty").value), max: Number(field("max").value) });
  };

  picker(section, "llm", ({ url, label }) => {
    llm?.terminate();
    [model, last, pending] = [{ label }, null, null];
    sending(false);
    field("send").disabled = true;
    say(section, `Loading ${label}`);
    llm = worker(new URL("./llm.worker.mjs", import.meta.url), answer);
    llm.postMessage({ type: "load", url });
  });

  section.querySelector("form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = field("text").value.trim();
    field("text").value = "";
    send(text);
  });
  field("send").addEventListener("click", () => {
    if (pending) llm.postMessage({ type: "stop" });
  });
  field("reset").addEventListener("click", () => {
    if (pending) return;
    turns = [];
    clearTurns(section);
    llm?.postMessage({ type: "reset" });
  });
  chips(section, EXAMPLES.map((text) => ({ label: text, choose: () => send(text) })));
}
