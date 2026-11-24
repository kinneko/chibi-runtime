"""Runs a pinned chibi-llm checkpoint through the chibi_llm package on the CPU in float32 and saves what
crates/llm/examples/check.rs compares the runtime with.

usage: uv run python dump.py <checkpoint folder> <out dir> [--conversations <rows.jsonl>...]

Everything goes to <out dir>/<checkpoint name>/, in folders whose meta.json names the checkpoint by the sha256 of its
model.safetensors. The tokenizer is the checkpoint's, as infer.load reads it; ids are encoded without bos, as
infer.encode does, and decoded with special tokens skipped, before infer.decode strips the text.

texts/  the tokenizer on many texts: the edge cases below, every piece of the vocabulary as text with its ▁ as spaces,
        without the leading one and with it, the pieces two by two in a shuffled order, the character cards, the
        evaluation's utterances and the chat format's strings, and with --conversations every message of the rows (the
        model repository's train.jsonl or eval.jsonl) and each conversation as training renders it. meta.json gives the
        name, start and end of each group.

  text             the UTF-8 of the texts one after the other, [bytes], and text_offsets where each begins, their end
                   last, [n + 1]
  ids              the ids of each text, one after the other, [m], and id_offsets, [n + 1]
  decoded          the UTF-8 of the decoding of each text's ids, [b], and decoded_offsets, [n + 1]

decode/  the decoding of id sequences that no text encodes to: byte pieces that make no UTF-8 character, alone and
         between other pieces, special tokens and the spaces of ▁; ids, id_offsets, text and text_offsets as in texts/.

prompts/<name>/  a few conversations, prompted as infer.prompt writes them (the last exchanges the chat format keeps,
                 the card in the first user turn), and the greedy reply infer.generate gives without a seed:

  ids              the prompt's tokens and then the reply's, without the end token, [n + m]
  logits           infer.logits of ids, the logits at every position, [n + m, vocab]: row n - 1 + k is what the reply's
                   token k was chosen from, and the last row chooses the end token unless the reply ran to
                   max_new_tokens
  hidden           the hidden states of every position before the first layer and after each layer, before the final
                   norm, [layers + 1, n + m, hidden_size]

meta.json holds n (prompt_tokens), the card, the messages, the prompt, the reply's text from infer.decode and whether
the reply ended with the end token.

replies/  the evaluation's greedy replies: each of evaluate.PROBES to each of evaluate.probe_cards(), the cards in turn.

  ids              the prompt of each, one after the other, [n], and id_offsets, [k + 1]
  logits           the logits at each prompt's last position, [k, vocab]
  greedy           the tokens of each reply, infer.generate without a seed, one after the other, [m], and
                   greedy_offsets, [k + 1]

meta.json holds the cards, utterances, prompts and replies' texts.
"""
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from chibi_llm import evaluate, infer
from chibi_llm.data import read_cards, read_rows
from chibi_reference import checkpoint, dump
from pins import CHECKPOINTS

# Texts a Unigram tokenizer with byte fallback and split-off special tokens gets wrong in its corners.
EDGES = [
    # Whitespace: every text gets a leading ▁ and each space a ▁; newlines and other spaces have no piece of their own.
    "", " ", "  ", "   ", "a b", "a  b", "a   b", " a", "a ", "  a  ", "\t", "a\tb", "\n", "\n\n", "\na", "a\n",
    "a\n b", "\n a", "\r\n", "a\r\nb", "\u3000", "あ\u3000い", "\u00a0", "a\u00a0b", "\u200b", "a\u200bb",
    "\ufeffあ", "\u2028", "\x00", "a\x00b", "\x7f", "\x1b[0m", " " * 40, "\n" * 20,
    # Special tokens, alone, together and inside text, and text that looks like them or like the byte pieces.
    "<s>", "</s>", "<unk>", "<MASK|LLM-jp>", "<PAD|LLM-jp>", "<CLS|LLM-jp>", "<SEP|LLM-jp>", "<EOD|LLM-jp>", "<s></s>",
    "<s><s>", "</s></s>", "a<s>b", " <s> ", "<s> a", "<s>\n", "a </s> b", "</s>\n\n### 指示:\n", "x<unk>y",
    "<EOD|LLM-jp><s>", "<s", "s>", "</", "</s", "< s>", "<S>", "<<s>>", "<s>>", "<</s>", "<MASK|LLM-jp", "<0x41>",
    "<0xE3><0x81><0x82>", "<0x0A>", "<0xZZ>", "<0x41", "▁", "▁▁", "a▁b", "▁あ", "▁ ▁",
    # Japanese: kana, voicing written apart, half-width kana, iteration marks, characters outside the vocabulary.
    "あ", "ん", "ー", "ヴ", "ゔ", "が", "か\u3099", "ﾊﾟﾝ", "ｱｲｳｴｵ", "ｶﾞｷﾞｸﾞ", "々", "〆", "ヶ", "ゝゞヽヾ", "𠮷野家", "𩸽",
    "鬱", "龘", "髙橋", "﨑", "①②③", "㈱", "㌔", "…", "‥", "〜", "～", "・", "「」『』【】〔〕", "（）", "！？", "。、", "，．",
    "今日はいい天気ですね。", "東京特許許可局", "すもももももももものうち", "あ" * 60, "ー" * 30, "ｗｗｗ", "www", "うーん……",
    "えっと…、その〜", "まじで！？", "は？", "「おはよう」と言った。", "（笑）", "ミオ、hello！",
    # Other scripts and English.
    "Hello, world!", "hello world  two  spaces", "The quick brown fox jumps over the lazy dog.", "I'm", "don't",
    "can't won't", "U.S.A.", "e.g.", "ChatGPT", "iPhone", "JavaScript and TypeScript", "camelCaseIdentifier",
    "snake_case_identifier", "SCREAMING_CASE", "https://example.com/path?q=1&r=2#frag", "user@example.com",
    "C++ / C# / F#", 'fn main() { println!("hi"); }', "x = [1, 2, 3]\nprint(x)", "naïve café résumé", "Straße",
    "Ελληνικά", "Русский", "中文简体", "한국어", "العربية", "עברית", "हिन्दी", "ไทย", "a" * 60,
    # Digits.
    "0", "1", "12", "123", "1234567890", "０１２３４５６７８９", "3.14159", "-42", "+81-90-1234-5678", "1,000,000", "1e-5",
    "0x1F", "2026年11月24日", "2026/11/24（火）", "12:34:56", "50%", "￥1,980", "$9.99", "¥", "€", "½", "²³", "Ⅻ",
    "一二三四五六七八九十百千万億", "第3回", "3つ", "100円ショップ",
    # Symbols.
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～", "→←↑↓", "★☆♪♡♥",
    "※", "〒", "©®™", "°C", "±×÷", "∞≠≤≥", "■□●○◆◇", "|||", "---", "...", "!!!", "???",
    # Emoji: skin tones, joined sequences, flags, keycaps and variation selectors.
    "😀", "😀😀😀", "👍🏽", "👨‍👩‍👧‍👦", "🇯🇵", "❤️", "❤", "☺️", "🙇‍♂️", "#️⃣", "🏳️‍🌈", "ありがとう🙏", "🍣と🍺",
    # Mixed.
    "AIとChatGPTの違いは？", "iPhone15を3台買った", "Pythonで書いたコード", "今日は2026/11/24です。",
]

# A few conversations of the package's characters, each list alternating the user and the character and ending with
# the user. The C05 one is longer than the exchanges the chat format keeps.
PROMPTS = {
    "c01-one-turn": ("C01", ["ただいま、今日めっちゃ疲れた。"]),
    "c01-two-turns": ("C01", ["はじめまして、ソウタです。よろしくね。", "よろしくね、ソウタくん。わたしはミオだよ。",
                              "明日は晴れるかな？"]),
    "c02-digits-emoji": ("C02", ["昨日のバスケ、3Pシュート5本中4本入った🏀✨ 80%だぜ！ MVPもらった😎"]),
    "h1-three-turns": ("H1", ["こんばんは。将棋は指されますか？", "こんばんは。はい、休みの日によく指しています。",
                              "どれくらい強いんですか？", "初段くらいでしょうか。まだまだ勉強中です。",
                              "今度、一局お願いできますか？"]),
    "h2-english": ("H2", ["Hey! カラオケ行かない？ 今日は19:30から\nフリータイムで1,500円だって！"]),
    "c05-seven-exchanges": ("C05", [
        "駅前に新しいパン屋ができたんだって。", "ほんと！？行ってみたいな！",
        "メロンパンもあるらしいよ。", "メロンパンあるの！？それは絶対行かなきゃじゃない？",
        "でも開店の日はすごい行列だったって。", "行列かー、あたし長い行列はちょっと苦手なんだよね。",
        "平日の朝なら空いてるかもしれないね。会社に行く前に寄れば、焼きたてが買えるって店の人が言ってたよ。",
        "それいいね！朝ならすぐ買えそうだし、焼きたてのメロンパンって外がさくさくで最高じゃない？",
        "じゃあ一緒に行く？水曜なら朝ゆっくりできるから、八時くらいに駅の改札で待ち合わせしようか。",
        "行く行く！水曜の八時に改札だね！あたし朝はちょっと弱いけど、メロンパンのためなら起きられるよ！",
        "よかった。ついでに隣の雑貨屋も見ていこうよ。花柄の小物がたくさん置いてあるんだって。",
        "花柄！？あたし花柄の靴下集めてるんだよ！見たいものが増えて、もう水曜が待ちきれないよ！",
        "そんなに楽しみにしてくれるなら、誘ってよかった。寝坊しないように、前の日は早く寝てね。",
    ]),
}

# The decoding of id sequences that no text encodes to; "<0xE3>" is a byte piece, other strings are pieces.
DECODE = [
    ["<0xE3>"], ["<0xE3>", "<0x81>"], ["<0xE3>", "<0x81>", "<0x82>"], ["<0x81>", "<0x82>"], ["<0x80>"], ["<0xFF>"],
    ["<0xC0>", "<0xAF>"], ["<0xED>", "<0xA0>", "<0x80>"], ["<0xF4>", "<0x90>", "<0x80>", "<0x80>"],
    ["<0xF0>", "<0x9F>", "<0x98>"], ["<0xF0>", "<0x9F>", "<0x98>", "<0x80>"], ["▁あ", "<0xE3>", "い"],
    ["▁あ", "<0xE3>", "<0x81>", "い", "<0x82>"], ["<0xE3>", "<0x81>", "<s>", "<0x82>"], ["<0xE3>", "</s>"],
    ["<s>", "▁あ", "</s>"], ["<unk>"], ["▁あ", "<unk>", "い"], ["▁"], ["▁▁"], ["▁", "▁"], ["▁", "▁あ"],
    ["<0x0A>", "▁あ"], ["<0x20>", "▁あ"], ["<s>", "▁"], [],
]


def joined(arrays, dtype):
    """The arrays one after the other, and where each begins, their end last."""
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    return np.array([x for a in arrays for x in a], dtype=dtype), offsets.astype(np.int64)


def utf8(texts):
    return joined([t.encode("utf-8") for t in texts], np.uint8)


def vocabulary(chibi):
    """Every piece as text, its ▁ as spaces, without the leading one, which the tokenizer gives every text, and with
    it; then the pieces two by two in a shuffled order."""
    spaced = [chibi.tokenizer.id_to_token(i).replace("▁", " ") for i in range(chibi.tokenizer.get_vocab_size())]
    start = [p[1:] if p.startswith(" ") else p for p in spaced]
    order = list(range(len(spaced)))
    random.Random(0).shuffle(order)
    pairs = [start[a] + spaced[b] for a, b in zip(order[::2], order[1::2])]
    return start + spaced + pairs


def conversations(chibi, paths):
    cards, texts = read_cards(), []
    for path in paths:
        for row in read_rows(path):
            texts += [m["content"] for m in row["messages"]]
            texts.append(infer.render(chibi.config.chat, cards[row["char"]], row["messages"], generation=False)[0])
    return texts


def texts(chibi, paths):
    chat = chibi.config.chat
    groups = {
        "edges": EDGES,
        "vocabulary": vocabulary(chibi),
        "cards": list(read_cards().values()),
        "evaluation": evaluate.PROBES,
        "chat format": [chat[k] for k in ("head", "user", "assistant", "end", "first_user")],
        "conversations": conversations(chibi, paths),
    }
    every, ranges = [], []
    for name, group in groups.items():
        ranges.append([name, len(every), len(every) + len(group)])
        every += group
    ids = [infer.encode(chibi, t) for t in every]
    decoded = [chibi.tokenizer.decode(i, skip_special_tokens=True) for i in ids]
    text, text_offsets = utf8(every)
    ids, id_offsets = joined(ids, np.int64)
    decoded, decoded_offsets = utf8(decoded)
    arrays = {"text": text, "text_offsets": text_offsets, "ids": ids, "id_offsets": id_offsets, "decoded": decoded,
              "decoded_offsets": decoded_offsets}
    return arrays, {"groups": ranges, "conversations": [str(p) for p in paths]}


def decode(chibi):
    tokenizer = chibi.tokenizer
    sequences = [[tokenizer.token_to_id(p) for p in s] for s in DECODE]
    assert all(None not in s for s in sequences)
    ids, id_offsets = joined(sequences, np.int64)
    text, text_offsets = utf8([tokenizer.decode(s, skip_special_tokens=True) for s in sequences])
    return {"ids": ids, "id_offsets": id_offsets, "text": text, "text_offsets": text_offsets}, {}


def messages(lines):
    return [{"role": "user" if k % 2 == 0 else "assistant", "content": t} for k, t in enumerate(lines)]


@torch.no_grad()
def traced(chibi, ids):
    """infer.logits of ids, and the hidden states before the first layer and after each layer."""
    states = []
    record = lambda module, args, out: states.append(out[0].clone())
    net = chibi.model.model
    hooks = [m.register_forward_hook(record) for m in [net.embed_tokens, *net.layers]]
    try:
        logits = infer.logits(chibi, ids)
    finally:
        for h in hooks:
            h.remove()
    return logits.numpy(), torch.stack(states).numpy()


def prompt(chibi, card, lines):
    eos, most = chibi.config.network["eos_token_id"], chibi.config.sampling["max_new_tokens"]
    text = infer.prompt(chibi, read_cards()[card], messages(lines))
    ids = infer.encode(chibi, text)
    reply = infer.generate(chibi, ids)
    logits, hidden = traced(chibi, ids + reply)
    ended = len(reply) < most
    # The reply generate gives with its cache is the argmax of the logits of one forward pass over it.
    chosen = logits[len(ids) - 1:].argmax(-1).tolist()
    assert chosen[:len(reply)] == reply and (chosen[-1] == eos or not ended), (chosen, reply)
    meta = {"prompt_tokens": len(ids), "card": card, "messages": messages(lines), "prompt": text,
            "reply": infer.decode(chibi, reply), "ends_with_eos": ended}
    return {"ids": np.array(ids + reply, np.int64), "logits": logits, "hidden": hidden}, meta


def replies(chibi):
    rows = [(key, card, p) for key, card in evaluate.probe_cards().items() for p in evaluate.PROBES]
    prompts, ids, greedy, last = [], [], [], []
    for _, card, utterance in rows:
        prompts.append(infer.prompt(chibi, card, messages([utterance])))
        ids.append(infer.encode(chibi, prompts[-1]))
        greedy.append(infer.generate(chibi, ids[-1]))
        last.append(infer.logits(chibi, ids[-1])[-1].numpy())
    ids, id_offsets = joined(ids, np.int64)
    meta = {"cards": [k for k, _, _ in rows], "utterances": [u for _, _, u in rows], "prompts": prompts,
            "replies": [infer.decode(chibi, g) for g in greedy]}
    greedy, greedy_offsets = joined(greedy, np.int64)
    arrays = {"ids": ids, "id_offsets": id_offsets, "logits": np.stack(last), "greedy": greedy,
              "greedy_offsets": greedy_offsets}
    return arrays, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--conversations", nargs="*", default=[], type=Path,
                   help="JSONL rows of conversations (the model repository's train.jsonl or eval.jsonl) to tokenize")
    a = p.parse_args()
    name, sha = checkpoint.pinned(a.checkpoint, CHECKPOINTS)
    chibi = infer.load(a.checkpoint)
    out = Path(a.out) / name
    dump.write(out / "texts", sha, *texts(chibi, a.conversations))
    dump.write(out / "decode", sha, *decode(chibi))
    # A prompt folder of an earlier dump that this one does not write would be checked as if it were current.
    for old in (out / "prompts").glob("*/meta.json"):
        if old.parent.name not in PROMPTS:
            shutil.rmtree(old.parent)
    for key, (card, lines) in PROMPTS.items():
        arrays, meta = prompt(chibi, card, lines)
        dump.write(out / "prompts" / key, sha, arrays, meta)
        print(f"{key}: {meta['prompt_tokens']} + {len(arrays['ids']) - meta['prompt_tokens']} tokens, {meta['reply']}")
    dump.write(out / "replies", sha, *replies(chibi))
    print(f"{out}: {name}")
