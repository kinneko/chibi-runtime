"""Runs the pinned chibi-yomi on the CPU in float32 and saves, for a list of sentences, the stages of its Reader that
the runtime's check compares with.

usage: uv run python dump.py <checkpoint folder> <out dir> [sentences.txt]... [--words words.tsv]

The sentences are EDGES below, those of GIVEN with their words and two cut from PARAGRAPH (max_chars characters and one
more), then those of each file, one a line. With --words, the dictionary's words are read as it gives them, as
Reader.set_dictionary sets them, and the file is copied to <out dir>/words.tsv for the check. Each sentence is read
alone, through Reader's own stages; the stages of all sentences go one after the other into <out dir>:

  char_ids      the character ids of each prepared text (Reader.char_ids), [C], with char_offsets [n + 1] where each
                sentence begins, their end last
  encoded       the character Transformer's output (Reader.encode), [C, d]
  log_probs     the reading head's log-probabilities (Reader.kana_log_probs), k slots for each character, [C * k,
                tokens]; sentence i's rows begin at k * char_offsets[i]
  mora_ids      the ids of the moras of the kana (Reader.mora_ids), [M], with mora_offsets [n + 1]
  fall          the accent head's logits of whether the pitch falls after each mora, [M, 2]
  boundary      the accent head's logits of the boundary after each mora, [M, boundaries]
  long          the accent head's logits of whether each mora is long, [M, 2]

meta.json holds k, the dictionary (null without --words) and, for each sentence, where it comes from (dump.py or the
file's name), the text and the words as given, its NFKC form (text.normalize), the prepared text the model read and the
spans of its words (Reader.prepare), the kana the greedy CTC reads with those of the spans put in, the tokens (the
reading with its marks, Reader.tokens), long, layer 1's symbols and pitch (text.layer1), and the error that stops it, if
any: in "char_ids" for a sentence longer than max_chars, which has no stages, or in "layer1" for
a reading layer 1 refuses, which has no symbols. Each sentence's tokens, kana, long and layer 1 are asserted to be
those of Reader.read, or of Reader.read_tokens where layer 1 refuses.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from chibi_reference import checkpoint, dump
from chibi_yomi import infer, text
from pins import CHECKPOINTS

EDGES = [
    # digits and symbols
    "2024年11月24日の午後3時15分に、1,980円を払いました。",
    "気温は-3.5℃から+12℃まで上がり、湿度は80%でした。",
    "ＡＢＣ１２３とｶﾀｶﾅは、NFKCで半角と全角が揃います。",
    "第3四半期の売上は前年比12.5%増の4億2000万円です。",
    "「本当ですか？」と彼は聞いた。",
    "えっ、本当に!?",
    "すごい！",
    "これは何ですか?",
    "A&Bの#タグと@userへの返信。",
    # English words of the dictionary, in any case, and words it leaves as they are
    "Googleで検索して、YouTubeのmusic videoを見た。",
    "PythonとGitHubで、COMPUTERのdataを管理する。",
    "Windowsのupdateが終わらないので、Wi-Fiを確かめた。",
    "iPhoneとAndroidのsmart phoneを比べる。",
    "Happy Birthday!",
    "Thanks for the update.",
    "ITとAIのkeywordを調べる。",
    "mailを確認してください。",
    "Zürichのrichな銀行で、HergéとJürgenの本を読んだ。",
    # phrases of the dictionary before their words, and units right after a number in their own case
    "Thank youと言われて、THANK  YOU FOR COMINGの札を見た。",
    "Thank, youと区切る。",
    "12kVの電源で30 mph、3minごとに5kV2と12KVを測る。",
    "eight",
    "www",
    "a",
    # characters outside the table, spaces, and sentences that cannot be read
    "𠮷野家で髙橋さんに会った。",
    "3ヶ月ぶりに5ヵ所を回った。",
    "　こんにちは。　",
    "東京特許許可局",
    "😀😀😀",
    "……",
    "ーー",
    "",
]
# Words given with a sentence: accents of every kind, beside pauses, particles and each other; words in longer ones, in
# Latin letters or a symbol; and words that replace the dictionary's.
GIVEN = [
    ("深津さんが東雲駅で待っています。", [("深津", "フカ'ツ"), ("東雲", "シノ'ノメ")]),
    ("昨日、深津は来なかった。", [("深津", "フカ'ツ")]),
    ("桜が咲いて、桜は散った。", [("桜", "'サクラ")]),
    ("桜が咲いて、桜は散った。", [("桜", "サクラ'")]),
    ("今日は市場へ行く。", [("市場", "シジョウ")]),
    ("今日は市場へ行く。", [("市場", "イ'チバ")]),
    ("山田太郎と申します。", [("山田", "'ヤマダ"), ("太郎", "タ'ロー")]),
    ("東京都と京都の間。", [("京都", "ミヤコ'"), ("東京都", "ト'ーキョート")]),
    ("GPTとgpt、GPTsとGPT4、iPhone15の話。", [("GPT", "ジーピーティ'ー"), ("iPhone15", "アイフォンジューゴ")]),
    ("変更をPushして、push通知を見る。", [("push", "プ'ッシュ"), ("push通知", "プッシュツ'ーチ")]),
    ("5kVと6kV、13月と3月。", [("5kV", "ゴキロ"), ("3月", "サンガツ'")]),
    ("★を付ける。", [("★", "ホシ")]),
    ("😀", [("😀", "エガオ")]),
    ("王さんと老王。", [("王", "ワン"), ("王", "オ'ー")]),
    ("𠮷野家で会った。", [("𠮷野家", "ヨシノヤ")]),
]
# Cut at max_chars and one more character, for the longest sentence the model reads and one it refuses.
PARAGRAPH = ("昨日の夕方、駅前の本屋で新しい料理の本を三冊買いました。家に帰ってから、その中の一冊に載っていた野菜のスープを"
             "作ってみたのですが、思っていたよりもずっと簡単で、家族にもとても好評でした。今度の週末には、友人を招いて"
             "二冊目の本からパスタとサラダを作り、デザートには近所の店で買ったケーキを出す予定です。")


def sentences_of(files, max_chars):
    paragraph = PARAGRAPH * (max_chars // len(PARAGRAPH) + 2)
    out = [("dump.py", s, words) for s, words in [(s, []) for s in EDGES] + GIVEN +
           [(paragraph[:max_chars], []), (paragraph[:max_chars + 1], [])]]
    for file in files:
        out += [(Path(file).name, line, []) for line in Path(file).read_text(encoding="utf-8").splitlines()]
    return out


def stages(reader, prepared, spans, ids, mask):
    """-> (arrays of one sentence, kana, tokens, long), as Reader._read computes them."""
    memory = reader.encode(ids, mask)
    log_probs, slots = reader.kana_log_probs(memory, mask)
    kana, places = reader.decode_kana(log_probs, slots, [spans])[0]
    mora_ids, mora_mask, moras = reader.mora_ids([kana])
    fall, boundary, long = reader.accent(mora_ids, mora_mask, memory, mask)
    t, u = len(prepared), len(moras[0])
    tokens, longs = reader.tokens(moras[0], spans, places, fall[0], boundary[0], long[0])
    arrays = {"char_ids": ids[0, :t], "encoded": memory[0, :t], "log_probs": log_probs[0, :t * reader.model.k],
              "mora_ids": mora_ids[0, :u], "fall": fall[0, :u], "boundary": boundary[0, :u], "long": long[0, :u]}
    return {k: v.numpy() for k, v in arrays.items()}, kana, tokens, longs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("sentences", nargs="*", help="files of sentences, one a line")
    p.add_argument("--words", help="a dictionary file")
    a = p.parse_args(argv)
    name, sha = checkpoint.pinned(a.checkpoint, CHECKPOINTS)
    reader = infer.load(a.checkpoint)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "words.tsv").unlink(missing_ok=True)
    words = None
    if a.words:
        words = {"file": "words.tsv", "count": reader.set_dictionary(a.words)}
        shutil.copyfile(a.words, out / "words.tsv")
    config = reader.config
    inputs = sentences_of(a.sentences, config["max_chars"])
    parts = {k: [] for k in ("char_ids", "encoded", "log_probs", "mora_ids", "fall", "boundary", "long")}
    char_offsets, mora_offsets, rows = [0], [0], []
    with torch.no_grad():
        for source, sentence, given in inputs:
            prepared, spans = reader.prepare(sentence, given)
            row = {"source": source, "text": sentence, "words": given, "normalized": text.normalize(sentence),
                   "prepared": prepared, "spans": spans, "kana": "", "tokens": "", "long": [], "symbols": [],
                   "pitch": [], "error": None}
            try:
                ids, mask = reader.char_ids([prepared])
            except ValueError as e:
                row["error"] = {"in": "char_ids", "message": str(e)}
                arrays = None
            else:
                arrays, row["kana"], row["tokens"], row["long"] = stages(reader, prepared, spans, ids, mask)
                for k, v in arrays.items():
                    parts[k].append(v)
                try:
                    row["symbols"], row["pitch"] = text.layer1(prepared, row["tokens"], row["long"])
                except ValueError as e:
                    row["error"] = {"in": "layer1", "message": str(e)}
                if row["error"] is None:
                    r = reader.read(sentence, given)
                    official = (r.text, r.tokens, r.kana, r.long, r.symbols, r.pitch)
                    assert official == (prepared, row["tokens"], row["kana"], row["long"], row["symbols"], row["pitch"])
                else:
                    official = reader.read_tokens([sentence], words=given)[0]
                    assert official == (prepared, row["tokens"], row["kana"], row["long"]), sentence
            char_offsets.append(char_offsets[-1] + (len(arrays["char_ids"]) if arrays else 0))
            mora_offsets.append(mora_offsets[-1] + (len(arrays["mora_ids"]) if arrays else 0))
            rows.append(row)
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    arrays["char_offsets"] = np.array(char_offsets, dtype=np.int64)
    arrays["mora_offsets"] = np.array(mora_offsets, dtype=np.int64)
    dump.write(out, sha, arrays, {"name": name, "k": config["k"], "words": words, "sentences": rows})
    errors = sum(r["error"] is not None for r in rows)
    print(f"{out}: {name}, {len(rows)} sentences ({errors} with an error), {char_offsets[-1]} characters, "
          f"{mora_offsets[-1]} moras")


if __name__ == "__main__":
    main()
