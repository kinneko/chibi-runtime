"""The chibi-llm checkpoints this converter reads, by the sha256 of each file."""
CHECKPOINTS = {
    # runs/llmjp150m-n0-v16k of simulacra-inc/chibi-llm: the 16,000-token vocabulary, config.json of format 2.
    "llmjp150m-n0-v16k": {
        "model.safetensors": "4618792a438741dac742430d9ec3639b125b801eb4c4f920ea391401c892afeb",
        "config.json": "99f8f51d5acdb875fc7be31371217a174d311e7d3098300d5f66dfa20fd17c82",
        "tokenizer.json": "8e76c61977aefaac2cfdef2b2c7d813a7d464022c68ca9666523bd87cdc97a15",
    },
}
