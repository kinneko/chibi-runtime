"""The chibi-asr checkpoints this converter reads, by the sha256 of each file."""
CHECKPOINTS = {
    # runs/base of simulacra-inc/chibi-asr (qk-wcer15), config.json of format 2 with decoding.pad.
    "chibi-asr-base": {
        "model.safetensors": "6378aa24c831f9c434f64a1d6a0872f0bc737d952b0146788dac3ce676b6557e",
        "config.json": "59089c8bd5f4572d4d19e072e0b3024e8c32baa2e1a1b0fd35dac9c79ee4faff",
    },
}
