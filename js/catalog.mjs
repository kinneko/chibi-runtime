// Written by tools/catalog.mjs: the files each name fetches, at the revision of its Hugging Face repository that this
// release was checked with. A revision of null is a model not uploaded yet, which fetches only from a URL given to it.
export default {
  "models": [
    {
      "name": "chibi-asr",
      "crate": "asr",
      "repository": "simulacra-inc/chibi-asr",
      "type": "int8",
      "revision": null,
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-asr-int8.gguf",
          "size": 30045184,
          "sha256": "bdf20f38572f970f72bda717acc3f0024db5cf0cf1217483dd848fe472cd50f1"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-asr-int4.gguf",
          "size": 17991840,
          "sha256": "1d64ede8a7e205bdfc69b4dc04fdbd890b17923ac7dbd490b4057d20a16abb05"
        }
      ]
    },
    {
      "name": "chibi-tts",
      "crate": "tts",
      "repository": "simulacra-inc/chibi-tts",
      "type": "int4",
      "revision": null,
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-tts-int8.gguf",
          "size": 5050656,
          "sha256": "38b778d93e4defa6567f4ecf976be129b7e39ae456b16996d4a2fe670a248b66"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-tts-int4.gguf",
          "size": 3100096,
          "sha256": "1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2"
        }
      ]
    },
    {
      "name": "chibi-yomi",
      "crate": "yomi",
      "repository": "simulacra-inc/chibi-yomi",
      "type": "int4",
      "revision": null,
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-yomi-int8.gguf",
          "size": 11232544,
          "sha256": "d54a6c87035ec52ba5e4e6bfe91625c4123ceb707bb610172127f29c2c839cb4"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-yomi-int4.gguf",
          "size": 6764960,
          "sha256": "4b11c6b35debc8d53935feb9b7efe1bbc192a630506c0afb458da899683573a9"
        },
        {
          "type": "words",
          "file": "words.tsv",
          "size": 193680,
          "sha256": "b98942365d32aaff213b925ddba20e11996165830a29f87cc7cb5786a646aa2a"
        }
      ]
    },
    {
      "name": "chibi-llm",
      "crate": "llm",
      "repository": "simulacra-inc/chibi-llm",
      "type": "int8",
      "revision": null,
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-llm-int8.gguf",
          "size": 71323680,
          "sha256": "4629f42ca4353183c39101253eaa1a05ef811c18c42999d584748f9438bfba4e"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-llm-int4.gguf",
          "size": 42135584,
          "sha256": "5730963c97b7448e2505051c3c75bed2f5f8b15f4cb02eafaa01571d5c45ac31"
        }
      ]
    }
  ]
};
