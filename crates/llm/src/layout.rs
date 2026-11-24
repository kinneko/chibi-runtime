//! Layout 2 of chibi-llm's file, as reference/llm/convert.py writes it: every constant of the checkpoint's config.json
//! (network, chat, sampling) as a typed key under `chibi-llm.`, the tokenizer's pieces, scores, unknown and special ids
//! under `chibi-llm.tokenizer.`, and every tensor under its checkpoint name. The seven matrices of a layer, the
//! embeddings and lm_head are [outputs, inputs]; the RMSNorm weights are float32.
use chibi_core::gguf::Gguf;

pub const ARCH: &str = "chibi-llm";
pub const LAYOUT: u32 = 2;

pub fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

/// Every tensor of a model with this many layers.
pub fn tensors(layers: usize) -> Vec<String> {
    let mut names: Vec<String> =
        ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"].iter().map(|n| n.to_string()).collect();
    for k in 0..layers {
        for part in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                     "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm"] {
            names.push(format!("model.layers.{k}.{part}.weight"));
        }
    }
    names
}

/// Constants this runtime computes with fixed values: the file must give the same.
pub fn require_fixed(g: &Gguf) -> Result<(), String> {
    let act = g.str(&key("network.hidden_act"))?;
    if act != "silu" {
        return Err(format!("{} is {act}; this runtime computes with silu", key("network.hidden_act")));
    }
    for name in ["network.attention_bias", "network.mlp_bias", "network.tie_word_embeddings"] {
        if g.bool(&key(name))? {
            return Err(format!("{} is true; this runtime computes without it", key(name)));
        }
    }
    Ok(())
}

/// The chat format and the sampling settings the model was trained and evaluated with, as JSON for a page.
pub fn defaults(g: &Gguf) -> Result<String, String> {
    let s = |name: &str| g.str(&key(name)).map(str::to_owned);
    let chat = serde_json::json!({
        "head": s("chat.head")?, "user": s("chat.user")?, "assistant": s("chat.assistant")?, "end": s("chat.end")?,
        "first_user": s("chat.first_user")?, "turns": g.u32(&key("chat.turns"))?,
    });
    // serde_json writes an f32 in its shortest form, 0.7; a json! value widens it to f64 and writes 0.699999988079071.
    let float = |name: &str| g.f32(&key(name)).map(|v| serde_json::to_string(&v).unwrap());
    let sampling = format!(r#"{{"temperature":{},"top_k":{},"top_p":{},"repetition_penalty":{},"max_new_tokens":{}}}"#,
                           float("sampling.temperature")?, g.u32(&key("sampling.top_k"))?, float("sampling.top_p")?,
                           float("sampling.repetition_penalty")?, g.u32(&key("sampling.max_new_tokens"))?);
    Ok(format!(r#"{{"chat":{chat},"sampling":{sampling}}}"#))
}
