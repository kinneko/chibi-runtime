//! Layout 2 of chibi-asr's file, as reference/asr/convert.py writes it: every constant of the checkpoint's config.json as a
//! typed key under `chibi-asr.`, and every tensor under its checkpoint name. Matrices are [outputs, inputs]; the inputs of
//! subsample.conv2 are ordered (row, column, channel) and those of subsample.out (frequency, channel), as `subsample` builds
//! its patches. subsample.conv1 is [channels, 9] and each depthwise kernel [channels, taps], both float32.
use chibi_core::gguf::Gguf;

pub const ARCH: &str = "chibi-asr";
pub const LAYOUT: u32 = 2;

pub fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

/// Every tensor of a model with these layer counts.
pub fn tensors(encoder_layers: usize, decoder_layers: usize) -> Vec<String> {
    let pair = |name: &str| [format!("{name}.weight"), format!("{name}.bias")];
    let mut names: Vec<String> = vec!["fbank.mean".into(), "fbank.std".into()];
    for part in ["subsample.conv1", "subsample.conv2", "subsample.out", "norm", "head", "text_head", "decoder.norm"] {
        names.extend(pair(part));
    }
    names.push("decoder.embed.weight".into());
    for k in 0..encoder_layers {
        for part in ["ff1.norm", "ff1.up", "ff1.down", "attn.norm", "attn.qkv", "attn.out", "conv.norm", "conv.up",
                     "conv.depthwise", "conv.norm2", "conv.down", "ff2.norm", "ff2.up", "ff2.down"] {
            names.extend(pair(&format!("blocks.{k}.{part}")));
        }
    }
    for k in 0..decoder_layers {
        for part in ["norm1", "qkv", "self_q_norm", "self_k_norm", "self_out", "norm2", "q", "kv", "cross_q_norm",
                     "cross_k_norm", "cross_out", "ff.norm", "ff.up", "ff.down"] {
            names.extend(pair(&format!("decoder.layers.{k}.{part}")));
        }
    }
    names
}

/// Constants this runtime computes with fixed values: the file must give the same.
pub fn require_fixed(g: &Gguf) -> Result<(), String> {
    let fixed_u32 = [("audio.sample_rate", 16000), ("audio.n_fft", 512), ("audio.hop", 160), ("audio.window", 400),
                     ("audio.n_mels", crate::fbank::N_MELS as u32)];
    for (name, want) in fixed_u32 {
        let got = g.u32(&key(name))?;
        if got != want {
            return Err(format!("{} is {got}; this runtime computes with {want}", key(name)));
        }
    }
    let fixed_f32 = [("audio.f_min", 20.0), ("audio.f_max", 8000.0), ("audio.log_floor", 1e-6),
                     ("network.rope_base", 10000.0), ("network.norm_eps", 1e-5)];
    for (name, want) in fixed_f32 {
        let got = g.f32(&key(name))?;
        if got != want {
            return Err(format!("{} is {got}; this runtime computes with {want}", key(name)));
        }
    }
    Ok(())
}
