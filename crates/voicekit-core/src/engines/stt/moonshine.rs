use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::{Value, ValueType};
use tracing::info;

use crate::engines::SttEngine;

const DECODER_START_TOKEN: i64 = 1;
const EOS_TOKEN: i64 = 2;
const MAX_STEPS_PER_SEC: usize = 6;
/// Floor for the decode budget. Without it a 0.3 s clip is allowed a single
/// token, which cuts off short commands.
pub const MIN_DECODE_STEPS: usize = 8;
pub const MAX_POSITION_EMBED: usize = 448;

/// One named decoder input: its name, shape and data.
type KvTensor = (String, (Vec<usize>, Vec<f32>));

// Model variant, detected from the loaded ONNX graphs (not from the path).
//
// Tiny  : STFT frame=64;  hidden=288;  6 decoder layers; dim_kv=36
//         encoder has no attention_mask input
//         full-sequence decoding (growing input_ids, no-cache branch)
//
// Small : STFT frame=80;  hidden=620; 10 decoder layers; dim_kv=64
//         encoder takes an attention_mask input
//         cached decoding (1 token per step, KV state threaded through)
//
// Any other combination (for example Moonshine base: 8 layers) is rejected at
// startup instead of being run with the wrong dimensions.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Tiny,
    Small,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::Tiny => "tiny",
            Variant::Small => "small",
        }
    }

    pub fn needs_attention_mask(self) -> bool {
        matches!(self, Variant::Small)
    }
    pub fn stft_frame(self) -> usize {
        match self {
            Variant::Tiny => 64,
            Variant::Small => 80,
        }
    }
    pub fn num_decoder_layers(self) -> usize {
        match self {
            Variant::Tiny => 6,
            Variant::Small => 10,
        }
    }
    pub fn num_kv_heads(self) -> usize {
        8
    }
    pub fn dim_kv(self) -> usize {
        match self {
            Variant::Tiny => 36,
            Variant::Small => 64,
        }
    }
}

/// What the two ONNX graphs say about themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub encoder_has_attention_mask: bool,
    pub decoder_layers: usize,
    /// (kv heads, head dim) when the graph declares them as fixed numbers.
    pub kv_geometry: Option<(usize, usize)>,
}

fn signature(encoder: &Session, decoder: &Session) -> Signature {
    let encoder_has_attention_mask = encoder
        .inputs()
        .iter()
        .any(|i| i.name() == "attention_mask");

    let names: Vec<&str> = decoder.inputs().iter().map(|i| i.name()).collect();
    let decoder_layers = count_layers(&names);

    let kv_geometry = decoder
        .inputs()
        .iter()
        .find(|i| i.name() == "past_key_values.0.decoder.key")
        .and_then(|i| match i.dtype() {
            // Layout is [batch, heads, past_sequence, head_dim]; dynamic
            // dimensions are reported as -1.
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[1] > 0 && shape[3] > 0 => {
                Some((shape[1] as usize, shape[3] as usize))
            }
            _ => None,
        });

    Signature {
        encoder_has_attention_mask,
        decoder_layers,
        kv_geometry,
    }
}

/// Number of distinct layers named `past_key_values.{N}.…` among `names`.
pub fn count_layers(names: &[&str]) -> usize {
    names
        .iter()
        .filter_map(|n| n.strip_prefix("past_key_values."))
        .filter_map(|rest| rest.split('.').next())
        .filter_map(|n| n.parse::<usize>().ok())
        .collect::<BTreeSet<_>>()
        .len()
}

pub fn classify(sig: &Signature) -> Result<Variant> {
    let variant = match (sig.decoder_layers, sig.encoder_has_attention_mask) {
        (6, false) => Variant::Tiny,
        (10, true) => Variant::Small,
        (layers, mask) => anyhow::bail!(
            "unsupported Moonshine model: the decoder has {layers} layers and the encoder {} \
             attention_mask input. Supported: tiny (6 layers, no attention_mask) and small \
             (10 layers, attention_mask). Other sizes, such as base, are not supported.",
            if mask { "has an" } else { "has no" }
        ),
    };

    if let Some((heads, dim)) = sig.kv_geometry
        && (heads != variant.num_kv_heads() || dim != variant.dim_kv())
    {
        anyhow::bail!(
            "Moonshine {} model declares {heads} KV heads of size {dim}, expected {} of size {}",
            variant.name(),
            variant.num_kv_heads(),
            variant.dim_kv()
        );
    }

    Ok(variant)
}

/// Lock a session mutex, recovering from poisoning. A panic in one request
/// must not make every later request panic as well; the sessions hold no
/// state between calls, so the data behind a poisoned lock is still usable.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// Engine
pub struct MoonshineEngine {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    tokenizer: Tokenizer,
    variant: Variant,
}

unsafe impl Send for MoonshineEngine {}
unsafe impl Sync for MoonshineEngine {}

impl MoonshineEngine {
    pub fn new(model_path: &Path) -> Result<Self> {
        let enc_path = model_path.join("onnx/encoder_model_quantized.onnx");
        let dec_path = model_path.join("onnx/decoder_model_merged_quantized.onnx");
        let tok_path = model_path.join("tokenizer.json");

        let env = crate::engines::ort_env().context("ort init")?;

        let encoder = Session::builder(env)
            .context("encoder builder")?
            .commit_from_file(&enc_path)
            .with_context(|| format!("loading {}", enc_path.display()))?;

        let decoder = Session::builder(env)
            .context("decoder builder")?
            .commit_from_file(&dec_path)
            .with_context(|| format!("loading {}", dec_path.display()))?;

        let tokenizer = Tokenizer::from_file(&tok_path)
            .with_context(|| format!("loading {}", tok_path.display()))?;

        let sig = signature(&encoder, &decoder);
        let variant =
            classify(&sig).with_context(|| format!("model directory {}", model_path.display()))?;
        info!(
            variant = variant.name(),
            decoder_layers = sig.decoder_layers,
            attention_mask = sig.encoder_has_attention_mask,
            "moonshine model detected"
        );

        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            tokenizer,
            variant,
        })
    }
}

impl SttEngine for MoonshineEngine {
    fn transcribe(&self, audio: &[f32]) -> Result<String> {
        let (enc_seq, enc_hidden, enc_data) = {
            let mut enc = lock(&self.encoder);
            run_encoder(&mut enc, audio, self.variant)?
        };

        let tokens = {
            let mut dec = lock(&self.decoder);
            match self.variant {
                Variant::Tiny => decode_tiny(
                    &mut dec,
                    enc_seq,
                    enc_hidden,
                    enc_data,
                    audio.len(),
                    self.variant,
                ),
                Variant::Small => decode_small(
                    &mut dec,
                    enc_seq,
                    enc_hidden,
                    enc_data,
                    audio.len(),
                    self.variant,
                ),
            }?
        };

        Ok(self.tokenizer.decode(&tokens[1..])) // skip start token
    }
}

// ---------------------------------------------------------------------------
// Encoder (shared; pads to STFT frame boundary)
// ---------------------------------------------------------------------------

fn run_encoder(
    session: &mut Session,
    audio: &[f32],
    variant: Variant,
) -> Result<(usize, usize, Vec<f32>)> {
    let frame = variant.stft_frame();
    let padded_len = audio.len().div_ceil(frame) * frame;

    let audio_buf = if padded_len == audio.len() {
        audio.to_vec()
    } else {
        let mut v = audio.to_vec();
        v.resize(padded_len, 0.0f32);
        v
    };

    let audio_val =
        Value::from_array(([1_usize, padded_len], audio_buf.clone())).context("encoder input")?;

    let mut enc_inputs: Vec<(String, Value)> = vec![("input_values".into(), audio_val.into())];

    if variant.needs_attention_mask() {
        // Real signal = 1, zero-padded region = 0.
        let mut mask: Vec<i64> = vec![1i64; audio.len()];
        mask.resize(padded_len, 0i64);
        let mask_val =
            Value::from_array(([1_usize, padded_len], mask)).context("attention_mask input")?;
        enc_inputs.push(("attention_mask".into(), mask_val.into()));
    }

    let out = session.run(enc_inputs).context("encoder run")?;

    // Index 0: last_hidden_state (tiny) or encoder_hidden_states (small).
    let (shape, data) = out[0]
        .try_extract_tensor::<f32>()
        .context("encoder output")?;
    Ok((shape[1] as usize, shape[2] as usize, data.to_vec()))
}

// ---------------------------------------------------------------------------
// Tiny decoder — full-sequence (no-cache) mode, growing input_ids each step.
// The tiny merged decoder's cache branch zeros cross-attention K/V on step 1+,
// so we always use the full-sequence branch and pass empty KV every time.
// ---------------------------------------------------------------------------

fn decode_tiny(
    session: &mut Session,
    enc_seq: usize,
    enc_hidden: usize,
    enc_data: Vec<f32>,
    audio_len: usize,
    variant: Variant,
) -> Result<Vec<i64>> {
    let n_layers = variant.num_decoder_layers();
    let n_heads = variant.num_kv_heads();
    let d_kv = variant.dim_kv();

    // Empty KV — not used in full-sequence branch but must be provided.
    let empty_kv: Vec<KvTensor> = past_kv_names(n_layers)
        .into_iter()
        .map(|name| (name, (vec![1, n_heads, 0, d_kv], vec![])))
        .collect();

    let max_steps = max_decode_steps(audio_len);
    let mut tokens: Vec<i64> = vec![DECODER_START_TOKEN];

    for _step in 0..max_steps {
        let mut inputs: Vec<(String, Value)> = Vec::new();

        inputs.push((
            "input_ids".into(),
            Value::from_array(([1_usize, tokens.len()], tokens.clone()))
                .context("input_ids")?
                .into(),
        ));
        inputs.push((
            "encoder_hidden_states".into(),
            Value::from_array(([1_usize, enc_seq, enc_hidden], enc_data.clone()))
                .context("encoder_hidden_states")?
                .into(),
        ));
        for (name, (shape, data)) in &empty_kv {
            inputs.push((
                name.clone(),
                Value::from_array((shape.clone(), data.clone()))
                    .with_context(|| format!("kv {name}"))?
                    .into(),
            ));
        }
        inputs.push((
            "use_cache_branch".into(),
            Value::from_array(([1_usize], vec![false]))
                .context("use_cache_branch")?
                .into(),
        ));

        let outputs = session.run(inputs).context("decoder run")?;
        let (shape, logits) = outputs[0].try_extract_tensor::<f32>().context("logits")?;
        let vocab_size = shape[2] as usize;
        let seq_len = shape[1] as usize;
        let last_pos = &logits[(seq_len - 1) * vocab_size..seq_len * vocab_size];
        let next = argmax(last_pos)?;

        if next == EOS_TOKEN {
            break;
        }
        tokens.push(next);
    }

    Ok(tokens)
}

// ---------------------------------------------------------------------------
// Small decoder — cached, single-token-per-step mode.
//
// Step 0 (use_cache=false): pass START_TOKEN, empty KV.
//   Outputs populate decoder KV (1 token) + encoder KV (enc_seq tokens).
//
// Step N (use_cache=true): pass one new token, previous KV.
//   Decoder KV grows by 1; encoder KV is constant (reused from step 0).
//
// Output layout (40 KV tensors after logits at index 0):
//   [1 + layer*2]        present.{layer}.decoder.key
//   [2 + layer*2]        present.{layer}.decoder.value
//   [1 + L*2 + layer*2]  present.{layer}.encoder.key   (L = num_decoder_layers)
//   [2 + L*2 + layer*2]  present.{layer}.encoder.value
// ---------------------------------------------------------------------------

fn decode_small(
    session: &mut Session,
    enc_seq: usize,
    enc_hidden: usize,
    enc_data: Vec<f32>,
    audio_len: usize,
    variant: Variant,
) -> Result<Vec<i64>> {
    let n_layers = variant.num_decoder_layers();
    let n_heads = variant.num_kv_heads();
    let d_kv = variant.dim_kv();

    // KV state: starts empty, updated from outputs after every step.
    // Keys match decoder input names: past_key_values.{layer}.{decoder|encoder}.{key|value}
    let mut kv: HashMap<String, (Vec<usize>, Vec<f32>)> = past_kv_names(n_layers)
        .into_iter()
        .map(|name| (name, (vec![1, n_heads, 0, d_kv], vec![])))
        .collect();

    let max_steps = max_decode_steps(audio_len);
    let mut tokens: Vec<i64> = vec![DECODER_START_TOKEN];
    let mut use_cache = false; // false on step 0 so encoder KV is computed from enc_hidden
    let mut dec_seq: usize = 0;

    for _step in 0..max_steps {
        let token = *tokens.last().unwrap();

        let mut inputs: Vec<(String, Value)> = Vec::new();
        inputs.push((
            "input_ids".into(),
            Value::from_array(([1_usize, 1_usize], vec![token]))
                .context("input_ids")?
                .into(),
        ));
        inputs.push((
            "encoder_hidden_states".into(),
            Value::from_array(([1_usize, enc_seq, enc_hidden], enc_data.clone()))
                .context("encoder_hidden_states")?
                .into(),
        ));
        for name in past_kv_names(n_layers) {
            let (shape, data) = kv.get(&name).unwrap();
            inputs.push((
                name.clone(),
                Value::from_array((shape.clone(), data.clone()))
                    .with_context(|| format!("kv {name}"))?
                    .into(),
            ));
        }
        inputs.push((
            "use_cache_branch".into(),
            Value::from_array(([1_usize], vec![use_cache]))
                .context("use_cache_branch")?
                .into(),
        ));

        let outputs = session.run(inputs).context("decoder run")?;

        // Logits: [1, 1, vocab_size] — only one position.
        let (shape, logits) = outputs[0].try_extract_tensor::<f32>().context("logits")?;
        let vocab_size = shape[2] as usize;
        let next = argmax(&logits[..vocab_size])?;

        // Update KV from outputs.
        dec_seq += 1;
        for layer in 0..n_layers {
            let dk_idx = 1 + layer * 2;
            let dv_idx = 2 + layer * 2;

            let (_, dk) = outputs[dk_idx]
                .try_extract_tensor::<f32>()
                .with_context(|| format!("present.{layer}.decoder.key"))?;
            let (_, dv) = outputs[dv_idx]
                .try_extract_tensor::<f32>()
                .with_context(|| format!("present.{layer}.decoder.value"))?;

            kv.insert(
                format!("past_key_values.{layer}.decoder.key"),
                (vec![1, n_heads, dec_seq, d_kv], dk.to_vec()),
            );
            kv.insert(
                format!("past_key_values.{layer}.decoder.value"),
                (vec![1, n_heads, dec_seq, d_kv], dv.to_vec()),
            );

            // Encoder KV: computed on step 0 (use_cache=false), constant thereafter.
            if !use_cache {
                let ek_idx = 1 + n_layers * 2 + layer * 2;
                let ev_idx = 2 + n_layers * 2 + layer * 2;

                let (_, ek) = outputs[ek_idx]
                    .try_extract_tensor::<f32>()
                    .with_context(|| format!("present.{layer}.encoder.key"))?;
                let (_, ev) = outputs[ev_idx]
                    .try_extract_tensor::<f32>()
                    .with_context(|| format!("present.{layer}.encoder.value"))?;

                kv.insert(
                    format!("past_key_values.{layer}.encoder.key"),
                    (vec![1, n_heads, enc_seq, d_kv], ek.to_vec()),
                );
                kv.insert(
                    format!("past_key_values.{layer}.encoder.value"),
                    (vec![1, n_heads, enc_seq, d_kv], ev.to_vec()),
                );
            }
        }

        use_cache = true; // all steps after 0 use the populated cache

        if next == EOS_TOKEN {
            break;
        }
        tokens.push(next);
    }

    Ok(tokens)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Index of the largest logit (the last one on an exact tie). Returns an error
/// instead of panicking if the model produced a NaN.
pub fn argmax(logits: &[f32]) -> Result<i64> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            anyhow::bail!("decoder produced a NaN logit at vocabulary index {i}");
        }
        match best {
            Some((_, b)) if v < b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map(|(i, _)| i as i64).context("empty logits")
}

pub fn max_decode_steps(audio_len: usize) -> usize {
    let by_audio = (audio_len as f64 / 16000.0 * MAX_STEPS_PER_SEC as f64) as usize;
    by_audio.clamp(MIN_DECODE_STEPS, MAX_POSITION_EMBED)
}

fn past_kv_names(num_layers: usize) -> Vec<String> {
    let mut v = Vec::with_capacity(num_layers * 4);
    for layer in 0..num_layers {
        for module in ["decoder", "encoder"] {
            for kv in ["key", "value"] {
                v.push(format!("past_key_values.{layer}.{module}.{kv}"));
            }
        }
    }
    v
}

// ---------------------------------------------------------------------------
// Tokenizer
//
// Moonshine uses a SentencePiece-style BPE tokenizer (Llama family):
//   - U+2581 marks a word-initial space,
//   - bytes that have no token of their own are written as <0xNN>, and
//     several of them in a row form one UTF-8 character (ByteFallback),
//   - <s>, </s>, <unk> and the <<ST_n>> tokens are special and never spoken.
// ---------------------------------------------------------------------------

pub struct Tokenizer {
    id_to_token: HashMap<i64, String>,
    special_ids: HashSet<i64>,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let val: serde_json::Value =
            serde_json::from_str(&raw).context("parsing tokenizer.json")?;

        let vocab = val["model"]["vocab"]
            .as_object()
            .context("tokenizer.json: model.vocab not an object")?;

        let mut id_to_token: HashMap<i64, String> = HashMap::with_capacity(vocab.len());
        for (tok, id) in vocab {
            let id = id.as_i64().with_context(|| {
                format!("tokenizer.json: id of token {tok:?} is not an integer")
            })?;
            id_to_token.insert(id, tok.clone());
        }

        let mut special_ids = HashSet::new();
        if let Some(added) = val["added_tokens"].as_array() {
            for entry in added {
                let Some(id) = entry["id"].as_i64() else {
                    continue;
                };
                if entry["special"].as_bool().unwrap_or(false) {
                    special_ids.insert(id);
                } else if let Some(content) = entry["content"].as_str() {
                    id_to_token.entry(id).or_insert_with(|| content.to_string());
                }
            }
        }

        Ok(Self {
            id_to_token,
            special_ids,
        })
    }

    pub fn decode(&self, ids: &[i64]) -> String {
        // Collect bytes first: a character such as "é" arrives as two
        // consecutive <0xNN> tokens and only makes sense once joined.
        let mut bytes: Vec<u8> = Vec::new();
        for id in ids {
            if self.special_ids.contains(id) {
                continue;
            }
            let Some(tok) = self.id_to_token.get(id) else {
                continue;
            };
            match byte_token(tok) {
                Some(b) => bytes.push(b),
                None => bytes.extend_from_slice(tok.replace('\u{2581}', " ").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

/// `<0x0A>` style byte-fallback token to its byte value.
pub fn byte_token(tok: &str) -> Option<u8> {
    if tok.len() != 6 || !tok.starts_with("<0x") || !tok.ends_with('>') {
        return None;
    }
    let hex = tok.get(3..5)?;
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}
