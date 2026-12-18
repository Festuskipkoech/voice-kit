use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    pub vad: VadConfig,
    pub stt: SttConfig,
    pub llm: LlmConfig,
    pub tts: TtsConfig,
    pub session_policy: SessionPolicy,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub max_connections: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VadConfig {
    /// Registry key for the VAD model (e.g. "silero-vad").
    pub model: String,
    pub threshold: f32,
    pub silence_ms: u64,
    pub chunk_samples: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SttConfig {
    pub provider: String,
    /// Registry key for the STT model (e.g. "moonshine-small").
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    pub provider: String,
    /// Registry key for the LLM model (e.g. "gemma3-1b-q4").
    pub model: String,
    pub system_prompt: String,
    pub context_size: u32,

    /// CPU threads used while generating the reply, one token at a time. This
    /// is limited by memory speed, so more threads than physical cores rarely
    /// helps. Must be at least 1.
    pub n_threads: i32,
    /// CPU threads used while reading the prompt. Reading is limited by
    /// compute, so this can use every logical core. Must be at least 1.
    pub n_threads_batch: i32,

    /// Sampling temperature. 0 or below selects greedy decoding.
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    /// Fixed seed: the same prompt gives the same reply. Set to 4294967295
    /// for a different random seed on every turn.
    pub seed: u32,
    /// Maximum tokens generated per turn. Keeps voice replies short.
    pub max_new_tokens: usize,
    /// The first chunk of a reply may be spoken at its first comma, colon,
    /// semicolon or dash once it holds at least this many characters, instead
    /// of waiting for the end of the sentence. Later chunks always end at
    /// sentence boundaries. 0 turns this off.
    pub first_chunk_min_chars: usize,
    /// Optional (omit the key for no extra cap). Upper bound on the prompt (system prompt plus kept history),
    /// in tokens. Oldest turns are dropped to stay under it. Lower values mean
    /// a faster first word because the whole prompt is re-read every turn.
    /// When unset the bound is `context_size - max_new_tokens`.
    pub max_history_tokens: Option<usize>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "llamacpp".to_string(),
            model: String::new(),
            system_prompt: String::new(),
            context_size: 2048,
            n_threads: 2,
            n_threads_batch: 4,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            max_new_tokens: 256,
            first_chunk_min_chars: 0,
            max_history_tokens: None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TtsConfig {
    pub provider: String,
    /// Registry key for the TTS model (e.g. "paradee-int8").
    pub model: String,
    pub voice: String,
    pub sample_rate: u32,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct SessionPolicy {
    pub allow_system_prompt_override: bool,
    pub allow_voice_override: bool,
    pub allow_vad_override: bool,
}

impl Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("reading config {:?}", path.as_ref()))?;
        toml::from_str(&raw).context("parsing config.toml")
    }
}
