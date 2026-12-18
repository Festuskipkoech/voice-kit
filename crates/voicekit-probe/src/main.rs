//! Per-layer probes for Voicekit.
//!
//!   voicekit-probe stt            speak into the mic, see the transcript
//!   voicekit-probe stt wav f    transcribe a file (repeatable, no mic noise)
//!   voicekit-probe llm            type, get the streamed reply (chat REPL)
//!   voicekit-probe llm --bench-threads 1,2,3,4
//!                                 speed test for the LLM thread settings
//!   voicekit-probe tts "text"     synthesize and play through the speakers
//!   voicekit-probe loop           mic -> STT -> LLM -> TTS -> speakers
//!
//! Every subcommand prints the intermediate values that matter for diagnosing
//! a bad answer: audio level and duration, the exact prompt the model receives,
//! the text before and after cleaning, timings.

mod audio;
mod dsp;
mod llm;
mod pipeline;
mod stt;
mod tts;
mod wav;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use voicekit_core::config::{Config, LlmConfig};
use voicekit_core::engines::{build_llm, build_stt, build_tts, build_vad};
use voicekit_core::engines::{LlmEngine, SttEngine, TtsEngine};
use voicekit_core::registry::ModelRegistry;
use voicekit_core::vad::VadEngine;

#[derive(Parser)]
#[command(
    name = "voicekit-probe",
    about = "Probe each Voicekit layer on its own, or the whole loop. Ctrl+C to stop."
)]
struct Cli {
    #[arg(long, default_value = "config.local.toml", global = true)]
    config: String,

    #[arg(long, default_value = "models.toml", global = true)]
    registry: String,

    #[arg(long, default_value = "/models", global = true)]
    models_dir: String,

    /// Use this many threads for generating the reply instead of
    /// llm.n_threads from the config.
    #[arg(long, global = true)]
    n_threads: Option<i32>,

    /// Use this many threads for reading the prompt instead of
    /// llm.n_threads_batch from the config.
    #[arg(long, global = true)]
    n_threads_batch: Option<i32>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Speech to text: microphone (VAD-gated) or a WAV file.
    Stt(stt::Args),
    /// Chat with the language model in the terminal.
    Llm(llm::Args),
    /// Text to speech, played through the speakers.
    Tts(tts::Args),
    /// Full pipeline: mic -> STT -> LLM -> TTS -> speakers.
    Loop(pipeline::Args),
}

/// Loaded config and registry plus helpers that build engines the same way the
/// server does.
pub struct Ctx {
    pub config: Config,
    registry: ModelRegistry,
    models_dir: PathBuf,
}

impl Ctx {
    fn load(cli: &Cli) -> Result<Self> {
        let mut config = Config::from_file(&cli.config)
            .with_context(|| format!("loading config '{}'", cli.config))?;
        if let Some(n) = cli.n_threads {
            config.llm.n_threads = n;
        }
        if let Some(n) = cli.n_threads_batch {
            config.llm.n_threads_batch = n;
        }
        let registry = ModelRegistry::from_file(&cli.registry)
            .with_context(|| format!("loading registry '{}'", cli.registry))?;
        Ok(Self {
            config,
            registry,
            models_dir: PathBuf::from(&cli.models_dir),
        })
    }

    pub fn stt(&self) -> Result<Box<dyn SttEngine>> {
        let dir = self
            .registry
            .resolve_dir(&self.config.stt.model, &self.models_dir, "stt")?;
        eprintln!("  loading STT  {}", dir.display());
        build_stt(&self.config.stt, &dir).context("building STT")
    }

    pub fn llm(&self) -> Result<Box<dyn LlmEngine>> {
        self.llm_with(&self.config.llm)
    }

    /// Build the LLM from `cfg` instead of the loaded config. Used by the
    /// thread speed test, which tries several settings in one run.
    pub fn llm_with(&self, cfg: &LlmConfig) -> Result<Box<dyn LlmEngine>> {
        let file = self
            .registry
            .resolve_file(&cfg.model, &self.models_dir, "llm")?;
        eprintln!(
            "  loading LLM  {} (generate threads {}, prompt threads {})",
            file.display(),
            cfg.n_threads,
            cfg.n_threads_batch
        );
        build_llm(cfg, &file).context("building LLM")
    }

    pub fn tts(&self) -> Result<Box<dyn TtsEngine>> {
        let dir = self
            .registry
            .resolve_dir(&self.config.tts.model, &self.models_dir, "tts")?;
        eprintln!("  loading TTS  {}", dir.display());
        build_tts(&self.config.tts, &dir).context("building TTS")
    }

    pub fn vad(&self) -> Result<Box<dyn VadEngine>> {
        let file = self
            .registry
            .resolve_file(&self.config.vad.model, &self.models_dir, "vad")?;
        eprintln!(
            "  loading VAD  {} (threshold {}, silence {} ms)",
            file.display(),
            self.config.vad.threshold,
            self.config.vad.silence_ms
        );
        build_vad(&self.config.vad, &file).context("building VAD")
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "voicekit_probe=info,voicekit_core=warn".parse().unwrap()),
        )
        .init();

    let cli = Cli::parse();
    let ctx = Ctx::load(&cli)?;

    match cli.cmd {
        Cmd::Stt(args) => stt::run(&ctx, args),
        Cmd::Llm(args) => llm::run(&ctx, args),
        Cmd::Tts(args) => tts::run(&ctx, args),
        Cmd::Loop(args) => pipeline::run(&ctx, args),
    }
}
