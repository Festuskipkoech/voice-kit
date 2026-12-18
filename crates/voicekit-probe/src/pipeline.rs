//! Full loop, structured like the server's session: VAD gates an utterance,
//! STT transcribes it, the LLM streams tokens into a sentence buffer, and each
//! finished sentence is cleaned, synthesized and queued to the speakers while
//! the LLM keeps generating.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::Args as ClapArgs;

use voicekit_core::engines::{LlmEngine, TtsEngine};
use voicekit_core::sentence::SentenceBuffer;
use voicekit_core::session::{Role, Turn};
use voicekit_core::text_clean;

use crate::audio::{Mic, Player};
use crate::llm::{generate_streaming, print_engine_view};
use crate::stt::transcribe_report;
use crate::tts::TTS_RATE;
use crate::{wav, Ctx};

#[derive(ClapArgs)]
pub struct Args {
    /// Print the exact text the model receives on every turn.
    #[arg(long)]
    show_prompt: bool,

    /// Voice id. Defaults to the config.
    #[arg(long)]
    voice: Option<String>,

    /// Each turn's input and reply audio are saved here.
    #[arg(long, default_value = "probe-out")]
    out_dir: PathBuf,
}

/// Cleans, synthesizes and queues sentences, remembering when the first audio
/// was produced and keeping the full reply audio for saving.
struct Speaker<'a> {
    tts: &'a dyn TtsEngine,
    player: &'a Player,
    voice: &'a str,
    audio: Vec<f32>,
    first_audio: Option<Instant>,
}

impl Speaker<'_> {
    fn say(&mut self, sentence: &str) -> Result<()> {
        let cleaned = text_clean::clean(sentence);
        if cleaned.trim().is_empty() {
            return Ok(());
        }
        let pcm = self.tts.synthesize(&cleaned, self.voice)?;
        if self.first_audio.is_none() {
            self.first_audio = Some(Instant::now());
        }
        self.player.enqueue(&pcm, TTS_RATE);
        self.audio.extend_from_slice(&pcm);
        Ok(())
    }
}

pub fn run(ctx: &Ctx, args: Args) -> Result<()> {
    let stt = ctx.stt()?;
    let llm: Arc<dyn LlmEngine> = Arc::from(ctx.llm()?);
    let tts = ctx.tts()?;
    let mut vad = ctx.vad()?;

    let voice = args
        .voice
        .clone()
        .unwrap_or_else(|| ctx.config.tts.voice.clone());
    let system = ctx.config.llm.system_prompt.clone();

    std::fs::create_dir_all(&args.out_dir)?;
    let mut mic = Mic::open()?;
    let player = Player::open()?;

    eprintln!("\n  voice: {voice}");
    eprintln!("  turns are saved to {}/", args.out_dir.display());
    eprintln!("  Speak. Ctrl+C to stop.\n  {}", "-".repeat(50));

    let mut history: Vec<Turn> = Vec::new();
    let mut turn = 0usize;

    loop {
        let Some(chunk) = mic.next_chunk()? else {
            continue;
        };
        let utterance = match vad.process_chunk(&chunk) {
            Ok(Some(u)) => u,
            Ok(None) => continue,
            Err(e) => {
                eprintln!("  [VAD error] {e:#}");
                continue;
            }
        };

        turn += 1;
        let t_dispatch = Instant::now();
        wav::write_mono(
            &args.out_dir.join(format!("turn-{turn:03}-in.wav")),
            &utterance,
            16_000,
        )?;

        eprintln!(
            "\n  [{turn}] heard {:.2}s",
            utterance.len() as f32 / 16_000.0
        );
        let transcript = match transcribe_report(&*stt, &utterance) {
            Ok(t) if !t.is_empty() => t,
            Ok(_) => {
                eprintln!("  (empty transcript, ignoring)");
                continue;
            }
            Err(e) => {
                eprintln!("  STT error: {e:#}");
                continue;
            }
        };
        let t_stt = t_dispatch.elapsed();
        println!("  you: {transcript}");

        history.push(Turn {
            role: Role::User,
            content: transcript.clone(),
        });
        if args.show_prompt {
            print_engine_view(&llm, &system, &history);
        }

        let mut speaker = Speaker {
            tts: &*tts,
            player: &player,
            voice: &voice,
            audio: Vec::new(),
            first_audio: None,
        };
        let mut sentences = SentenceBuffer::new();

        print!("  bot: ");
        std::io::stdout().flush().ok();
        let result = generate_streaming(&llm, system.clone(), history.clone(), |tok| {
            print!("{tok}");
            std::io::stdout().flush().ok();
            for s in sentences.push(tok) {
                speaker.say(&s)?;
            }
            Ok(())
        });
        println!();

        let stats = match result {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  pipeline error: {e:#}");
                history.pop();
                player.wait_idle();
                mic.drain();
                continue;
            }
        };

        if let Some(tail) = sentences.flush() {
            if let Err(e) = speaker.say(&tail) {
                eprintln!("  TTS error on final sentence: {e:#}");
            }
        }

        let first_audio_ms = speaker
            .first_audio
            .map(|t| t.duration_since(t_dispatch).as_millis());
        eprintln!(
            "  timings: stt {} ms | first token +{} ms | first audio at {} ms | llm total {} ms | {} tokens",
            t_stt.as_millis(),
            stats.first_token.map_or(0, |d| d.as_millis()),
            first_audio_ms.map_or("n/a".to_string(), |v| v.to_string()),
            stats.total.as_millis(),
            stats.tokens
        );

        if !speaker.audio.is_empty() {
            wav::write_mono(
                &args.out_dir.join(format!("turn-{turn:03}-out.wav")),
                &speaker.audio,
                TTS_RATE,
            )?;
        }

        history.push(Turn {
            role: Role::Assistant,
            content: stats.text,
        });

        // Wait for playback, then discard what the mic heard meanwhile so the
        // assistant does not transcribe itself.
        player.wait_idle();
        mic.drain();
    }
}
