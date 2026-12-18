use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use clap::Args as ClapArgs;

use voicekit_core::engines::TtsEngine;
use voicekit_core::text_clean;

use crate::audio::Player;
use crate::dsp::peak;
use crate::{wav, Ctx};

/// The protocol fixes server output at 24 kHz and the engine ignores
/// `tts.sample_rate` from the config, so the probe plays at 24 kHz too.
pub const TTS_RATE: u32 = 24_000;

#[derive(ClapArgs)]
pub struct Args {
    /// Text to speak. Omit to type sentences interactively.
    text: Option<String>,

    /// Voice id (af_heart, bf_isabella, am_puck, bm_fable). Defaults to the config.
    #[arg(long)]
    voice: Option<String>,

    /// Also write the audio to this WAV file (only with a single TEXT argument).
    #[arg(long)]
    out: Option<PathBuf>,

    /// Synthesize and report, but do not play.
    #[arg(long)]
    no_play: bool,
}

pub fn run(ctx: &Ctx, args: Args) -> Result<()> {
    let tts = ctx.tts()?;
    let voice = args
        .voice
        .clone()
        .unwrap_or_else(|| ctx.config.tts.voice.clone());
    let player = if args.no_play {
        None
    } else {
        Some(Player::open()?)
    };

    if ctx.config.tts.sample_rate != TTS_RATE {
        eprintln!(
            "  note: config tts.sample_rate is {} but the engine output is played at {} Hz",
            ctx.config.tts.sample_rate, TTS_RATE
        );
    }
    eprintln!("  voice: {voice}\n");

    if let Some(text) = args.text {
        speak(&*tts, player.as_ref(), &text, &voice, args.out.as_deref())?;
        return Ok(());
    }

    eprintln!("  type a sentence and press Enter. /quit exits.\n");
    let stdin = std::io::stdin();
    loop {
        eprint!("say> ");
        std::io::stderr().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/quit" || line == "/exit" {
            break;
        }
        if let Err(e) = speak(&*tts, player.as_ref(), line, &voice, None) {
            eprintln!("  TTS error: {e:#}\n");
        }
    }
    Ok(())
}

fn speak(
    tts: &dyn TtsEngine,
    player: Option<&Player>,
    text: &str,
    voice: &str,
    out: Option<&Path>,
) -> Result<()> {
    let cleaned = text_clean::clean(text);
    eprintln!("  raw     : {text:?}");
    eprintln!("  cleaned : {cleaned:?}");

    if cleaned.trim().is_empty() {
        eprintln!("  empty after cleaning, the server would skip this sentence\n");
        return Ok(());
    }

    let t0 = Instant::now();
    let audio = tts.synthesize(&cleaned, voice)?;
    let took = t0.elapsed();

    let secs = audio.len() as f32 / TTS_RATE as f32;
    let pk = peak(&audio);
    eprintln!(
        "  audio   : {} samples = {secs:.2}s | peak {pk:.3} | synth {} ms | realtime factor {:.2}",
        audio.len(),
        took.as_millis(),
        took.as_secs_f32() / secs.max(1e-6)
    );
    if audio.iter().any(|s| !s.is_finite()) {
        eprintln!("  warning: output contains NaN or infinite samples");
    }
    if pk < 0.01 {
        eprintln!("  warning: output is essentially silent");
    }
    if secs < 0.15 * cleaned.chars().count() as f32 / 10.0 {
        eprintln!(
            "  warning: very short for this much text, the phoneme sequence may have been cut"
        );
    }

    if let Some(path) = out {
        wav::write_mono(path, &audio, TTS_RATE)?;
        eprintln!("  saved   : {}", path.display());
    }
    if let Some(p) = player {
        p.enqueue(&audio, TTS_RATE);
        p.wait_idle();
    }
    eprintln!();
    Ok(())
}
