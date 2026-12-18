use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Args as ClapArgs;

use voicekit_core::engines::SttEngine;

use crate::audio::Mic;
use crate::dsp::{peak, rms};
use crate::{wav, Ctx};

#[derive(ClapArgs)]
pub struct Args {
    /// Transcribe this WAV file instead of listening to the microphone.
    #[arg(long)]
    wav: Option<PathBuf>,

    /// Utterances heard from the microphone are saved here as WAV files, so
    /// you can listen to exactly what the STT engine was given.
    #[arg(long, default_value = "probe-out")]
    out_dir: PathBuf,
}

pub fn run(ctx: &Ctx, args: Args) -> Result<()> {
    let stt = ctx.stt()?;

    if let Some(path) = args.wav {
        let audio = wav::read_16k_mono(&path)?;
        eprintln!("\n  file: {}", path.display());
        let text = transcribe_report(&*stt, &audio)?;
        println!("  {text}");
        return Ok(());
    }

    std::fs::create_dir_all(&args.out_dir)?;
    let mut vad = ctx.vad()?;
    let mut mic = Mic::open()?;
    eprintln!(
        "\n  microphone: default input, captured at {} Hz",
        mic.src_rate
    );
    eprintln!("  utterances are saved to {}/", args.out_dir.display());
    eprintln!("  Speak. Ctrl+C to stop.\n  {}", "-".repeat(50));

    let mut turn = 0usize;
    loop {
        let Some(chunk) = mic.next_chunk()? else {
            continue;
        };
        match vad.process_chunk(&chunk) {
            Ok(Some(utterance)) => {
                turn += 1;
                let saved = args.out_dir.join(format!("utt-{turn:03}.wav"));
                wav::write_mono(&saved, &utterance, 16_000)?;
                eprintln!("\n  [{turn}] VAD dispatched -> {}", saved.display());
                match transcribe_report(&*stt, &utterance) {
                    Ok(text) if text.is_empty() => eprintln!("  (empty transcript)"),
                    Ok(text) => println!("  [{turn}] {text}"),
                    Err(e) => eprintln!("  STT error: {e:#}"),
                }
            }
            Ok(None) => {}
            Err(e) => eprintln!("  [VAD error] {e:#}"),
        }
    }
}

/// Run STT on 16 kHz mono audio and print everything useful about the input.
pub fn transcribe_report(stt: &dyn SttEngine, audio: &[f32]) -> Result<String> {
    let secs = audio.len() as f32 / 16_000.0;
    let pk = peak(audio);
    let level = rms(audio);
    // Mirrors the cap in the Moonshine engine: 6 tokens per second, max 448.
    let step_cap = ((secs as f64 * 6.0) as usize).min(448);

    eprintln!("  audio {secs:.2}s | peak {pk:.3} | rms {level:.4} | decode step cap {step_cap}");
    if pk < 0.05 {
        eprintln!("  warning: very quiet input (peak < 0.05). Raise the mic gain.");
    }
    if pk >= 0.999 {
        eprintln!("  warning: input is clipping. Lower the mic gain.");
    }

    let t0 = Instant::now();
    let text = stt.transcribe(audio)?;
    let ms = t0.elapsed().as_millis();
    eprintln!("  stt {ms} ms");

    Ok(text.trim().to_string())
}
