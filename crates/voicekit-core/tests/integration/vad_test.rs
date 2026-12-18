// vad integration tests
#![cfg(feature = "integration")]

use std::path::PathBuf;
use voicekit_core::config::Config;
use voicekit_core::engines::build_vad;
use voicekit_core::registry::ModelRegistry;
use voicekit_core::vad::{CHUNK_SAMPLES, VadEngine};

fn env_path(var: &str, default: &str) -> PathBuf {
    std::env::var(var)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(default))
}

fn fixture(name: &str) -> String {
    format!("{}/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

/// Read a WAV file and return 16 kHz f32 mono PCM.
/// Resamples automatically if the file is not already 16 kHz.
fn read_wav_to_16k(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let src_rate = spec.sample_rate;

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.expect("sample") as f32 / i16::MAX as f32)
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
    };

    if src_rate == 16_000 {
        return samples;
    }

    // Simple linear resampling to 16 kHz - sufficient for VAD tests.
    let ratio = src_rate as f64 / 16_000.0;
    let out_len = (samples.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let lo = pos as usize;
            let hi = (lo + 1).min(samples.len() - 1);
            let frac = (pos - lo as f64) as f32;
            samples[lo] * (1.0 - frac) + samples[hi] * frac
        })
        .collect()
}

fn build_engine() -> Box<dyn VadEngine> {
    let cfg = Config::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/config.toml"))
        .expect("config");
    let registry =
        ModelRegistry::from_file(env_path("VOICEKIT_REGISTRY", "models.toml")).expect("registry");
    let models_dir = env_path("VOICEKIT_MODELS_DIR", "/models");
    // The VAD model is a single .onnx file, so resolve the file, not the directory.
    let model_path = registry
        .resolve_file(&cfg.vad.model, &models_dir, "vad")
        .expect("resolve vad path");
    build_vad(&cfg.vad, &model_path).expect("build_vad")
}

/// Feed a slice of f32 PCM through the VAD in CHUNK_SAMPLES-sized windows.
/// Returns all dispatched utterances, then calls flush() for any trailing speech.
fn run_vad(vad: &mut Box<dyn VadEngine>, audio: &[f32]) -> Vec<Vec<f32>> {
    let mut utterances = Vec::new();

    for chunk in audio.chunks(CHUNK_SAMPLES) {
        if chunk.len() < CHUNK_SAMPLES {
            // drop any incomplete final chunk - VAD requires exactly CHUNK_SAMPLES
            break;
        }
        if let Some(utt) = vad.process_chunk(chunk).expect("process_chunk") {
            utterances.push(utt);
        }
    }

    if let Some(tail) = vad.flush() {
        utterances.push(tail);
    }

    utterances
}

// -
// silence.wav - pure digital silence (2 s @ 16 kHz)
// -

#[test]
fn silence_never_dispatches() {
    let mut vad = build_engine();
    let audio = read_wav_to_16k(&fixture("silence.wav"));
    let utterances = run_vad(&mut vad, &audio);
    assert!(
        utterances.is_empty(),
        "expected no utterances from silence, got {}",
        utterances.len()
    );
}

// -
// steady low-level noise, generated here (deterministic, no fixture file)
// -

#[test]
fn background_noise_never_dispatches() {
    let mut state: u32 = 0x1234_5678;
    let audio: Vec<f32> = (0..16_000 * 3)
        .map(|_| {
            // xorshift32, scaled to +/- 0.03
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state as f32 / u32::MAX as f32) - 0.5) * 0.06
        })
        .collect();

    let mut vad = build_engine();
    let utterances = run_vad(&mut vad, &audio);
    assert!(
        utterances.is_empty(),
        "background noise produced {} utterance(s)",
        utterances.len()
    );
}

// -
// hello.wav - TTS speech followed by 2 s of silence
// Expect exactly 1 utterance; trailing silence must be trimmed.
// -

#[test]
fn hello_dispatches_once_with_trimmed_silence() {
    let mut vad = build_engine();
    let audio = read_wav_to_16k(&fixture("hello.wav"));
    let total_samples = audio.len();
    let utterances = run_vad(&mut vad, &audio);

    assert_eq!(
        utterances.len(),
        1,
        "expected 1 utterance from hello.wav, got {}",
        utterances.len()
    );

    let utt = &utterances[0];
    assert!(
        utt.len() > CHUNK_SAMPLES,
        "utterance too short ({} samples), likely a false trigger",
        utt.len()
    );
    assert!(
        utt.len() < total_samples,
        "utterance spans the whole file - silence was not trimmed"
    );

    println!(
        "[VAD] hello.wav: 1 utterance, {} samples ({:.2} s)",
        utt.len(),
        utt.len() as f32 / 16_000.0
    );
}

// -
// The same engine must handle consecutive utterances: model state is reset
// between them, so the second one is detected just like the first.
// -

#[test]
fn consecutive_utterances_are_each_detected() {
    let one = read_wav_to_16k(&fixture("hello.wav"));
    let mut audio = one.clone();
    audio.extend_from_slice(&one);

    let mut vad = build_engine();
    let utterances = run_vad(&mut vad, &audio);

    assert_eq!(
        utterances.len(),
        2,
        "expected 2 utterances from hello.wav played twice, got {}",
        utterances.len()
    );
    println!(
        "[VAD] hello.wav x2: lengths {:?}",
        utterances.iter().map(|u| u.len()).collect::<Vec<_>>()
    );
}

// -
// recording*.wav - real microphone audio with noise
// Expect: at least 1 utterance dispatched, each utterance is a sane length.
// -

fn assert_speech_detected(name: &str) {
    let mut vad = build_engine();
    let audio = read_wav_to_16k(&fixture(name));
    let total_samples = audio.len();
    let utterances = run_vad(&mut vad, &audio);

    assert!(
        !utterances.is_empty(),
        "[VAD] {name}: expected at least 1 utterance, got none"
    );

    for (i, utt) in utterances.iter().enumerate() {
        assert!(
            utt.len() > CHUNK_SAMPLES,
            "[VAD] {name} utterance {i}: too short ({} samples)",
            utt.len()
        );
        assert!(
            utt.len() < total_samples,
            "[VAD] {name} utterance {i}: spans whole file - silence not detected"
        );
    }

    println!(
        "[VAD] {name}: {} utterance(s), lengths: {:?}",
        utterances.len(),
        utterances.iter().map(|u| u.len()).collect::<Vec<_>>()
    );
}

#[test]
fn vad_detects_speech_recording1() {
    assert_speech_detected("recording1.wav");
}

#[test]
fn vad_detects_speech_recording2() {
    assert_speech_detected("recording2.wav");
}

#[test]
fn vad_detects_speech_recording3() {
    assert_speech_detected("recording3.wav");
}

#[test]
fn vad_detects_speech_recording4() {
    assert_speech_detected("recording4.wav");
}
