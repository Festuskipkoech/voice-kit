#![cfg(feature = "integration")]

use std::path::PathBuf;
use voicekit_core::config::Config;
use voicekit_core::engines::{TtsEngine, build_tts};
use voicekit_core::registry::ModelRegistry;

fn env_path(var: &str, default: &str) -> PathBuf {
    std::env::var(var)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(default))
}

fn load() -> (Config, Box<dyn TtsEngine>) {
    let cfg = Config::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/config.toml"))
        .expect("config");

    let registry =
        ModelRegistry::from_file(env_path("VOICEKIT_REGISTRY", "models.toml")).expect("registry");
    let models_dir = env_path("VOICEKIT_MODELS_DIR", "/models");
    let model_path = registry
        .resolve(&cfg.tts.model, &models_dir)
        .expect("resolve tts path");

    let engine = build_tts(&cfg.tts, &model_path).expect("build_tts");
    (cfg, engine)
}

#[test]
fn synthesizes_sentence() {
    let (cfg, engine) = load();

    let audio = engine
        .synthesize("Hello, world.", &cfg.tts.voice)
        .expect("synthesize");

    assert!(!audio.is_empty(), "expected non-empty audio, got nothing");
    // Paradee outputs 24kHz - a minimal sentence should be at least 0.3s
    assert!(
        audio.len() > 24000 / 3,
        "audio suspiciously short: {} samples",
        audio.len()
    );
}

/// One run-on sentence of about 1000 characters, with no full stop. That is far
/// more than the model takes in one call (510 phonemes), so it has to be spoken
/// in pieces. Before the text was split, only the first 510 phonemes were spoken
/// and the rest was lost.
#[test]
fn a_very_long_sentence_is_spoken_in_full() {
    let (cfg, engine) = load();

    let phrase = "and then I walked to the market and bought some bread and cheese ";
    let one = engine
        .synthesize(phrase.trim(), &cfg.tts.voice)
        .expect("synthesize one phrase");

    let long: String = phrase.repeat(15);
    assert!(long.len() > 900, "test text is too short to need splitting");
    let all = engine
        .synthesize(long.trim(), &cfg.tts.voice)
        .expect("synthesize long text");

    // Fifteen phrases should take about fifteen times as long as one. If the
    // end were cut at 510 phonemes it would be nearer seven.
    println!(
        "one phrase: {} samples, fifteen: {} samples",
        one.len(),
        all.len()
    );
    assert!(
        all.len() > one.len() * 10,
        "long text was cut short: {} samples for fifteen phrases, {} for one",
        all.len(),
        one.len()
    );
}

#[test]
fn text_with_a_rare_name_is_still_spoken() {
    let (cfg, engine) = load();

    let plain = engine
        .synthesize("Please open the file.", &cfg.tts.voice)
        .expect("plain");
    let with_name = engine
        .synthesize("Please open the Voicekit file.", &cfg.tts.voice)
        .expect("with name");

    // The extra word must add speech, not vanish.
    assert!(
        with_name.len() > plain.len() + 24000 / 10,
        "the unusual word added no audio: {} vs {} samples",
        with_name.len(),
        plain.len()
    );
}
