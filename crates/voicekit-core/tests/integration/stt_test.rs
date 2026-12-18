#![cfg(feature = "integration")]

use std::path::PathBuf;
use voicekit_core::config::Config;
use voicekit_core::engines::build_stt;
use voicekit_core::registry::ModelRegistry;

fn env_path(var: &str, default: &str) -> PathBuf {
    std::env::var(var)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(default))
}

fn read_wav(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    assert_eq!(reader.spec().sample_rate, 16000, "fixture must be 16 kHz");
    reader
        .samples::<i16>()
        .map(|s| s.expect("sample") as f32 / i16::MAX as f32)
        .collect()
}

fn build_engine() -> Box<dyn voicekit_core::engines::SttEngine> {
    let cfg = Config::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/config.toml"))
        .expect("config");
    let registry =
        ModelRegistry::from_file(env_path("VOICEKIT_REGISTRY", "models.toml")).expect("registry");
    let models_dir = env_path("VOICEKIT_MODELS_DIR", "/models");
    let model_path = registry
        .resolve(&cfg.stt.model, &models_dir)
        .expect("resolve stt path");
    build_stt(&cfg.stt, &model_path).expect("build_stt")
}

fn fixture(name: &str) -> String {
    format!("{}/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

fn transcribe(engine: &dyn voicekit_core::engines::SttEngine, wav: &str) -> String {
    let audio = read_wav(wav);
    let result = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] {wav}: {result:?}");
    result
}

// hello.wav - "Hello"

#[test]
fn transcribes_hello_fixture() {
    let engine = build_engine();
    let t = transcribe(&*engine, &fixture("hello.wav"));
    assert!(
        t.contains("hello") || t.contains("hey"),
        "expected 'hello', got: {t:?}"
    );
}

// recording1.wav - "Hello, and welcome to yet another tutorial today
//                   we are going to talk about python programming"

#[test]
fn transcribes_recording1() {
    let engine = build_engine();
    let t = transcribe(&*engine, &fixture("recording1.wav"));
    assert!(t.contains("hello"), "missing 'hello' in: {t:?}");
    assert!(t.contains("tutorial"), "missing 'tutorial' in: {t:?}");
    assert!(t.contains("python"), "missing 'python' in: {t:?}");
}

// recording2.wav - "Hello, what! i didn't know the capital of Kenya is Nairobi"

// #[test]
// fn transcribes_recording2() {
//     let engine = build_engine();
//     let t = transcribe(&*engine, &fixture("recording2.wav"));
//     assert!(t.contains("hello"), "missing 'hello' in: {t:?}");
//     assert!(t.contains("kenya"), "missing 'kenya' in: {t:?}");
//     assert!(t.contains("nairobi"), "missing 'nairobi' in: {t:?}");
// }

// recording3.wav - "Hello, the capital city of Kenya is Nairobi"

// #[test]
// fn transcribes_recording3() {
//     let engine = build_engine();
//     let t = transcribe(&*engine, &fixture("recording3.wav"));
//     assert!(t.contains("hello"), "missing 'hello' in: {t:?}");
//     assert!(t.contains("kenya"), "missing 'kenya' in: {t:?}");
//     assert!(t.contains("nairobi"), "missing 'nairobi' in: {t:?}");
// }

// recording4.wav - "Hello, the capital city of Kenya is Nairobi and Kenya looks amazing"

#[test]
fn transcribes_recording4() {
    let engine = build_engine();
    let t = transcribe(&*engine, &fixture("recording4.wav"));
    assert!(t.contains("hello"), "missing 'hello' in: {t:?}");
    assert!(t.contains("nairobi"), "missing 'nairobi' in: {t:?}");
    assert!(
        t.contains("amazing") || t.contains("kenya"),
        "missing content in: {t:?}"
    );
}

// recording6.wav - "Who is Erling Haaland? Erling Haaland is a Mancity player"

// #[test]
// fn transcribes_recording6() {
//     let engine = build_engine();
//     let t = transcribe(&*engine, &fixture("recording6.wav"));
//     assert!(
//         t.contains("haaland") || t.contains("erling"),
//         "missing 'haaland' in: {t:?}"
//     );
//     assert!(
//         t.contains("city") || t.contains("player") || t.contains("manchester"),
//         "missing team/role in: {t:?}"
//     );
// }

// ---------------------------------------------------------------------------
// Helpers for TTS-output fixtures (24 kHz → resampled to 16 kHz for STT)
// ---------------------------------------------------------------------------

fn read_wav_24k(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    assert_eq!(
        reader.spec().sample_rate,
        24000,
        "response fixture must be 24 kHz"
    );
    let samples_24k: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.expect("sample") as f32 / i16::MAX as f32)
        .collect();
    // Simple 3:2 decimation: keep every 2nd sample out of 3 (24000 → 16000).
    // Good enough for STT smoke tests; not suitable for production use.
    samples_24k
        .chunks(3)
        .flat_map(|c| c.iter().take(2).copied())
        .collect()
}

// response_01.wav - "The capital city of Kenya is Nairobi"

#[test]
fn transcribes_response_01() {
    let engine = build_engine();
    let audio = read_wav_24k(&fixture("response_01.wav"));
    let t = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] response_01: {t:?}");
    assert!(t.contains("capital"), "missing 'capital' in: {t:?}");
    assert!(t.contains("kenya"), "missing 'kenya' in: {t:?}");
    assert!(t.contains("nairobi"), "missing 'nairobi' in: {t:?}");
}

// response_02.wav - "Okay, I have set a reminder for you to drink water every two hours"

#[test]
fn transcribes_response_02() {
    let engine = build_engine();
    let audio = read_wav_24k(&fixture("response_02.wav"));
    let t = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] response_02: {t:?}");
    assert!(t.contains("reminder"), "missing 'reminder' in: {t:?}");
    assert!(t.contains("water"), "missing 'water' in: {t:?}");
    assert!(
        t.contains("hour") || t.contains("two"),
        "missing duration in: {t:?}"
    );
}

// response_03.wav - "Did you know that coral reefs are actually colonies of tiny animals
//                    called polyps that build incredibly complex structures?"

#[test]
fn transcribes_response_03() {
    let engine = build_engine();
    let audio = read_wav_24k(&fixture("response_03.wav"));
    let t = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] response_03: {t:?}");
    assert!(t.contains("coral"), "missing 'coral' in: {t:?}");
    assert!(
        t.contains("reef") || t.contains("reefs"),
        "missing 'reef' in: {t:?}"
    );
    assert!(
        t.contains("polyp") || t.contains("animal"),
        "missing 'polyp'/'animal' in: {t:?}"
    );
}

// response_04.wav - "The sun is setting at 6:30 pm currently"

#[test]
fn transcribes_response_04() {
    let engine = build_engine();
    let audio = read_wav_24k(&fixture("response_04.wav"));
    let t = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] response_04: {t:?}");
    assert!(t.contains("sun"), "missing 'sun' in: {t:?}");
    assert!(t.contains("setting"), "missing 'setting' in: {t:?}");
}

// response_05.wav - "Start with a structured schedule, create a dedicated workspace and
//                    minimize distractions like social media. Take short, regular breaks
//                    to recharge and re-focus on your tasks"

#[test]
fn transcribes_response_05() {
    let engine = build_engine();
    let audio = read_wav_24k(&fixture("response_05.wav"));
    let t = engine
        .transcribe(&audio)
        .expect("transcribe")
        .to_lowercase();
    println!("[STT] response_05: {t:?}");
    assert!(t.contains("schedule"), "missing 'schedule' in: {t:?}");
    assert!(t.contains("workspace"), "missing 'workspace' in: {t:?}");
    assert!(
        t.contains("break") || t.contains("breaks"),
        "missing 'breaks' in: {t:?}"
    );
    assert!(
        t.contains("task") || t.contains("tasks"),
        "missing 'tasks' in: {t:?}"
    );
}
