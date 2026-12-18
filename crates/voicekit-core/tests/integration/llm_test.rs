//! Real-model LLM tests. Run with:
//!   cargo test -p voicekit-core --features integration --test llm_test -- --nocapture
//!
//! Paths (override with env vars if your layout differs):
//!   VOICEKIT_REGISTRY    default: ../../models.toml   (relative to the crate)
//!   VOICEKIT_MODELS_DIR  default: ../../models

use std::path::PathBuf;

use tokio::sync::mpsc;
use voicekit_core::chat::Turn;
use voicekit_core::config::LlmConfig;
use voicekit_core::engines::llm::llamacpp::LlamaCppEngine;
use voicekit_core::engines::{LlmEngine, build_llm};
use voicekit_core::registry::ModelRegistry;

fn model_path(cfg: &LlmConfig) -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let registry_path = std::env::var("VOICEKIT_REGISTRY")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest.join("../../models.toml"));
    let models_dir = std::env::var("VOICEKIT_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest.join("../../models"));

    let registry = ModelRegistry::from_file(&registry_path).expect("registry");
    // The LLM entry is a single GGUF file, so resolve_file, not resolve_dir.
    registry
        .resolve_file(&cfg.model, &models_dir, "llm")
        .expect("gguf path")
}

fn engine_with(cfg: LlmConfig) -> Box<dyn LlmEngine> {
    let path = model_path(&cfg);
    build_llm(&cfg, &path).expect("build llm")
}

/// The concrete engine, for tests that look at how the cache was used.
fn concrete_engine(cfg: LlmConfig) -> LlamaCppEngine {
    let path = model_path(&cfg);
    LlamaCppEngine::new(&path, &cfg).expect("build llm")
}

const SYSTEM: &str = "You are a concise voice assistant.";

fn default_cfg() -> LlmConfig {
    LlmConfig {
        model: "gemma3-1b-q4".into(),
        system_prompt: "You are a concise voice assistant.".into(),
        context_size: 2048,
        max_new_tokens: 64,
        temperature: 0.0, // greedy: repeatable
        ..Default::default()
    }
}

fn run(engine: &dyn LlmEngine, system: &str, history: &[Turn]) -> String {
    let (tx, mut rx) = mpsc::channel::<String>(64);
    std::thread::scope(|s| {
        let h = s.spawn(|| engine.generate(system, history, tx));
        let mut out = String::new();
        while let Some(t) = rx.blocking_recv() {
            out.push_str(&t);
        }
        h.join().unwrap().expect("generate");
        out
    })
}

#[test]
fn replies_with_text_and_no_control_tokens() {
    let engine = engine_with(default_cfg());
    let out = run(
        &*engine,
        "You are a concise voice assistant.",
        &[Turn::user("Say hello.")],
    );
    assert!(!out.trim().is_empty(), "empty reply");
    for bad in ["<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"] {
        assert!(!out.contains(bad), "control token leaked: {out:?}");
    }
}

#[test]
fn greedy_decoding_is_repeatable() {
    let engine = engine_with(default_cfg());
    let h = [Turn::user("Name one primary colour.")];
    let a = run(&*engine, "Answer in one word.", &h);
    let b = run(&*engine, "Answer in one word.", &h);
    assert_eq!(a, b);
}

#[test]
fn rendered_prompt_has_exactly_one_system_text_and_no_system_role() {
    let engine = engine_with(default_cfg());
    let h = [
        Turn::user("Hi"),
        Turn::assistant("Hello."),
        Turn::user("Bye"),
    ];
    let text = engine.render_prompt("MARKER-SYSTEM", &h).expect("render");
    assert_eq!(text.matches("MARKER-SYSTEM").count(), 1, "{text}");
    assert!(!text.contains("<start_of_turn>system"), "{text}");
    assert!(
        !text.contains("User:") && !text.contains("Assistant:"),
        "{text}"
    );
    assert!(text.trim_end().ends_with("<start_of_turn>model"), "{text}");
}

#[test]
fn prompt_longer_than_n_batch_does_not_abort() {
    // 512 is the engine's n_batch. Before the chunked prefill this aborted
    // the whole process. Roughly 700 tokens of user text, context 2048.
    let engine = engine_with(default_cfg());
    let long = "The quick brown fox jumps over the lazy dog. ".repeat(80);
    let out = run(
        &*engine,
        "Reply with one short sentence.",
        &[Turn::user(long)],
    );
    assert!(!out.trim().is_empty());
}

#[test]
fn long_history_is_trimmed_not_rejected() {
    let mut cfg = default_cfg();
    cfg.context_size = 1024;
    let engine = engine_with(cfg);

    let mut h = Vec::new();
    for i in 0..60 {
        h.push(Turn::user(format!(
            "Question number {i}: tell me something about the number {i}."
        )));
        h.push(Turn::assistant(format!(
            "The number {i} is a number, and that is all I know about it."
        )));
    }
    h.push(Turn::user("What is two plus two?"));

    let text = engine.render_prompt("Be brief.", &h).expect("render");
    assert!(
        text.contains("What is two plus two?"),
        "latest turn must survive"
    );
    assert!(
        !text.contains("Question number 0:"),
        "oldest turn should be dropped"
    );

    let out = run(&*engine, "Be brief.", &h);
    assert!(!out.trim().is_empty());
}

#[test]
fn bos_is_not_duplicated() {
    let engine = engine_with(default_cfg());
    let text = engine.render_prompt("S", &[Turn::user("Hi")]).unwrap();
    assert!(
        text.matches("<bos>").count() <= 1,
        "rendered text carries more than one BOS: {text}"
    );
}

// thread settings

fn assert_sane_reply(out: &str) {
    assert!(!out.trim().is_empty(), "empty reply");
    for bad in ["<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"] {
        assert!(!out.contains(bad), "control token leaked: {out:?}");
    }
}

#[test]
fn replies_with_one_thread() {
    let cfg = LlmConfig {
        n_threads: 1,
        n_threads_batch: 1,
        ..default_cfg()
    };
    let engine = engine_with(cfg);
    let out = run(
        &*engine,
        "You are a concise voice assistant.",
        &[Turn::user("Say hello.")],
    );
    assert_sane_reply(&out);
}

#[test]
fn replies_with_several_threads() {
    let cfg = LlmConfig {
        n_threads: 2,
        n_threads_batch: 4,
        ..default_cfg()
    };
    let engine = engine_with(cfg);
    let out = run(
        &*engine,
        "You are a concise voice assistant.",
        &[Turn::user("Say hello.")],
    );
    assert_sane_reply(&out);
}

// Sampling with a fixed seed must give the same text on a repeat run. The cache
// is emptied between the two runs so that both read the prompt the same way.
// With reuse, the second run would read only the last prompt token on its own,
// which can differ from reading it inside the full prompt in the last decimal
// places, and sampling can turn such a difference into a different word.
#[test]
fn same_seed_gives_same_text_when_sampling() {
    let cfg = LlmConfig {
        temperature: 0.8,
        seed: 42,
        ..default_cfg()
    };
    let engine = concrete_engine(cfg);
    let h = [Turn::user("Describe a rainy afternoon in one sentence.")];
    let a = run(&engine, SYSTEM, &h);
    engine.forget_cache().unwrap();
    let b = run(&engine, SYSTEM, &h);
    assert_eq!(a, b);
}

// A repeat of the identical prompt with the cache kept must still give a good
// reply. Whether it is word for word the same as the first is printed, not
// required, for the reason given above.
#[test]
fn repeating_a_prompt_with_the_cache_kept_gives_a_good_reply() {
    let cfg = LlmConfig {
        temperature: 0.8,
        seed: 42,
        ..default_cfg()
    };
    let engine = concrete_engine(cfg);
    let h = [Turn::user("Describe a rainy afternoon in one sentence.")];
    let a = run(&engine, SYSTEM, &h);
    let b = run(&engine, SYSTEM, &h);
    println!("[cache] repeat identical to first run: {}", a == b);
    println!("[cache] first : {a:?}");
    println!("[cache] repeat: {b:?}");
    assert_sane_reply(&b);
    let stats = engine.last_turn_stats();
    assert_eq!(stats.reused_tokens, stats.prompt_tokens - 1, "{stats:?}");
}

// prompt reuse

/// One turn of a growing chat: adds the user message, runs it, adds the reply.
fn chat_turn(engine: &LlamaCppEngine, history: &mut Vec<Turn>, user: &str) -> String {
    history.push(Turn::user(user));
    let out = run(engine, SYSTEM, history);
    history.push(Turn::assistant(out.clone()));
    out
}

#[test]
fn second_turn_reuses_the_start_of_the_prompt() {
    let engine = concrete_engine(default_cfg());
    let mut h = Vec::new();

    chat_turn(&engine, &mut h, "Name one primary colour.");
    let first = engine.last_turn_stats();
    assert_eq!(
        first.reused_tokens, 0,
        "the first turn has nothing to reuse"
    );

    chat_turn(&engine, &mut h, "And another one?");
    let second = engine.last_turn_stats();
    println!("[cache] turn 1: {first:?}");
    println!("[cache] turn 2: {second:?}");

    assert!(
        second.reused_tokens > 0,
        "nothing was reused. If this machine's llama.cpp refuses to roll the cache back, \
         every turn reads its whole prompt: {second:?}"
    );
    assert!(
        second.reused_tokens * 2 >= second.prompt_tokens,
        "less than half of the prompt was reused: {second:?}"
    );
}

#[test]
fn reuse_gives_the_same_replies_as_reading_everything() {
    // Greedy decoding, so the same prompt must give the same words.
    let engine = concrete_engine(default_cfg());
    let questions = [
        "Name one primary colour.",
        "Name another one.",
        "Name a third one.",
    ];

    let mut history = Vec::new();
    let mut with_reuse = Vec::new();
    for q in questions {
        with_reuse.push(chat_turn(&engine, &mut history, q));
    }

    // Same conversation, but the cache is emptied before every turn.
    let mut history = Vec::new();
    let mut without = Vec::new();
    for (q, reply) in questions.iter().zip(&with_reuse) {
        engine.forget_cache().unwrap();
        history.push(Turn::user(*q));
        without.push(run(&engine, SYSTEM, &history));
        history.push(Turn::assistant(reply.clone()));
    }

    assert_eq!(with_reuse, without);
}

#[test]
fn forgetting_the_cache_makes_the_next_turn_read_everything() {
    let engine = concrete_engine(default_cfg());
    let mut h = Vec::new();
    chat_turn(&engine, &mut h, "Name one primary colour.");
    chat_turn(&engine, &mut h, "And another one?");

    engine.forget_cache().unwrap();
    let out = chat_turn(&engine, &mut h, "And a third one?");

    assert_sane_reply(&out);
    assert_eq!(engine.last_turn_stats().reused_tokens, 0);
}

#[test]
fn alternating_conversations_still_get_good_replies() {
    // Each turn finds the other conversation's text in the cache, so only the
    // shared start can be kept. Replies must be unaffected.
    let engine = concrete_engine(default_cfg());
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..2 {
        let ra = chat_turn(&engine, &mut a, "Name one primary colour.");
        let rb = chat_turn(&engine, &mut b, "Name one planet.");
        assert_sane_reply(&ra);
        assert_sane_reply(&rb);
    }
}

#[test]
fn reuse_still_works_after_a_long_reply() {
    let cfg = LlmConfig {
        max_new_tokens: 200,
        ..default_cfg()
    };
    let engine = concrete_engine(cfg);
    let mut h = Vec::new();

    chat_turn(
        &engine,
        &mut h,
        "Count from one to one hundred in words, separated by commas.",
    );
    let out = chat_turn(&engine, &mut h, "What number did you stop at?");
    let stats = engine.last_turn_stats();
    println!("[cache] after a long reply: {stats:?}");

    assert_sane_reply(&out);
    assert!(
        stats.reused_tokens > 0,
        "nothing was reused after a long reply: {stats:?}"
    );
}

// warm-up of the prompt cache

#[test]
fn warming_up_lets_the_first_turn_reuse_the_system_prompt() {
    let engine = concrete_engine(default_cfg());
    engine.prime(SYSTEM).expect("prime");

    let mut h = Vec::new();
    let out = chat_turn(&engine, &mut h, "Name one primary colour.");
    let stats = engine.last_turn_stats();
    println!("[cache] first turn after warm-up: {stats:?}");

    assert_sane_reply(&out);
    assert!(
        stats.reused_tokens > 0,
        "the warm-up was not reused: {stats:?}"
    );
    assert!(stats.reused_tokens < stats.prompt_tokens, "{stats:?}");
}

#[test]
fn without_warming_up_the_first_turn_reads_everything() {
    let engine = concrete_engine(default_cfg());
    let mut h = Vec::new();
    chat_turn(&engine, &mut h, "Name one primary colour.");
    assert_eq!(engine.last_turn_stats().reused_tokens, 0);
}

#[test]
fn warming_up_does_not_change_the_reply() {
    // Greedy decoding, short answer: the warm-up must not alter what is said.
    let engine = concrete_engine(default_cfg());
    let h = [Turn::user("Name one primary colour.")];

    engine.prime(SYSTEM).expect("prime");
    let warmed = run(&engine, SYSTEM, &h);

    engine.forget_cache().unwrap();
    let cold = run(&engine, SYSTEM, &h);

    assert_eq!(warmed, cold);
}

#[test]
fn a_different_system_prompt_after_warming_up_still_works() {
    // A client may override the system prompt; the warm-up then only helps
    // with the shared start, and the reply must be unaffected.
    let engine = concrete_engine(default_cfg());
    engine.prime(SYSTEM).expect("prime");

    let h = [Turn::user("Name one primary colour.")];
    let out = run(&engine, "Answer in one word only.", &h);
    assert_sane_reply(&out);
}

#[test]
fn build_llm_warms_up_with_the_configured_system_prompt() {
    // Built the way the server builds it, the first turn already benefits.
    // The engine is boxed here, so the check is that building and a first
    // turn both succeed with the warm-up in place.
    let engine = engine_with(default_cfg());
    let out = run(&*engine, SYSTEM, &[Turn::user("Say hello.")]);
    assert_sane_reply(&out);
}
