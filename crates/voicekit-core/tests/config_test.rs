// config parsing - unit tests, no model needed.

use voicekit_core::config::{Config, LlmConfig};
use voicekit_core::registry::ModelRegistry;

#[test]
fn parses_fixture_config() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/config.toml");
    let cfg = Config::from_file(path).expect("config should parse");
    assert_eq!(cfg.stt.provider, "moonshine");
    assert_eq!(cfg.stt.model, "moonshine-tiny");
    assert_eq!(cfg.llm.provider, "llamacpp");
    assert_eq!(cfg.llm.model, "gemma3-1b-q4");
    assert_eq!(cfg.tts.provider, "paradee");
    assert_eq!(cfg.tts.model, "paradee-int8");
    assert_eq!(cfg.server.port, 8080);
}

#[test]
fn llm_sampling_fields_are_read_from_toml() {
    let raw = r#"
        provider = "llamacpp"
        model = "m"
        system_prompt = "s"
        context_size = 4096
        n_threads = 2
        n_threads_batch = 4
        temperature = 0.3
        top_k = 64
        top_p = 0.9
        seed = 7
        max_new_tokens = 128
        first_chunk_min_chars = 30
        max_history_tokens = 900
    "#;
    let cfg: LlmConfig = toml::from_str(raw).unwrap();
    assert_eq!(cfg.temperature, 0.3);
    assert_eq!(cfg.top_k, 64);
    assert_eq!(cfg.top_p, 0.9);
    assert_eq!(cfg.seed, 7);
    assert_eq!(cfg.max_new_tokens, 128);
    assert_eq!(cfg.max_history_tokens, Some(900));
    assert_eq!(cfg.first_chunk_min_chars, 30);
}

#[test]
fn missing_sampling_key_is_an_error() {
    let raw = r#"
        provider = "llamacpp"
        model = "m"
        system_prompt = "s"
        context_size = 4096
    "#;
    assert!(toml::from_str::<LlmConfig>(raw).is_err());
}

#[test]
fn first_chunk_min_chars_is_required() {
    let raw = r#"
        provider = "llamacpp"
        model = "m"
        system_prompt = "s"
        context_size = 4096
        n_threads = 2
        n_threads_batch = 4
        temperature = 0.3
        top_k = 64
        top_p = 0.9
        seed = 7
        max_new_tokens = 128
    "#;
    let err = toml::from_str::<LlmConfig>(raw).unwrap_err().to_string();
    assert!(err.contains("first_chunk_min_chars"), "{err}");
}

#[test]
fn first_chunk_min_chars_can_be_zero() {
    let raw = r#"
        provider = "llamacpp"
        model = "m"
        system_prompt = "s"
        context_size = 4096
        n_threads = 2
        n_threads_batch = 4
        temperature = 0.3
        top_k = 64
        top_p = 0.9
        seed = 7
        max_new_tokens = 128
        first_chunk_min_chars = 0
    "#;
    let cfg: LlmConfig = toml::from_str(raw).unwrap();
    assert_eq!(cfg.first_chunk_min_chars, 0);
}

// ---- the toml files the project ships -------------------------------------
//
// Every key is required, so a key added to the code but missing from a shipped
// file stops that file loading. These tests catch that the day it happens.
// Paths are relative to the repository root, two levels above this crate.

fn repo_file(name: &str) -> String {
    format!("{}/../../{name}", env!("CARGO_MANIFEST_DIR"))
}

fn fixture_file() -> String {
    format!("{}/fixtures/config.toml", env!("CARGO_MANIFEST_DIR"))
}

/// The configs that exist in a fresh checkout. `config.local.toml` is each
/// developer's own copy and is not committed, so it is included only if present.
fn shipped_configs() -> Vec<(String, String)> {
    let mut out = vec![
        ("fixtures/config.toml".to_string(), fixture_file()),
        (
            "config.template.toml".to_string(),
            repo_file("config.template.toml"),
        ),
    ];
    let local = repo_file("config.local.toml");
    if std::path::Path::new(&local).exists() {
        out.push(("config.local.toml".to_string(), local));
    }
    out
}

fn registry() -> ModelRegistry {
    ModelRegistry::from_file(repo_file("models.toml")).expect("models.toml should parse")
}

#[test]
fn every_shipped_config_loads() {
    for (name, path) in shipped_configs() {
        if let Err(e) = Config::from_file(&path) {
            panic!("{name} does not load with the current code: {e:#}");
        }
    }
}

#[test]
fn the_operator_template_denies_client_overrides() {
    // Operators get the restrictive defaults; they open them up on purpose.
    let cfg = Config::from_file(repo_file("config.template.toml")).expect("template");
    assert!(!cfg.session_policy.allow_system_prompt_override);
    assert!(!cfg.session_policy.allow_voice_override);
    assert!(!cfg.session_policy.allow_vad_override);
}

#[test]
fn every_shipped_config_names_models_that_exist_in_the_registry() {
    let reg = registry();
    for (name, path) in shipped_configs() {
        let cfg = Config::from_file(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        reg.check_config_models(&cfg)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    }
}

#[test]
fn an_unknown_model_key_is_reported_with_the_names_that_exist() {
    let reg = registry();
    let mut cfg = Config::from_file(repo_file("config.template.toml")).unwrap();
    cfg.stt.model = "does-not-exist".to_string();

    let err = reg.check_config_models(&cfg).unwrap_err().to_string();
    assert!(err.contains("[stt]"), "{err}");
    assert!(err.contains("does-not-exist"), "{err}");
    assert!(err.contains("Known models:"), "{err}");
    assert!(err.contains("gemma3-1b-q4"), "{err}");
    assert!(!err.contains("[llm]"), "a correct key was reported: {err}");
}

#[test]
fn every_wrong_model_key_is_reported_not_just_the_first() {
    let reg = registry();
    let mut cfg = Config::from_file(repo_file("config.template.toml")).unwrap();
    cfg.vad.model = "no-vad".to_string();
    cfg.tts.model = "no-tts".to_string();

    let err = reg.check_config_models(&cfg).unwrap_err().to_string();
    assert!(err.contains("[vad]") && err.contains("no-vad"), "{err}");
    assert!(err.contains("[tts]") && err.contains("no-tts"), "{err}");
}

#[test]
fn every_registry_file_has_a_checksum() {
    for (key, entry) in &registry().models {
        for file in &entry.files {
            assert!(
                entry.sha256.contains_key(file),
                "models.toml: '{key}' lists {file} but has no sha256 for it"
            );
        }
    }
}

#[test]
fn the_registry_lists_the_files_each_engine_opens() {
    // These names are the ones the engines open (moonshine.rs, paradee.rs and
    // the single-file LLM and VAD models). If the registry lists others, the
    // download would not give the engine what it needs.
    let reg = registry();
    let files = |key: &str| -> Vec<String> {
        reg.models
            .get(key)
            .unwrap_or_else(|| panic!("'{key}' missing from models.toml"))
            .files
            .clone()
    };

    for key in ["moonshine-tiny", "moonshine-small"] {
        let f = files(key);
        for needed in [
            "onnx/encoder_model_quantized.onnx",
            "onnx/decoder_model_merged_quantized.onnx",
            "tokenizer.json",
        ] {
            assert!(
                f.iter().any(|x| x == needed),
                "{key} does not list {needed}"
            );
        }
    }

    let paradee = files("paradee-int8");
    for needed in ["onnx/paradee_int8.onnx", "config.json"] {
        assert!(
            paradee.iter().any(|x| x == needed),
            "paradee-int8 does not list {needed}"
        );
    }

    // LLM and VAD load the FIRST listed file, so its name matters.
    assert!(files("silero-vad")[0].ends_with(".onnx"));
    assert!(files("gemma3-1b-q4")[0].ends_with(".gguf"));
}

#[test]
fn a_config_with_the_old_model_path_key_is_rejected() {
    // The shape of the stale configs: a file path where a registry key belongs.
    let raw = r#"
        provider = "llamacpp"
        model_path = "models/llm/gemma-3-1b-it-Q4_K_M.gguf"
        system_prompt = "s"
        context_size = 2048
        n_threads = 2
        n_threads_batch = 4
        temperature = 0.8
        top_k = 40
        top_p = 0.95
        seed = 42
        max_new_tokens = 256
        first_chunk_min_chars = 30
    "#;
    let err = toml::from_str::<LlmConfig>(raw).unwrap_err().to_string();
    assert!(err.contains("model"), "{err}");
}
