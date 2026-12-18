// llm thread settings - unit tests, no model needed.
//
// Checks that both thread keys are required in the toml, that bad values are
// refused, and that the configured numbers really reach the llama.cpp context
// settings.

use voicekit_core::config::LlmConfig;
use voicekit_core::engines::llm::llamacpp::context_params;

fn toml_with(extra: &str) -> String {
    format!(
        r#"
        provider = "llamacpp"
        model = "m"
        system_prompt = "s"
        context_size = 2048
        temperature = 0.8
        top_k = 40
        top_p = 0.95
        seed = 42
        max_new_tokens = 256
        first_chunk_min_chars = 30
        {extra}
        "#
    )
}

fn cfg_with_threads(n_threads: i32, n_threads_batch: i32) -> LlmConfig {
    LlmConfig {
        n_threads,
        n_threads_batch,
        ..Default::default()
    }
}

// the toml keys

#[test]
fn thread_keys_are_read_from_toml() {
    let raw = toml_with("n_threads = 3\nn_threads_batch = 6");
    let cfg: LlmConfig = toml::from_str(&raw).unwrap();
    assert_eq!(cfg.n_threads, 3);
    assert_eq!(cfg.n_threads_batch, 6);
}

#[test]
fn n_threads_is_required() {
    let raw = toml_with("n_threads_batch = 4");
    let err = toml::from_str::<LlmConfig>(&raw).unwrap_err().to_string();
    assert!(err.contains("n_threads"), "{err}");
}

#[test]
fn n_threads_batch_is_required() {
    let raw = toml_with("n_threads = 2");
    let err = toml::from_str::<LlmConfig>(&raw).unwrap_err().to_string();
    assert!(err.contains("n_threads_batch"), "{err}");
}

// the values reach the llama.cpp settings

#[test]
fn context_params_carries_both_thread_counts() {
    let params = context_params(&cfg_with_threads(3, 5)).unwrap();
    assert_eq!(params.n_threads(), 3);
    assert_eq!(params.n_threads_batch(), 5);
}

#[test]
fn the_two_counts_are_independent() {
    let a = context_params(&cfg_with_threads(1, 8)).unwrap();
    assert_eq!((a.n_threads(), a.n_threads_batch()), (1, 8));
    let b = context_params(&cfg_with_threads(8, 1)).unwrap();
    assert_eq!((b.n_threads(), b.n_threads_batch()), (8, 1));
}

#[test]
fn default_config_gives_valid_settings() {
    assert!(context_params(&LlmConfig::default()).is_ok());
}

// bad values

#[test]
fn zero_n_threads_is_rejected() {
    let err = context_params(&cfg_with_threads(0, 4))
        .unwrap_err()
        .to_string();
    assert!(err.contains("n_threads"), "{err}");
    assert!(err.contains("at least 1"), "{err}");
}

#[test]
fn negative_n_threads_is_rejected() {
    assert!(context_params(&cfg_with_threads(-1, 4)).is_err());
}

#[test]
fn zero_n_threads_batch_is_rejected() {
    let err = context_params(&cfg_with_threads(2, 0))
        .unwrap_err()
        .to_string();
    assert!(err.contains("n_threads_batch"), "{err}");
}

#[test]
fn negative_n_threads_batch_is_rejected() {
    assert!(context_params(&cfg_with_threads(2, -3)).is_err());
}

// the window and batch settings still come through

#[test]
fn window_and_batch_settings_are_kept() {
    let cfg = LlmConfig {
        context_size: 4096,
        ..Default::default()
    };
    let params = context_params(&cfg).unwrap();
    assert_eq!(params.n_ctx().map(|n| n.get()), Some(4096));
    assert_eq!(params.n_batch(), 512);
}

#[test]
fn small_window_is_raised_to_the_minimum() {
    let cfg = LlmConfig {
        context_size: 100,
        ..Default::default()
    };
    let params = context_params(&cfg).unwrap();
    assert_eq!(params.n_ctx().map(|n| n.get()), Some(512));
    assert_eq!(params.n_batch(), 512);
}
