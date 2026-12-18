//! `voicekit-server --check-config`, the check the config-init container runs
//! on an operator's existing config. These tests run the real binary against
//! the config template and model registry that ship in the repository.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

fn template() -> String {
    std::fs::read_to_string(repo_file("config.template.toml")).expect("config.template.toml")
}

/// A fresh empty directory for one test.
fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "voicekit_check_config_{}_{test}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_check(config: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_voicekit-server"))
        .arg("--check-config")
        .arg("--config")
        .arg(config)
        .arg("--registry")
        .arg(repo_file("models.toml"))
        .output()
        .expect("the server binary should start")
}

/// Write `text` as a config in a fresh directory, run the check, clean up.
/// Returns (success, stdout, stderr).
fn check_text(test: &str, text: &str) -> (bool, String, String) {
    let dir = scratch(test);
    let path = dir.join("config.toml");
    std::fs::write(&path, text).unwrap();
    let out = run_check(&path);
    let _ = std::fs::remove_dir_all(&dir);
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_shipped_template_passes() {
    // No models are downloaded in the test environment: the check must not
    // look for model files.
    let (ok, stdout, stderr) = check_text("template", &template());
    assert!(ok, "template rejected: {stderr}");
    assert!(stdout.contains("config ok"), "{stdout}");
}

#[test]
fn a_config_missing_a_required_setting_fails_and_names_it() {
    let without: String = template()
        .lines()
        .filter(|line| !line.trim_start().starts_with("first_chunk_min_chars"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(without, template(), "the template has no such line");

    let (ok, _, stderr) = check_text("missing_key", &without);
    assert!(!ok, "an incomplete config was accepted");
    assert!(stderr.contains("first_chunk_min_chars"), "{stderr}");
    assert!(stderr.contains("missing field"), "{stderr}");
}

#[test]
fn a_config_with_the_old_model_path_setting_fails() {
    let old = template().replace("model = \"gemma3-1b-q4\"", "model_path = \"/models/llm\"");
    assert_ne!(old, template(), "the template has no such line");

    let (ok, _, stderr) = check_text("old_key", &old);
    assert!(!ok, "a config with model_path was accepted");
    assert!(stderr.contains("missing field"), "{stderr}");
}

#[test]
fn a_model_name_that_is_not_in_the_registry_fails_and_names_it() {
    let wrong = template().replace("moonshine-small", "moonshine-huge");
    assert_ne!(
        wrong,
        template(),
        "the template does not name moonshine-small"
    );

    let (ok, _, stderr) = check_text("unknown_model", &wrong);
    assert!(!ok, "an unknown model name was accepted");
    assert!(stderr.contains("[stt]"), "{stderr}");
    assert!(stderr.contains("moonshine-huge"), "{stderr}");
}

#[test]
fn text_that_is_not_toml_fails() {
    let (ok, _, stderr) = check_text("not_toml", "this is [not toml");
    assert!(!ok);
    assert!(stderr.contains("loading config"), "{stderr}");
}

#[test]
fn a_missing_config_file_fails() {
    let dir = scratch("missing_file");
    let out = run_check(&dir.join("nope.toml"));
    let _ = std::fs::remove_dir_all(&dir);

    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("loading config"), "{stderr}");
}
