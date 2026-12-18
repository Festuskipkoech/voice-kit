use crate::config::Config;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub repo: String,
    #[serde(default)]
    pub url: String,
    pub path: String,
    pub files: Vec<String>,
    #[serde(default)]
    pub sha256: HashMap<String, String>,
}

impl ModelEntry {
    /// Absolute path to this model's directory given the models root (e.g. /models).
    pub fn abs_path(&self, models_root: &Path) -> PathBuf {
        models_root.join(&self.path)
    }
}

#[derive(Debug, Deserialize)]
pub struct ModelRegistry {
    pub models: HashMap<String, ModelEntry>,
}

impl ModelRegistry {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("reading registry {:?}", path.as_ref()))?;
        toml::from_str(&raw).context("parsing models.toml")
    }

    /// Check that every model key in `config` names an entry in this registry.
    ///
    /// Only the names are checked, not the files on disk: this runs before the
    /// models have been downloaded. Every wrong key is reported, not just the
    /// first, together with the names that do exist.
    pub fn check_config_models(&self, config: &Config) -> Result<()> {
        let wanted = [
            ("vad", &config.vad.model),
            ("stt", &config.stt.model),
            ("llm", &config.llm.model),
            ("tts", &config.tts.model),
        ];

        let problems: Vec<String> = wanted
            .iter()
            .filter(|(_, key)| !self.models.contains_key(key.as_str()))
            .map(|(label, key)| format!("[{label}] model = \"{key}\" is not in the model registry"))
            .collect();

        if problems.is_empty() {
            return Ok(());
        }

        let mut known: Vec<&str> = self.models.keys().map(String::as_str).collect();
        known.sort_unstable();
        anyhow::bail!(
            "{}\nKnown models: {}",
            problems.join("\n"),
            known.join(", ")
        );
    }

    /// Resolve the absolute model directory for a named registry entry.
    pub fn resolve(&self, key: &str, models_root: &Path) -> Result<PathBuf> {
        self.models
            .get(key)
            .map(|e| e.abs_path(models_root))
            .ok_or_else(|| anyhow::anyhow!("model '{}' not found in registry", key))
    }

    /// Resolve a model directory and check it exists.
    /// For engines that discover their own files inside it (STT, TTS).
    pub fn resolve_dir(&self, key: &str, models_root: &Path, label: &str) -> Result<PathBuf> {
        let path = self
            .resolve(key, models_root)
            .with_context(|| format!("resolving {label} model '{key}' in registry"))?;
        anyhow::ensure!(
            path.exists(),
            "{label} model directory not found: {}\n\
             Check that '{key}' is correct in config.toml and models have been downloaded.",
            path.display()
        );
        Ok(path)
    }

    /// Resolve a single model file and check it exists: `dir.join(files[0])`.
    /// For engines with one primary binary (LLM, VAD).
    pub fn resolve_file(&self, key: &str, models_root: &Path, label: &str) -> Result<PathBuf> {
        let entry: &ModelEntry = self
            .models
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("{label} model '{key}' not found in registry"))?;

        let file = entry.files.first().ok_or_else(|| {
            anyhow::anyhow!("{label} model '{key}' has no files listed in registry")
        })?;

        let path = entry.abs_path(models_root).join(file);
        anyhow::ensure!(
            path.exists(),
            "{label} model file not found: {}\n\
             Check that '{key}' is correct in config.toml and models have been downloaded.",
            path.display()
        );
        Ok(path)
    }
}
