use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result};
use misaki_rs::{G2P, Language};
use ort::session::Session;
use ort::value::{DynValue, Value};
use tracing::{debug, warn};

use crate::config::TtsConfig;
use crate::engines::TtsEngine;

// 0 = BOS/EOS pad token; model accepts at most 512 tokens.
const PAD_ID: i64 = 0;
const MAX_LEN: usize = 512;

/// Most phonemes one model call can take: the token limit minus the two pads.
pub const MAX_PHONEMES: usize = MAX_LEN - 2;

/// Phoneme characters that end a clause or sentence. A long text is cut after
/// one of these when there is one in the second half of the piece.
const BREAK_MARKS: [char; 6] = ['.', '!', '?', ';', ':', ','];

pub struct ParadeeEngine {
    session: Mutex<Session>,
    g2p: Mutex<G2P>,
    // phoneme char to integer ID, loaded from config.json at construction.
    vocab: HashMap<char, i64>,
}

unsafe impl Send for ParadeeEngine {}
unsafe impl Sync for ParadeeEngine {}

/// Lock a mutex, recovering from poisoning. A panic in one request must not
/// make every later request panic as well; neither the session nor the G2P
/// keeps state between calls, so the data behind a poisoned lock is usable.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl ParadeeEngine {
    pub fn new(model_path: &Path, cfg: &TtsConfig) -> Result<Self> {
        let onnx_path = model_path.join("onnx/paradee_int8.onnx");
        let cfg_path = model_path.join("config.json");

        anyhow::ensure!(
            onnx_path.exists(),
            "Paradee ONNX not found: {}",
            onnx_path.display()
        );
        anyhow::ensure!(
            cfg_path.exists(),
            "config.json not found: {}",
            cfg_path.display()
        );

        // cfg is retained for future per-instance tuning (sample_rate etc.);
        // currently only voice is used at synthesis time, passed per call.
        let _ = cfg;

        let env = crate::engines::ort_env().context("ort init")?;
        let session = Session::builder(env)
            .context("session builder")?
            .commit_from_file(&onnx_path)
            .with_context(|| format!("loading {}", onnx_path.display()))?;

        let vocab = load_vocab(&cfg_path)?;

        Ok(Self {
            session: Mutex::new(session),
            g2p: Mutex::new(G2P::new(Language::EnglishUS)),
            vocab,
        })
    }

    /// Run the model once on a piece of phonemes that fits its token limit.
    fn run_piece(&self, phonemes: &str, voice_id: i64) -> Result<Vec<f32>> {
        let ids = text_to_ids(phonemes, &self.vocab);

        let t = ids.len();
        let inputs: Vec<(String, DynValue)> = vec![
            (
                "input_ids".to_string(),
                Value::from_array(([1_usize, t], ids))
                    .context("input_ids")?
                    .into(),
            ),
            (
                "speed".to_string(),
                Value::from_array(([1_usize], vec![1.0_f32]))
                    .context("speed")?
                    .into(),
            ),
            (
                "voice".to_string(),
                Value::from_array(([1_usize], vec![voice_id]))
                    .context("voice")?
                    .into(),
            ),
        ];

        let mut sess = lock(&self.session);
        let outputs = sess.run(inputs).context("paradee run")?;

        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("waveform output")?;

        Ok(data.to_vec())
    }
}

impl TtsEngine for ParadeeEngine {
    fn synthesize(&self, text: &str, voice: &str) -> Result<Vec<f32>> {
        let voice_id: i64 = match voice {
            "af_heart" => 0,
            "bf_isabella" => 1,
            "am_puck" => 2,
            "bm_fable" => 3,
            other => anyhow::bail!("unknown Paradee voice: {other}"),
        };

        let phonemes = {
            let g2p = lock(&self.g2p);
            let (ph, _) = g2p.g2p(text).context("g2p")?;
            ph
        };

        // A phoneme the model does not know is skipped when building the ids,
        // so that part of the text would not be spoken. Say so in the log.
        let dropped = dropped_chars(&phonemes, &self.vocab);
        if !dropped.is_empty() {
            warn!(
                text = %text,
                dropped = ?dropped,
                "phonemes missing from the Paradee vocabulary were skipped"
            );
        }

        // The model takes at most MAX_PHONEMES at once. Longer text is spoken
        // in pieces instead of having its end cut off.
        let pieces = split_phonemes(&phonemes, &self.vocab, MAX_PHONEMES);
        anyhow::ensure!(!pieces.is_empty(), "phoneme sequence empty for: {text:?}");
        if pieces.len() > 1 {
            debug!(pieces = pieces.len(), "long text split for synthesis");
        }

        let mut audio = Vec::new();
        for piece in &pieces {
            audio.extend(self.run_piece(piece, voice_id)?);
        }
        Ok(audio)
    }
}

// Helpers

/// Parse config.json and extract the "vocab" map: phoneme char to token ID.
pub fn load_vocab(path: &Path) -> Result<HashMap<char, i64>> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw).context("parsing config.json")?;

    let obj = val["vocab"]
        .as_object()
        .context("config.json: 'vocab' is not an object")?;

    let vocab = obj
        .iter()
        .filter_map(|(k, v)| {
            // Each key is a single phoneme symbol (one Unicode char).
            let ch = k.chars().next()?;
            let id = v.as_i64()?;
            Some((ch, id))
        })
        .collect();

    Ok(vocab)
}

/// Convert a phoneme string to padded token IDs.
/// Unknown chars are silently skipped. Result is capped at MAX_LEN.
pub fn text_to_ids(phonemes: &str, vocab: &HashMap<char, i64>) -> Vec<i64> {
    let mut ids: Vec<i64> = std::iter::once(PAD_ID)
        .chain(phonemes.chars().filter_map(|c| vocab.get(&c).copied()))
        .chain(std::iter::once(PAD_ID))
        .collect();

    if ids.len() > MAX_LEN {
        ids.truncate(MAX_LEN - 1);
        ids.push(PAD_ID);
    }
    ids
}

/// The characters of `phonemes` that the model does not know, each once, in
/// the order they first appear. `text_to_ids` skips these, so each one is a
/// sound that is not spoken.
pub fn dropped_chars(phonemes: &str, vocab: &HashMap<char, i64>) -> Vec<char> {
    let mut seen = Vec::new();
    for c in phonemes.chars() {
        if !vocab.contains_key(&c) && !seen.contains(&c) {
            seen.push(c);
        }
    }
    seen
}

/// Cut a phoneme string into pieces of at most `max` known phonemes each, so
/// that every piece fits one model call.
///
/// Text that already fits is returned as it is, unchanged. Longer text is cut
/// where a pause is natural: after a comma, full stop or similar mark followed
/// by a space, when that mark falls in the second half of the piece; otherwise
/// at the last space (or right away when a space comes exactly at the limit); and only when there is no space at all in the middle of
/// a word. Characters the model does not know do not count toward the limit.
/// Pieces are trimmed, and pieces with nothing to say are left out.
pub fn split_phonemes(phonemes: &str, vocab: &HashMap<char, i64>, max: usize) -> Vec<String> {
    let max = max.max(1);
    let known = |c: &char| vocab.contains_key(c);

    if phonemes.chars().filter(|c| known(c)).count() <= max {
        return if phonemes.trim().is_empty() {
            Vec::new()
        } else {
            vec![phonemes.to_string()]
        };
    }

    let mut pieces: Vec<String> = Vec::new();
    let mut current: Vec<char> = Vec::new();
    let mut count = 0usize;

    for c in phonemes.chars() {
        // A full piece followed by a space is already cut at a word boundary.
        if count == max && c == ' ' {
            push_piece(&mut pieces, &current, vocab);
            current.clear();
            count = 0;
            continue;
        }
        if count == max && known(&c) {
            let cut = cut_point(&current);
            let tail = current.split_off(cut.keep);
            push_piece(&mut pieces, &current, vocab);
            current = tail.into_iter().skip(cut.skip).collect();
            count = current.iter().filter(|c| known(c)).count();
        }
        current.push(c);
        if known(&c) {
            count += 1;
        }
    }
    push_piece(&mut pieces, &current, vocab);
    pieces
}

/// Where to cut a full piece: keep `keep` characters in the head, and drop
/// `skip` characters (the space) from the front of the rest.
struct Cut {
    keep: usize,
    skip: usize,
}

fn cut_point(piece: &[char]) -> Cut {
    let is_space = |i: usize| piece[i] == ' ' && i > 0;

    // The last mark-then-space in the second half of the piece.
    let half = piece.len() / 2;
    if let Some(i) = (half..piece.len())
        .rev()
        .find(|&i| is_space(i) && BREAK_MARKS.contains(&piece[i - 1]))
    {
        return Cut { keep: i, skip: 1 };
    }
    // Otherwise the last space.
    if let Some(i) = (0..piece.len()).rev().find(|&i| is_space(i)) {
        return Cut { keep: i, skip: 1 };
    }
    // No space: cut the word.
    Cut {
        keep: piece.len(),
        skip: 0,
    }
}

fn push_piece(pieces: &mut Vec<String>, chars: &[char], vocab: &HashMap<char, i64>) {
    let text: String = chars.iter().collect();
    let text = text.trim();
    if !text.is_empty() && text.chars().any(|c| vocab.contains_key(&c)) {
        pieces.push(text.to_string());
    }
}
