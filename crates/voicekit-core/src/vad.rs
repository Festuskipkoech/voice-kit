use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result};
use ort::session::Session;

pub const CHUNK_SAMPLES: usize = 512;
pub const SAMPLE_RATE: i64 = 16000;

/// Silero v5 wants the last 64 samples of the previous chunk in front of every
/// 512-sample frame, so the model input is 576 samples long.
pub const CONTEXT_SAMPLES: usize = 64;

/// Quiet chunks kept before the first speech chunk, so the start of the first
/// word is not cut off (10 chunks = 320 ms).
///
/// The detector only fires once the speech probability reaches the threshold,
/// and a soft word start such as "What" or "Hello" stays below it for a moment,
/// especially in a quiet voice. A short ring (the old 3 chunks, 96 ms) lost the
/// whole first word. Speech recognisers cope easily with a little extra quiet
/// audio, but not with a missing first word.
pub const PRE_ROLL_CHUNKS: usize = 10;

/// Silence kept after the last speech chunk, so the end of the last word is not
/// cut off (3 chunks = 96 ms).
pub const TAIL_PAD_CHUNKS: usize = 3;

/// An utterance needs at least this many chunks scoring at or above the
/// threshold (4 chunks = 128 ms). Shorter bursts such as clicks, coughs or a
/// speaker echo are dropped instead of being sent to STT.
pub const MIN_SPEECH_CHUNKS: usize = 4;

/// A hard cap of 30 s per utterance, so noise that never drops below the
/// threshold cannot grow the buffer without limit.
pub const MAX_UTTERANCE_CHUNKS: usize = 30 * 16_000 / CHUNK_SAMPLES;

/// Pluggable VAD interface. Each session owns one `Box<dyn VadEngine>` -
/// `Sync` is not required, only `Send` for use inside `tokio::spawn`.
pub trait VadEngine: Send {
    /// Feed one fixed-size chunk. Returns `Some(utterance)` at end-of-speech.
    fn process_chunk(&mut self, samples: &[f32]) -> Result<Option<Vec<f32>>>;
    /// Flush buffered speech immediately - call when the session ends.
    fn flush(&mut self) -> Option<Vec<f32>>;
}

/// Number of consecutive quiet chunks that ends an utterance for a given
/// silence length. Never less than one.
pub fn silence_chunks_for(silence_ms: u64) -> usize {
    let chunks = (silence_ms as f64 / 1000.0) * SAMPLE_RATE as f64 / CHUNK_SAMPLES as f64;
    (chunks.ceil() as usize).max(1)
}

// Segmenter - turns a stream of (chunk, speech probability) into utterances.
//
// Pure logic, no model. `Vad` feeds it real probabilities, the unit tests feed
// it scripted ones, so the tests exercise the code that actually runs.

pub struct Segmenter {
    threshold: f32,
    silence_chunks: usize,
    buffer: Vec<f32>,
    silence_count: usize,
    speech_chunks: usize,
    in_speech: bool,
    pre_roll: VecDeque<Vec<f32>>,
}

impl Segmenter {
    pub fn new(threshold: f32, silence_ms: u64) -> Self {
        Self {
            threshold,
            silence_chunks: silence_chunks_for(silence_ms),
            buffer: Vec::new(),
            silence_count: 0,
            speech_chunks: 0,
            in_speech: false,
            pre_roll: VecDeque::with_capacity(PRE_ROLL_CHUNKS),
        }
    }

    /// True while an utterance is being collected.
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Feed one chunk with its speech probability. Returns a finished
    /// utterance when speech has ended (or the length cap was reached).
    pub fn push(&mut self, samples: &[f32], prob: f32) -> Option<Vec<f32>> {
        if prob >= self.threshold {
            if !self.in_speech {
                // Drain the pre-roll before the triggering chunk: it holds the
                // acoustic onset that came before the threshold was crossed.
                for chunk in self.pre_roll.drain(..) {
                    self.buffer.extend_from_slice(&chunk);
                }
                self.in_speech = true;
            }
            self.silence_count = 0;
            self.speech_chunks += 1;
            self.buffer.extend_from_slice(samples);

            if self.buffer.len() >= MAX_UTTERANCE_CHUNKS * CHUNK_SAMPLES {
                // Still speaking: hand over what we have and keep collecting.
                self.speech_chunks = 0;
                return Some(std::mem::take(&mut self.buffer));
            }
            None
        } else if self.in_speech {
            self.buffer.extend_from_slice(samples);
            self.silence_count += 1;
            if self.silence_count >= self.silence_chunks {
                return self.finish();
            }
            None
        } else {
            // Quiet and not in speech: keep a short ring of recent chunks.
            if self.pre_roll.len() == PRE_ROLL_CHUNKS {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(samples.to_vec());
            None
        }
    }

    /// End of session: return buffered speech, if there is enough of it.
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.in_speech || self.buffer.is_empty() {
            self.reset();
            return None;
        }
        self.finish()
    }

    /// Close the current utterance: trim trailing silence down to the tail pad
    /// and drop the utterance if it holds too little speech.
    fn finish(&mut self) -> Option<Vec<f32>> {
        let keep = TAIL_PAD_CHUNKS.min(self.silence_count);
        let drop = (self.silence_count - keep) * CHUNK_SAMPLES;
        let enough = self.speech_chunks >= MIN_SPEECH_CHUNKS;

        let mut utt = std::mem::take(&mut self.buffer);
        utt.truncate(utt.len().saturating_sub(drop));
        self.reset();

        if enough && !utt.is_empty() {
            Some(utt)
        } else {
            None
        }
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.silence_count = 0;
        self.speech_chunks = 0;
        self.in_speech = false;
        self.pre_roll.clear();
    }
}

// Silero model wrapper

/// Silero VAD backed by ONNX Runtime. Owns the session and RNN state.
///
/// v5 ONNX model contract (3 inputs, 2 outputs):
///   inputs:  input [1, 64 + 512] f32 | state [2, 1, 128] f32 | sr scalar i64
///   outputs: output [1, 1] f32       | stateN [2, 1, 128] f32
///
/// The first 64 values of `input` are the last 64 samples of the previous
/// chunk (zeros for the first chunk). The state tensor packs h and c (128
/// values each). Both are reset to zeros at the start of every utterance.
pub struct Vad {
    session: Session,
    segmenter: Segmenter,
    state: Vec<f32>,
    context: Vec<f32>,
}

// ort::Session holds a raw pointer; the runtime itself is thread-safe.
unsafe impl Send for Vad {}
unsafe impl Sync for Vad {}

impl Vad {
    pub fn new(model_path: &Path, threshold: f32, silence_ms: u64) -> Result<Self> {
        let env = crate::engines::ort_env().context("ort environment init")?;
        let session = Session::builder(env)
            .context("ort builder")?
            .commit_from_file(model_path)
            .with_context(|| format!("loading {}", model_path.display()))?;

        Ok(Self {
            session,
            segmenter: Segmenter::new(threshold, silence_ms),
            state: vec![0.0_f32; 2 * 128],
            context: vec![0.0_f32; CONTEXT_SAMPLES],
        })
    }

    pub fn process_chunk(&mut self, samples: &[f32]) -> Result<Option<Vec<f32>>> {
        debug_assert_eq!(samples.len(), CHUNK_SAMPLES);
        let prob = self.run_silero(samples)?;

        let was_in_speech = self.segmenter.in_speech();
        let utterance = self.segmenter.push(samples, prob);

        // An utterance just ended (dispatched or dropped as too short): start
        // the next one with a fresh model state.
        if was_in_speech && !self.segmenter.in_speech() {
            self.reset_model();
        }
        Ok(utterance)
    }

    pub fn flush(&mut self) -> Option<Vec<f32>> {
        let utterance = self.segmenter.flush();
        self.reset_model();
        utterance
    }

    fn reset_model(&mut self) {
        self.state.iter_mut().for_each(|x| *x = 0.0);
        self.context.iter_mut().for_each(|x| *x = 0.0);
    }

    fn run_silero(&mut self, samples: &[f32]) -> Result<f32> {
        let input = assemble_input(&self.context, samples);
        let audio = ort::value::Value::from_array(([1_usize, input.len()], input))
            .context("audio tensor")?;
        let state_in = ort::value::Value::from_array(([2_usize, 1, 128], self.state.clone()))
            .context("state tensor")?;
        let sr = ort::value::Value::from_array(([] as [usize; 0], vec![SAMPLE_RATE]))
            .context("sr tensor")?;

        let outputs = self
            .session
            .run(ort::inputs![audio, state_in, sr])
            .context("silero inference")?;

        let prob = *outputs[0]
            .try_extract_tensor::<f32>()
            .context("extract prob")?
            .1
            .first()
            .context("empty prob")?;

        self.state.copy_from_slice(
            outputs[1]
                .try_extract_tensor::<f32>()
                .context("extract stateN")?
                .1,
        );
        drop(outputs);

        self.context
            .copy_from_slice(&samples[samples.len() - CONTEXT_SAMPLES..]);

        Ok(prob)
    }
}

/// Model input: the saved context followed by the new chunk.
pub fn assemble_input(context: &[f32], chunk: &[f32]) -> Vec<f32> {
    let mut input = Vec::with_capacity(context.len() + chunk.len());
    input.extend_from_slice(context);
    input.extend_from_slice(chunk);
    input
}

impl VadEngine for Vad {
    fn process_chunk(&mut self, samples: &[f32]) -> Result<Option<Vec<f32>>> {
        // Explicit UFCS avoids ambiguity with the trait method of the same name.
        Vad::process_chunk(self, samples)
    }

    fn flush(&mut self) -> Option<Vec<f32>> {
        Vad::flush(self)
    }
}
