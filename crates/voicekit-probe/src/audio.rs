//! Microphone capture and speaker playback on top of cpal.
//!
//! The cpal calls deliberately mirror the ones the original probe already used,
//! so they track the same cpal version.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use voicekit_core::vad::CHUNK_SAMPLES;

use crate::dsp::Resampler;

const TARGET_HZ: u32 = 16_000;

// ---------------------------------------------------------------------------
// Microphone
// ---------------------------------------------------------------------------

pub struct Mic {
    _stream: cpal::Stream,
    rx: mpsc::Receiver<f32>,
    resampler: Resampler,
    raw: Vec<f32>,
    pending: Vec<f32>,
    pub src_rate: u32,
}

impl Mic {
    pub fn open() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("no default input device found")?;

        let (cfg, src_rate) = input_config(&device)?;
        let channels = cfg.channels as usize;

        // mono samples from the callback; 10 s of headroom at 48 kHz
        let (tx, rx) = mpsc::sync_channel::<f32>(48_000 * 10);

        let stream = device.build_input_stream(
            cfg,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                for frame in data.chunks(channels) {
                    let mono = frame.iter().sum::<f32>() / channels as f32;
                    let _ = tx.try_send(mono);
                }
            },
            |e| eprintln!("  [audio in error] {e}"),
            None,
        )?;
        stream.play().context("starting input stream")?;

        Ok(Self {
            _stream: stream,
            rx,
            resampler: Resampler::new(src_rate, TARGET_HZ),
            raw: Vec::new(),
            pending: Vec::new(),
            src_rate,
        })
    }

    /// Next 512-sample, 16 kHz chunk, or `None` if not enough audio has arrived
    /// yet (waits up to 20 ms, so callers can simply loop).
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>> {
        if self.pending.len() < CHUNK_SAMPLES {
            match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(s) => self.raw.push(s),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => bail!("audio input stream closed"),
            }
            while let Ok(s) = self.rx.try_recv() {
                self.raw.push(s);
            }
            if !self.raw.is_empty() {
                self.resampler.process(&self.raw, &mut self.pending);
                self.raw.clear();
            }
        }

        if self.pending.len() >= CHUNK_SAMPLES {
            let rest = self.pending.split_off(CHUNK_SAMPLES);
            Ok(Some(std::mem::replace(&mut self.pending, rest)))
        } else {
            Ok(None)
        }
    }

    /// Throw away anything captured so far (used so the assistant does not
    /// transcribe its own voice coming out of the speakers).
    pub fn drain(&mut self) {
        while self.rx.try_recv().is_ok() {}
        self.raw.clear();
        self.pending.clear();
    }
}

fn input_config(device: &cpal::Device) -> Result<(cpal::StreamConfig, u32)> {
    let supported = device
        .supported_input_configs()
        .context("querying supported input configs")?;

    for range in supported {
        if range.channels() == 1
            && range.min_sample_rate() <= TARGET_HZ
            && range.max_sample_rate() >= TARGET_HZ
            && range.sample_format() == cpal::SampleFormat::F32
        {
            let cfg = cpal::StreamConfig {
                channels: 1,
                sample_rate: TARGET_HZ,
                buffer_size: cpal::BufferSize::Default,
            };
            return Ok((cfg, TARGET_HZ));
        }
    }

    let default = device
        .default_input_config()
        .context("getting default input config")?;
    let rate = default.sample_rate();
    Ok((default.into(), rate))
}

// ---------------------------------------------------------------------------
// Speaker
// ---------------------------------------------------------------------------

/// Queue-backed player. `enqueue` can be called while earlier audio is still
/// playing, which is exactly how the server streams sentence by sentence.
pub struct Player {
    _stream: cpal::Stream,
    queue: Arc<Mutex<VecDeque<f32>>>,
    rate: u32,
}

impl Player {
    pub fn open() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("no default output device found")?;

        let default = device
            .default_output_config()
            .context("getting default output config")?;
        let rate = default.sample_rate();
        let cfg: cpal::StreamConfig = default.into();
        let channels = cfg.channels as usize;

        let queue: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::new()));
        let q = Arc::clone(&queue);

        let stream = device.build_output_stream(
            cfg,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let mut q = q.lock().unwrap();
                for frame in data.chunks_mut(channels) {
                    let s = q.pop_front().unwrap_or(0.0);
                    for out in frame {
                        *out = s;
                    }
                }
            },
            |e| eprintln!("  [audio out error] {e}"),
            None,
        )?;
        stream.play().context("starting output stream")?;

        Ok(Self {
            _stream: stream,
            queue,
            rate,
        })
    }

    /// Resample mono `samples` from `src_rate` to the device rate and queue them.
    pub fn enqueue(&self, samples: &[f32], src_rate: u32) {
        let mut rs = Resampler::new(src_rate, self.rate);
        let mut out = Vec::with_capacity(samples.len() * 2);
        rs.process(samples, &mut out);
        rs.flush(&mut out);
        self.queue.lock().unwrap().extend(out);
    }

    /// Block until everything queued has been played.
    pub fn wait_idle(&self) {
        while !self.queue.lock().unwrap().is_empty() {
            std::thread::sleep(Duration::from_millis(20));
        }
        // let the device's own buffer run out
        std::thread::sleep(Duration::from_millis(200));
    }
}
