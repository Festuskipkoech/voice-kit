//! Streaming band-limited resampler (windowed sinc).
//!
//! The probe previously used plain linear interpolation, which does not
//! low-pass before decimating (48 kHz -> 16 kHz folds everything above 8 kHz
//! back into the speech band) and re-started its phase on every chunk. Both
//! degrade STT accuracy, which would pollute exactly the measurement this tool
//! exists to make. This one keeps its phase across calls and filters properly.

use std::f64::consts::PI;

pub struct Resampler {
    passthrough: bool,
    /// Input samples consumed per output sample.
    step: f64,
    /// Low-pass cutoff as a fraction of the input Nyquist frequency.
    cutoff: f64,
    /// Kernel half-width in input samples.
    half: usize,
    buf: Vec<f32>,
    /// Position of the next output sample, in `buf` coordinates.
    pos: f64,
}

impl Resampler {
    pub fn new(from_hz: u32, to_hz: u32) -> Self {
        let step = from_hz as f64 / to_hz as f64;
        let cutoff = step.recip().min(1.0) * 0.97;
        let half = (16.0 * step.max(1.0)).ceil() as usize;
        Self {
            passthrough: from_hz == to_hz,
            step,
            cutoff,
            half,
            // leading zeros so the first output has a full kernel to read
            buf: vec![0.0; half],
            pos: half as f64,
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend_from_slice(input);
            return;
        }
        self.buf.extend_from_slice(input);

        loop {
            let c = self.pos.floor() as usize;
            if c + self.half + 1 >= self.buf.len() {
                break;
            }
            let lo = c + 1 - self.half;
            let hi = c + self.half;
            let mut acc = 0.0f64;
            for j in lo..=hi {
                acc +=
                    self.buf[j] as f64 * kernel(j as f64 - self.pos, self.cutoff, self.half as f64);
            }
            out.push(acc as f32);
            self.pos += self.step;
        }

        let keep_from = (self.pos.floor() as usize).saturating_sub(self.half);
        if keep_from > 0 {
            self.buf.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
    }

    /// Push trailing zeros through so the last real samples are emitted.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        if self.passthrough {
            return;
        }
        let zeros = vec![0.0f32; self.half + 2];
        self.process(&zeros, out);
    }
}

fn kernel(t: f64, cutoff: f64, half: f64) -> f64 {
    let x = t.abs();
    if x >= half {
        return 0.0;
    }
    let sinc = if x < 1e-9 {
        cutoff
    } else {
        (PI * cutoff * t).sin() / (PI * t)
    };
    let window = 0.5 * (1.0 + (PI * t / half).cos());
    sinc * window
}

pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, s| m.max(s.abs()))
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, rate: u32, secs: f64) -> Vec<f32> {
        (0..(rate as f64 * secs) as usize)
            .map(|i| (2.0 * PI * hz * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    fn run(input: &[f32], from: u32, to: u32) -> Vec<f32> {
        let mut r = Resampler::new(from, to);
        let mut out = Vec::new();
        r.process(input, &mut out);
        r.flush(&mut out);
        out
    }

    #[test]
    fn length_scales_with_ratio() {
        let out = run(&tone(1000.0, 48_000, 1.0), 48_000, 16_000);
        assert!((out.len() as i64 - 16_000).abs() < 100, "len {}", out.len());
        let out = run(&tone(1000.0, 24_000, 1.0), 24_000, 48_000);
        assert!((out.len() as i64 - 48_000).abs() < 100, "len {}", out.len());
    }

    #[test]
    fn passband_keeps_unity_gain() {
        let out = run(&tone(1000.0, 48_000, 1.0), 48_000, 16_000);
        let mid = &out[2000..14_000];
        assert!((peak(mid) - 1.0).abs() < 0.03, "peak {}", peak(mid));
    }

    #[test]
    fn upsampling_keeps_unity_gain() {
        let out = run(&tone(1000.0, 24_000, 1.0), 24_000, 48_000);
        let mid = &out[4000..44_000];
        assert!((peak(mid) - 1.0).abs() < 0.03, "peak {}", peak(mid));
    }

    #[test]
    fn stopband_is_rejected_not_aliased() {
        // 10 kHz is above the 8 kHz Nyquist of the target; linear interpolation
        // would fold it to 6 kHz at full amplitude.
        let out = run(&tone(10_000.0, 48_000, 1.0), 48_000, 16_000);
        let mid = &out[2000..14_000];
        assert!(rms(mid) < 0.05, "aliased energy rms {}", rms(mid));
    }

    #[test]
    fn chunked_equals_one_shot() {
        let input = tone(700.0, 48_000, 0.5);
        let whole = run(&input, 48_000, 16_000);

        let mut r = Resampler::new(48_000, 16_000);
        let mut chunked = Vec::new();
        for c in input.chunks(1537) {
            r.process(c, &mut chunked);
        }
        r.flush(&mut chunked);

        assert_eq!(whole.len(), chunked.len());
        for (a, b) in whole.iter().zip(&chunked) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
