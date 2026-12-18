use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::dsp::Resampler;

/// Write mono 16-bit PCM. Easy to open in any player or editor.
pub fn write_mono(path: &Path, samples: &[f32], rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)
        .with_context(|| format!("creating {}", path.display()))?;
    for &s in samples {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    w.finalize()?;
    Ok(())
}

/// Read any common WAV, downmix to mono and resample to 16 kHz.
pub fn read_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, bits) if (8..=32).contains(&bits) => {
            let max = (1i64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<_, _>>()?
        }
        (fmt, bits) => bail!("unsupported wav format: {fmt:?} {bits}-bit"),
    };

    let ch = spec.channels.max(1) as usize;
    let mono: Vec<f32> = interleaved
        .chunks(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect();

    let mut out = Vec::with_capacity(mono.len());
    let mut rs = Resampler::new(spec.sample_rate, 16_000);
    rs.process(&mono, &mut out);
    rs.flush(&mut out);
    Ok(out)
}
