use audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, Fft, FixedAsync, FixedSync, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

pub const MAX_WAV_BYTES: usize = 96 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Pcm {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
    pub frames: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Meter {
    pub lufs: f64,
    pub peak: f64,
    pub true_peak: f64,
}

/// Deterministic xorshift64* PRNG producing triangular PDF (TPDF) dither in [-1.0, 1.0] LSB.
#[inline]
pub fn tpdf(state: &mut u64) -> f64 {
    let u1 = next_uniform(state);
    let u2 = next_uniform(state);
    u1 - u2
}

#[inline]
fn next_uniform(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    bytes
        .get(off..off + 2)
        .ok_or_else(|| "Truncated WAV u16".to_string())
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    bytes
        .get(off..off + 4)
        .ok_or_else(|| "Truncated WAV u32".to_string())
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    bytes
        .get(off..off + 8)
        .ok_or_else(|| "Truncated WAV u64".to_string())
        .map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Decode RIFF/WAVE, RF64/WAVE, or BW64/WAVE (PCM 8/16/24/32-bit and IEEE float 32/64-bit).
pub fn decode(bytes: &[u8]) -> Result<Pcm, String> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err("WAV input exceeds maximum supported size".to_string());
    }
    if bytes.len() < 44 {
        return Err("Spatial stem audio must be a valid RIFF/RF64/BW64 WAV buffer".to_string());
    }
    let magic = &bytes[0..4];
    let is_wave = &bytes[8..12] == b"WAVE";
    if !is_wave || (magic != b"RIFF" && magic != b"RF64" && magic != b"BW64") {
        return Err("Spatial stem audio must be a valid RIFF/RF64/BW64 WAV buffer".to_string());
    }

    let mut fmt_slice: Option<&[u8]> = None;
    let mut data_slice: Option<&[u8]> = None;
    let mut ds64_data_size: Option<u64> = None;

    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let raw_size = read_u32_le(bytes, off + 4)? as usize;
        let size = if id == b"data" && raw_size == 0xFFFF_FFFF {
            ds64_data_size.ok_or_else(|| "RF64/BW64 data chunk missing ds64 size".to_string())?
                as usize
        } else {
            raw_size
        };
        let body_start = off + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| "WAV chunk size overflow".to_string())?;
        if body_end > bytes.len() {
            return Err("Truncated WAV chunk".to_string());
        }
        let body = &bytes[body_start..body_end];
        if id == b"ds64" && body.len() >= 24 {
            ds64_data_size = Some(read_u64_le(body, 8)?);
        } else if id == b"fmt " {
            fmt_slice = Some(body);
        } else if id == b"data" {
            data_slice = Some(body);
        }
        off = body_end + (size & 1);
    }

    let fmt = fmt_slice.ok_or_else(|| "WAV fmt and data chunks are required".to_string())?;
    let data = data_slice.ok_or_else(|| "WAV fmt and data chunks are required".to_string())?;
    if fmt.len() < 16 {
        return Err("WAV fmt chunk is truncated".to_string());
    }

    let mut audio_format = read_u16_le(fmt, 0)?;
    if audio_format == 0xFFFE && fmt.len() >= 40 {
        audio_format = read_u16_le(fmt, 24)?;
    }
    let num_channels = read_u16_le(fmt, 2)? as usize;
    let sample_rate = read_u32_le(fmt, 4)?;
    let block_align = read_u16_le(fmt, 12)? as usize;
    let bits_per_sample = read_u16_le(fmt, 14)? as usize;

    let valid_fmt = (audio_format == 1 && matches!(bits_per_sample, 8 | 16 | 24 | 32))
        || (audio_format == 3 && matches!(bits_per_sample, 32 | 64));
    if !valid_fmt
        || num_channels == 0
        || num_channels > crate::scene::MAX_ADM_CH
        || !(8_000..=192_000).contains(&sample_rate)
        || block_align == 0
        || block_align != num_channels * (bits_per_sample / 8)
    {
        return Err("Unsupported WAV audio format".to_string());
    }

    let bytes_per_sample = bits_per_sample / 8;
    let frames = data.len() / block_align;
    let mut channels = vec![vec![0.0f32; frames]; num_channels];

    for f in 0..frames {
        for (ch, dst) in channels.iter_mut().enumerate() {
            let pos = (f * num_channels + ch) * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (3, 32) => f32::from_le_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                ]) as f64,
                (3, 64) => f64::from_le_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                    data[pos + 4],
                    data[pos + 5],
                    data[pos + 6],
                    data[pos + 7],
                ]),
                (1, 8) => (data[pos] as f64 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[pos], data[pos + 1]]) as f64 / 32768.0,
                (1, 24) => {
                    let sign = if (data[pos + 2] & 0x80) != 0 {
                        0xFFu8
                    } else {
                        0x00u8
                    };
                    i32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], sign]) as f64
                        / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                        as f64
                        / 2_147_483_648.0
                }
                _ => 0.0,
            };
            dst[f] = if sample.is_finite() {
                sample.clamp(-1.0, 1.0) as f32
            } else {
                0.0
            };
        }
    }

    Ok(Pcm {
        rate: sample_rate,
        channels,
        frames,
    })
}

/// High-precision multi-channel resampling powered by `rubato 5.1.0` (MIT OR Apache-2.0).
pub fn resample(channels: &[Vec<f32>], from_rate: u32, to_rate: u32) -> Result<Vec<Vec<f32>>, String> {
    if channels.is_empty() {
        return Ok(Vec::new());
    }
    let frames = channels[0].len();
    if from_rate == to_rate || frames == 0 {
        return Ok(channels.to_vec());
    }

    let num_ch = channels.len();
    let mut interleaved = vec![0.0f32; frames * num_ch];
    for f in 0..frames {
        for ch in 0..num_ch {
            interleaved[f * num_ch + ch] = channels[ch].get(f).copied().unwrap_or(0.0);
        }
    }
    let adapter = InterleavedSlice::new(&interleaved, num_ch, frames)
        .map_err(|e| format!("Resampler buffer error: {e}"))?;

    let out_interleaved = if let Ok(mut fft) = Fft::<f32>::new_custom(
        from_rate as usize,
        to_rate as usize,
        1024,
        1,
        num_ch,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    ) {
        fft.process_all(&adapter, frames, None)
            .map_err(|e| format!("FFT resampler failed: {e}"))?
            .take_data()
    } else {
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: Some(0.95),
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = to_rate as f64 / from_rate as f64;
        let mut sinc = Async::<f32>::new_sinc(ratio, 1.1, &params, 1024, num_ch, FixedAsync::Input)
            .map_err(|e| format!("Sinc resampler init failed: {e}"))?;
        sinc.process_all(&adapter, frames, None)
            .map_err(|e| format!("Sinc resampler failed: {e}"))?
            .take_data()
    };

    let out_frames = out_interleaved.len() / num_ch;
    let mut planar = vec![vec![0.0f32; out_frames]; num_ch];
    for f in 0..out_frames {
        for ch in 0..num_ch {
            let s = out_interleaved[f * num_ch + ch];
            planar[ch][f] = if s.is_finite() { s } else { 0.0 };
        }
    }
    Ok(planar)
}

/// Resample via `rubato` and fit decoded channels into exact `(target_channels, target_frames)`.
pub fn fit(
    decoded: Option<&Pcm>,
    target_channels: usize,
    target_rate: u32,
    target_frames: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let mut out = vec![vec![0.0f32; target_frames]; target_channels];
    let Some(pcm) = decoded else {
        return Ok(out);
    };
    if pcm.frames == 0 {
        return Ok(out);
    }

    let resampled = resample(&pcm.channels, pcm.rate, target_rate)?;
    if resampled.is_empty() {
        return Ok(out);
    }

    if target_channels == 1 && resampled.len() > 1 {
        let copy_len = target_frames.min(resampled[0].len());
        let inv = 1.0 / (resampled.len() as f32);
        for f in 0..copy_len {
            let mut sum = 0.0f32;
            for ch in &resampled {
                sum += ch[f];
            }
            out[0][f] = (sum * inv).clamp(-1.0, 1.0);
        }
        return Ok(out);
    }

    for ch in 0..target_channels {
        let src = if ch < resampled.len() {
            Some(&resampled[ch])
        } else if target_channels == 2 && resampled.len() == 1 {
            Some(&resampled[0])
        } else {
            None
        };
        if let Some(s) = src {
            let copy_len = target_frames.min(s.len());
            out[ch][..copy_len].copy_from_slice(&s[..copy_len]);
        }
    }

    Ok(out)
}

pub fn gain(channels: &mut [Vec<f32>], db: f64) {
    if db.abs() < 1e-4 {
        return;
    }
    let linear = 10.0f64.powf(db / 20.0) as f32;
    for ch in channels.iter_mut() {
        for s in ch.iter_mut() {
            *s = (*s * linear).clamp(-1.0, 1.0);
        }
    }
}

/// Encode planar float PCM into standard RIFF WAV (16-bit/24-bit with TPDF dither or 32-bit float).
pub fn encode(channels: &[Vec<f32>], rate: u32, bits: u16) -> Vec<u8> {
    let num_ch = channels.len().max(1);
    let frames = channels.iter().map(|c| c.len()).min().unwrap_or(0);
    let (format_tag, bps): (u16, u16) = match bits {
        16 => (1, 16),
        24 => (1, 24),
        _ => (3, 32),
    };
    let bytes_per_sample = (bps / 8) as usize;
    let block_align = (num_ch * bytes_per_sample) as u16;
    let byte_rate = rate * (block_align as u32);
    let data_bytes = frames * num_ch * bytes_per_sample;
    let riff_size = 36usize.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&(num_ch as u16).to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bps.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    match bps {
        16 => {
            for f in 0..frames {
                for ch in channels {
                    let s = ch[f] as f64;
                    let q = if s == 0.0 {
                        0i16
                    } else {
                        (s.clamp(-1.0, 1.0) * 32767.0 + tpdf(&mut seed))
                            .round()
                            .clamp(-32768.0, 32767.0) as i16
                    };
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        24 => {
            for f in 0..frames {
                for ch in channels {
                    let s = ch[f] as f64;
                    let q = if s == 0.0 {
                        0i32
                    } else {
                        (s.clamp(-1.0, 1.0) * 8_388_607.0 + tpdf(&mut seed))
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0) as i32
                    };
                    let b = q.to_le_bytes();
                    out.push(b[0]);
                    out.push(b[1]);
                    out.push(b[2]);
                }
            }
        }
        _ => {
            for f in 0..frames {
                for ch in channels {
                    out.extend_from_slice(&ch[f].to_le_bytes());
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// ITU-R BS.1770-4 K-weighting stage 1 (high-shelf) & stage 2 (RLB high-pass) at arbitrary sample rate.
fn k_weight_filters(rate: u32) -> (Biquad, Biquad) {
    let fs = rate as f64;
    // Stage 1: pre-filter high-shelf (+4 dB above ~1681.97 Hz)
    let f0 = 1681.974_450_955_533;
    let g = 3.999_843_853_973_347;
    let q = 0.707_175_236_955_419_6;
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let vh = 10.0f64.powf(g / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b0: (vh + vb * k / q + k * k) / a0,
        b1: 2.0 * (k * k - vh) / a0,
        b2: (vh - vb * k / q + k * k) / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / q + k * k) / a0,
        z1: 0.0,
        z2: 0.0,
    };

    // Stage 2: RLB high-pass (~38.135 Hz)
    let f1 = 38.135_470_876_024_44;
    let q1 = 0.500_327_037_323_877_3;
    let k1 = (std::f64::consts::PI * f1 / fs).tan();
    let a0_hp = 1.0 + k1 / q1 + k1 * k1;
    let hpf = Biquad {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: 2.0 * (k1 * k1 - 1.0) / a0_hp,
        a2: (1.0 - k1 / q1 + k1 * k1) / a0_hp,
        z1: 0.0,
        z2: 0.0,
    };
    (shelf, hpf)
}

/// Compute ITU-R BS.1770-4 integrated LUFS, digital sample peak dBFS, and 4x oversampled true peak dBTP.
pub fn loudness(channels: &[Vec<f32>], rate: u32) -> Meter {
    if channels.is_empty() || channels[0].is_empty() {
        return Meter {
            lufs: -70.0,
            peak: -70.0,
            true_peak: -70.0,
        };
    }

    let frames = channels[0].len();
    let mut sample_peak = 0.0f64;
    for ch in channels {
        for &s in ch {
            let a = (s as f64).abs();
            if a > sample_peak {
                sample_peak = a;
            }
        }
    }

    // 4x oversampled true peak via `rubato` (clamped at >= sample_peak)
    let mut tp_linear = sample_peak;
    if let Ok(over) = resample(channels, rate, rate.saturating_mul(4)) {
        for ch in &over {
            for &s in ch {
                let a = (s as f64).abs();
                if a > tp_linear {
                    tp_linear = a;
                }
            }
        }
    }

    let mut filtered = vec![vec![0.0f64; frames]; channels.len()];
    for (ci, ch) in channels.iter().enumerate() {
        let (mut shelf, mut hpf) = k_weight_filters(rate);
        for (i, &s) in ch.iter().enumerate() {
            filtered[ci][i] = hpf.process(shelf.process(s as f64));
        }
    }

    let block_len = ((rate as usize) * 4 / 10).max(1);
    let step = (block_len / 4).max(1);
    let mut block_powers = Vec::new();

    if frames <= block_len {
        let mut z_sum = 0.0f64;
        for ch in &filtered {
            let ms = ch.iter().map(|v| v * v).sum::<f64>() / (frames as f64);
            z_sum += ms;
        }
        if z_sum > 0.0 {
            block_powers.push(z_sum);
        }
    } else {
        let mut start = 0usize;
        while start + block_len <= frames {
            let mut z_sum = 0.0f64;
            for ch in &filtered {
                let ms = ch[start..start + block_len]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    / (block_len as f64);
                z_sum += ms;
            }
            if z_sum > 0.0 {
                block_powers.push(z_sum);
            }
            start += step;
        }
    }

    let abs_thresh = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    let above_abs: Vec<f64> = block_powers
        .into_iter()
        .filter(|&p| p > abs_thresh)
        .collect();
    let lufs = if above_abs.is_empty() {
        -70.0
    } else {
        let mean_abs = above_abs.iter().sum::<f64>() / (above_abs.len() as f64);
        let rel_thresh = mean_abs * 0.1; // -10 LU
        let above_rel: Vec<f64> = above_abs.into_iter().filter(|&p| p > rel_thresh).collect();
        let mean = if above_rel.is_empty() {
            mean_abs
        } else {
            above_rel.iter().sum::<f64>() / (above_rel.len() as f64)
        };
        (-0.691 + 10.0 * mean.log10()).clamp(-70.0, 0.0)
    };

    let to_db = |v: f64| -> f64 {
        if v <= 1e-10 {
            -70.0
        } else {
            (20.0 * v.log10()).clamp(-70.0, 48.0)
        }
    };

    Meter {
        lufs: (lufs * 100.0).round() / 100.0,
        peak: (to_db(sample_peak) * 100.0).round() / 100.0,
        true_peak: (to_db(tp_linear) * 100.0).round() / 100.0,
    }
}
