use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::wav::{self, Pcm};

pub const MAX_DURATION_SEC: f64 = 600.0;
pub const MAX_BASE_ADVANCED_CH: usize = 18;
pub const MAX_ADVANCED_2_CH: usize = 28;
pub const MAX_ADM_CH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Profile {
    #[serde(rename = "Base-Advanced")]
    BaseAdvanced,
    #[serde(rename = "Advanced-2")]
    Advanced2,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Profile::BaseAdvanced => "Base-Advanced",
            Profile::Advanced2 => "Advanced-2",
        }
    }

    pub fn version_code(self) -> u8 {
        match self {
            Profile::BaseAdvanced => 3,
            Profile::Advanced2 => 5,
        }
    }

    pub fn max_channels(self) -> usize {
        match self {
            Profile::BaseAdvanced => MAX_BASE_ADVANCED_CH,
            Profile::Advanced2 => MAX_ADVANCED_2_CH,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codec {
    Lpcm,
    Flac,
    Opus,
}

impl Codec {
    pub fn as_str(self) -> &'static str {
        match self {
            Codec::Lpcm => "lpcm",
            Codec::Flac => "flac",
            Codec::Opus => "opus",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BedKind {
    #[default]
    #[serde(rename = "stereo")]
    Stereo,
    #[serde(rename = "5.1")]
    Surround51,
    #[serde(rename = "7.1.4")]
    Surround714,
    #[serde(rename = "hoa")]
    Hoa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Interpolation {
    #[default]
    #[serde(rename = "INTER_BEZIER")]
    Bezier,
    #[serde(rename = "LINEAR")]
    Linear,
    #[serde(rename = "STEP")]
    Step,
}

impl Interpolation {
    pub fn code(self) -> u32 {
        match self {
            Interpolation::Step => 0,
            Interpolation::Linear => 1,
            Interpolation::Bezier => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Container {
    #[default]
    Riff,
    Rf64,
    Bw64,
}

impl Container {
    pub fn as_str(self) -> &'static str {
        match self {
            Container::Rf64 => "rf64",
            Container::Bw64 => "bw64",
            Container::Riff => "riff",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Filter {
    #[default]
    Direct,
    Ambient,
    Reverberant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Keyframe {
    pub time_sec: f64,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    #[serde(default = "default_distance")]
    pub distance: f64,
    #[serde(default)]
    pub spread: f64,
    #[serde(default)]
    pub interpolation: Interpolation,
    #[serde(default = "default_half")]
    pub control_point_time: f64,
    pub control_point_azimuth_deg: Option<f64>,
    pub control_point_elevation_deg: Option<f64>,
}

fn default_distance() -> f64 {
    1.0
}

fn default_half() -> f64 {
    0.5
}

fn default_title() -> String {
    "Spatial Mix".to_string()
}

fn default_bed_label() -> String {
    "Bed".to_string()
}

fn default_sample_rate() -> u32 {
    48_000
}

fn default_bit_depth() -> u16 {
    24
}

fn default_codec() -> Codec {
    Codec::Lpcm
}

fn default_lufs() -> f64 {
    -14.0
}

fn default_peak() -> f64 {
    -1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Bed {
    #[serde(default)]
    pub kind: BedKind,
    pub order: Option<u8>,
    #[serde(default = "default_bed_label")]
    pub label: String,
    #[serde(default)]
    pub gain_db: f64,
    pub audio_base64: Option<String>,
}

impl Default for Bed {
    fn default() -> Self {
        Self {
            kind: BedKind::Stereo,
            order: None,
            label: "Stereo Bed".to_string(),
            gain_db: 0.0,
            audio_base64: None,
        }
    }
}

impl Bed {
    pub fn channels(&self) -> Result<usize, String> {
        match self.kind {
            BedKind::Stereo => Ok(2),
            BedKind::Surround51 => Ok(6),
            BedKind::Surround714 => Ok(12),
            BedKind::Hoa => {
                let order = self
                    .order
                    .ok_or_else(|| "HOA bed requires ambisonic order 1, 2, or 3 (ACN/SN3D)".to_string())?;
                if !(1..=3).contains(&order) {
                    return Err("HOA ambisonic order must be 1, 2, or 3".to_string());
                }
                let n = (order as usize) + 1;
                Ok(n * n)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Object {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub azimuth_deg: f64,
    #[serde(default)]
    pub elevation_deg: f64,
    #[serde(default = "default_distance")]
    pub distance: f64,
    #[serde(default)]
    pub spread: f64,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
    pub audio_base64: Option<String>,
}

impl Object {
    pub fn sorted_keyframes(&self) -> Vec<Keyframe> {
        if self.keyframes.is_empty() {
            return vec![Keyframe {
                time_sec: 0.0,
                azimuth_deg: self.azimuth_deg,
                elevation_deg: self.elevation_deg,
                distance: self.distance,
                spread: self.spread,
                interpolation: Interpolation::Bezier,
                control_point_time: 0.5,
                control_point_azimuth_deg: None,
                control_point_elevation_deg: None,
            }];
        }
        let mut sorted = self.keyframes.clone();
        sorted.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        sorted
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Loudness {
    #[serde(default = "default_lufs")]
    pub integrated_lufs: f64,
    #[serde(default = "default_peak")]
    pub digital_peak_dbfs: f64,
    #[serde(default = "default_peak")]
    pub true_peak_dbtp: f64,
}

impl Default for Loudness {
    fn default() -> Self {
        Self {
            integrated_lufs: -14.0,
            digital_peak_dbfs: -1.0,
            true_peak_dbtp: -1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Scene {
    #[serde(default = "default_title")]
    pub title: String,
    pub profile: Option<Profile>,
    #[serde(default = "default_codec")]
    pub codec: Codec,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_bit_depth")]
    pub bit_depth: u16,
    pub opus_bitrate_bps: Option<u32>,
    #[serde(default)]
    pub container: Container,
    #[serde(default)]
    pub filter_profile: Filter,
    pub ceiling_dbtp: Option<f64>,
    pub duration_sec: Option<f64>,
    #[serde(default)]
    pub bed: Bed,
    #[serde(default)]
    pub objects: Vec<Object>,
    pub loudness: Option<Loudness>,
}

pub struct Prepared {
    pub bed_channels: usize,
    pub total_channels: usize,
    pub profile: Option<Profile>,
    pub sample_rate: u32,
    pub samples_per_frame: usize,
    pub temporal_units: usize,
    pub total_frames: usize,
    pub duration_sec: f64,
    pub bed_audio: Vec<Vec<f32>>,
    pub object_audio: Vec<Vec<f32>>,
}

pub fn resolve_profile(total_channels: usize, requested: Option<Profile>) -> Result<Profile, String> {
    if let Some(p) = requested {
        if total_channels > p.max_channels() {
            return Err(format!(
                "Total channel count ({total_channels}) exceeds {} limit of {} channels",
                p.as_str(),
                p.max_channels()
            ));
        }
        return Ok(p);
    }
    if total_channels <= MAX_BASE_ADVANCED_CH {
        Ok(Profile::BaseAdvanced)
    } else if total_channels <= MAX_ADVANCED_2_CH {
        Ok(Profile::Advanced2)
    } else {
        Err(format!(
            "Total channel count ({total_channels}) exceeds IAMF v2.0.0 Advanced-2 limit of {MAX_ADVANCED_2_CH} channels"
        ))
    }
}

fn decode_b64_wav(raw: Option<&str>) -> Result<Option<Pcm>, String> {
    let Some(b64) = raw else {
        return Ok(None);
    };
    let trimmed = b64.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .map_err(|e| format!("Invalid base64 WAV audio: {e}"))?;
    Ok(Some(wav::decode(&bytes)?))
}

impl Scene {
    pub fn validate(&self, require_iamf_limits: bool) -> Result<(usize, usize, Option<Profile>), String> {
        if self.bed.kind != BedKind::Hoa && self.bed.order.is_some() {
            return Err("Ambisonic order is only valid when bed.kind is \"hoa\"".to_string());
        }
        if !matches!(self.sample_rate, 44_100 | 48_000 | 96_000) {
            return Err("sampleRate must be 44100, 48000, or 96000 Hz".to_string());
        }
        if let Some(dur) = self.duration_sec
            && (!dur.is_finite() || dur <= 0.0 || dur > MAX_DURATION_SEC)
        {
            return Err(format!(
                "durationSec must be finite and within (0, {MAX_DURATION_SEC}]"
            ));
        }
        if let Some(br) = self.opus_bitrate_bps
            && !(32_000..=510_000).contains(&br)
        {
            return Err("opusBitrateBps must be between 32000 and 510000".to_string());
        }
        if require_iamf_limits {
            if self.codec == Codec::Opus && self.sample_rate != 48_000 {
                return Err("Opus IAMF encoding requires 48000 Hz sampleRate".to_string());
            }
            if !matches!(self.bit_depth, 16 | 24) {
                return Err("IAMF bitDepth must be 16 or 24".to_string());
            }
        } else if !matches!(self.bit_depth, 16 | 24 | 32) {
            return Err("bitDepth must be 16, 24, or 32".to_string());
        }

        let mut seen = HashSet::with_capacity(self.objects.len());
        for obj in &self.objects {
            if !seen.insert(obj.id.as_str()) {
                return Err(format!("Duplicate spatial object id \"{}\"", obj.id));
            }
        }

        let bed_ch = self.bed.channels()?;
        let total_ch = bed_ch + self.objects.len();
        let profile = if require_iamf_limits {
            Some(resolve_profile(total_ch, self.profile)?)
        } else {
            if total_ch == 0 || total_ch > MAX_ADM_CH {
                return Err(format!(
                    "Total channel count ({total_ch}) exceeds ADM BWF limit of {MAX_ADM_CH} channels"
                ));
            }
            if total_ch <= MAX_ADVANCED_2_CH {
                Some(resolve_profile(total_ch, self.profile)?)
            } else {
                None
            }
        };
        Ok((bed_ch, total_ch, profile))
    }

    pub fn prepare(&self, require_iamf_limits: bool) -> Result<Prepared, String> {
        let (bed_ch, total_ch, profile) = self.validate(require_iamf_limits)?;
        let rate = self.sample_rate;
        let samples_per_frame = ((rate as f64) * 0.02).round() as usize;

        let decoded_bed = decode_b64_wav(self.bed.audio_base64.as_deref())?;
        let mut decoded_objs = Vec::with_capacity(self.objects.len());
        for obj in &self.objects {
            decoded_objs.push(decode_b64_wav(obj.audio_base64.as_deref())?);
        }

        let mut max_source_frames = decoded_bed
            .as_ref()
            .map(|p| ((p.frames as f64 / p.rate as f64) * rate as f64).round() as usize)
            .unwrap_or(0);
        for dec in decoded_objs.iter().flatten() {
            let f = ((dec.frames as f64 / dec.rate as f64) * rate as f64).round() as usize;
            if f > max_source_frames {
                max_source_frames = f;
            }
        }
        for obj in &self.objects {
            for kf in &obj.keyframes {
                let f = (kf.time_sec * rate as f64).ceil() as usize;
                if f > max_source_frames {
                    max_source_frames = f;
                }
            }
        }

        let requested = self
            .duration_sec
            .map(|d| (d * rate as f64).round() as usize)
            .unwrap_or(0);
        let raw_frames = if requested > 0 {
            requested.max(samples_per_frame)
        } else if max_source_frames > 0 {
            max_source_frames.max(samples_per_frame)
        } else {
            samples_per_frame
        };

        let temporal_units = raw_frames.div_ceil(samples_per_frame).max(1);
        let total_frames = temporal_units * samples_per_frame;
        let duration_sec = ((total_frames as f64 / rate as f64) * 1000.0).round() / 1000.0;

        let mut bed_audio = wav::fit(decoded_bed.as_ref(), bed_ch, rate, total_frames)?;
        wav::gain(&mut bed_audio, self.bed.gain_db);

        let mut object_audio = Vec::with_capacity(self.objects.len());
        for (idx, obj) in self.objects.iter().enumerate() {
            let mut mono = wav::fit(decoded_objs[idx].as_ref(), 1, rate, total_frames)?;
            wav::gain(&mut mono, obj.gain_db);
            object_audio.push(mono.remove(0));
        }

        Ok(Prepared {
            bed_channels: bed_ch,
            total_channels: total_ch,
            profile,
            sample_rate: rate,
            samples_per_frame,
            temporal_units,
            total_frames,
            duration_sec,
            bed_audio,
            object_audio,
        })
    }
}

/// Convert ADM/IAMF polar coordinates (az deg, el deg, distance) to ADM Cartesian (X, Y, Z).
pub fn polar_to_cartesian(azimuth_deg: f64, elevation_deg: f64, distance: f64) -> (f32, f32, f32) {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let d = distance.max(0.0);
    let cos_el = el.cos();
    let x = (-d * cos_el * az.sin()) as f32;
    let y = (d * cos_el * az.cos()) as f32;
    let z = (d * el.sin()) as f32;
    (x, y, z)
}

/// Evaluate an object's polar position at time `t_sec` across sorted keyframes (STEP / LINEAR / INTER_BEZIER).
pub fn evaluate_trajectory(kfs: &[Keyframe], t_sec: f64) -> (f64, f64, f64, f64) {
    if kfs.is_empty() {
        return (0.0, 0.0, 1.0, 0.0);
    }
    if t_sec <= kfs[0].time_sec || kfs.len() == 1 {
        let k = &kfs[0];
        return (k.azimuth_deg, k.elevation_deg, k.distance, k.spread);
    }
    let last = kfs.last().unwrap();
    if t_sec >= last.time_sec {
        return (last.azimuth_deg, last.elevation_deg, last.distance, last.spread);
    }

    let mut idx = 0usize;
    while idx + 1 < kfs.len() && kfs[idx + 1].time_sec <= t_sec {
        idx += 1;
    }
    let prev = &kfs[idx];
    let next = &kfs[idx + 1];
    let span = (next.time_sec - prev.time_sec).max(1e-9);
    let u = ((t_sec - prev.time_sec) / span).clamp(0.0, 1.0);

    match next.interpolation {
        Interpolation::Step => (prev.azimuth_deg, prev.elevation_deg, prev.distance, prev.spread),
        Interpolation::Linear => (
            prev.azimuth_deg + (next.azimuth_deg - prev.azimuth_deg) * u,
            prev.elevation_deg + (next.elevation_deg - prev.elevation_deg) * u,
            prev.distance + (next.distance - prev.distance) * u,
            prev.spread + (next.spread - prev.spread) * u,
        ),
        Interpolation::Bezier => {
            let ct = next.control_point_time.clamp(0.05, 0.95);
            let s = bezier_time_param(ct, u);
            let om = 1.0 - s;
            let cp_az = next
                .control_point_azimuth_deg
                .unwrap_or((prev.azimuth_deg + next.azimuth_deg) * 0.5);
            let cp_el = next
                .control_point_elevation_deg
                .unwrap_or((prev.elevation_deg + next.elevation_deg) * 0.5);
            let az = om * om * prev.azimuth_deg + 2.0 * om * s * cp_az + s * s * next.azimuth_deg;
            let el =
                om * om * prev.elevation_deg + 2.0 * om * s * cp_el + s * s * next.elevation_deg;
            let dist = prev.distance + (next.distance - prev.distance) * u;
            let spread = prev.spread + (next.spread - prev.spread) * u;
            (az, el, dist, spread)
        }
    }
}

fn bezier_time_param(ct: f64, t: f64) -> f64 {
    let a = 1.0 - 2.0 * ct;
    let b = 2.0 * ct;
    if a.abs() < 1e-6 {
        return t;
    }
    let disc = (b * b + 4.0 * a * t).max(0.0).sqrt();
    ((-b + disc) / (2.0 * a)).clamp(0.0, 1.0)
}
