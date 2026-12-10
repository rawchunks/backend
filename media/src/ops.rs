use crate::image::{load_still_as_yuv420, normalize_image_file, save_yuv_as_jpeg};
use crate::mp4::{parse_mp3_bytes, Mp4Muxer, Mp4Reader};
use crate::openh264::{Decoder, EncodeConfig, Encoder, YuvFrame};
use crate::yuv::{
    apply_eq_inplace, apply_zoom_punch, extract_gray_plane, fit_even_dims, scale_crop_fill,
    scale_fit, xfade_frames,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeOutput {
    pub duration_sec: f64,
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
}

pub fn cmd_probe(in_path: &Path) -> Result<ProbeOutput, String> {
    let reader = Mp4Reader::open(in_path)?;
    let v = &reader.meta.video;
    Ok(ProbeOutput {
        duration_sec: round3(v.duration_sec),
        frames: v.samples.len(),
        width: v.width,
        height: v.height,
        fps: round3(v.fps),
        has_audio: reader.meta.has_audio,
    })
}

/// Streaming H.264 decoder over an MP4 file starting from a keyframe at or before `start_sample`.
struct VideoStreamDecoder {
    reader: Mp4Reader,
    decoder: Decoder,
    next_sample: usize,
    end_sample: usize,
    sent_param_sets: bool,
    flushed: bool,
    pending: VecDeque<(f64, YuvFrame)>,
    emitted_count: usize,
    base_pts_sec: f64,
}

impl VideoStreamDecoder {
    fn open(path: &Path, start_sec: f64) -> Result<Self, String> {
        let reader = Mp4Reader::open(path)?;
        let decoder = Decoder::new()?;
        let target_idx = reader.meta.video.sample_index_for_sec(start_sec);
        let kf = reader.meta.video.keyframe_at_or_before(target_idx);
        let base_pts_sec = reader.meta.video.sample_pts_sec(kf);
        let end_sample = reader.meta.video.samples.len();
        Ok(Self {
            reader,
            decoder,
            next_sample: kf,
            end_sample,
            sent_param_sets: false,
            flushed: false,
            pending: VecDeque::new(),
            emitted_count: 0,
            base_pts_sec,
        })
    }

    fn next_frame(&mut self) -> Result<Option<(f64, YuvFrame)>, String> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Ok(Some(item));
            }
            if self.next_sample < self.end_sample {
                let idx = self.next_sample;
                self.next_sample += 1;
                let pts_sec = self.reader.meta.video.sample_pts_sec(idx);
                let tag = ((pts_sec * 1_000_000.0).round() as u64) + 1;
                let mut annexb = if !self.sent_param_sets {
                    self.sent_param_sets = true;
                    self.reader.meta.video.sps_pps_annexb()
                } else {
                    Vec::new()
                };
                annexb.extend_from_slice(&self.reader.read_sample_annexb(idx)?);
                if let Some(frame) = self.decoder.decode_annexb(&annexb, tag)? {
                    let t = self.resolve_pts(&frame);
                    return Ok(Some((t, frame)));
                }
                continue;
            }
            if !self.flushed {
                self.flushed = true;
                for frame in self.decoder.flush() {
                    let t = self.resolve_pts(&frame);
                    self.pending.push_back((t, frame));
                }
                if let Some(item) = self.pending.pop_front() {
                    return Ok(Some(item));
                }
            }
            return Ok(None);
        }
    }

    fn resolve_pts(&mut self, frame: &YuvFrame) -> f64 {
        let idx = self.emitted_count;
        self.emitted_count += 1;
        let max_valid_us = ((self.reader.meta.video.duration_sec + 5.0) * 1_000_000.0) as u64;
        if frame.pts > 0 && frame.pts <= max_valid_us + 1 {
            ((frame.pts - 1) as f64) / 1_000_000.0
        } else {
            let fps = self.reader.meta.video.fps.max(1.0);
            self.base_pts_sec + (idx as f64) / fps
        }
    }
}

pub fn cmd_frame(in_path: &Path, at_sec: f64, out_path: &Path) -> Result<(), String> {
    let target = at_sec.max(0.0);
    let mut stream = VideoStreamDecoder::open(in_path, target)?;
    let mut last: Option<YuvFrame> = None;
    let mut chosen: Option<YuvFrame> = None;

    while let Some((t, frame)) = stream.next_frame()? {
        if t + 0.002 >= target {
            chosen = Some(frame);
            break;
        }
        last = Some(frame);
    }

    let frame = chosen
        .or(last)
        .ok_or_else(|| format!("Failed to decode any frame from {}", in_path.display()))?;
    save_yuv_as_jpeg(&frame, None, None, 92, out_path)
}

pub fn cmd_normalize_image(
    in_path: &Path,
    mode: &str,
    max_edge: u32,
    grid: u32,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<(), String> {
    normalize_image_file(in_path, mode, max_edge, grid, width, height, out_path)
}

pub fn cmd_carry(
    in_path: &Path,
    start_sec: f64,
    frames: usize,
    fps: u32,
    out_path: &Path,
) -> Result<(), String> {
    if frames == 0 {
        return Err("carry requires frames >= 1".into());
    }
    let fps = fps.max(1);
    let start = start_sec.max(0.0);
    let mut stream = VideoStreamDecoder::open(in_path, start)?;
    let src_w = (stream.reader.meta.video.width as usize & !1).max(2);
    let src_h = (stream.reader.meta.video.height as usize & !1).max(2);

    let bitrate = if src_w >= 1920 { 14_000_000 } else { 10_000_000 };
    let cfg = EncodeConfig {
        width: src_w,
        height: src_h,
        fps: fps as f32,
        target_bitrate_bps: bitrate,
        max_bitrate_bps: (bitrate * 3) / 2,
        gop_frames: (fps * 2).max(frames as u32),
        min_qp: 10,
        max_qp: 22,
        high_complexity: true,
    };
    let mut encoder = Encoder::new(&cfg)?;
    let timescale = fps * 1000;
    let mut muxer = Mp4Muxer::new(src_w as u32, src_h as u32, timescale);
    if let Ok(ps) = encoder.encode_parameter_sets() {
        for nal in &ps {
            if !nal.is_empty() {
                match nal[0] & 0x1F {
                    7 if muxer.sps.is_empty() => muxer.sps = nal.clone(),
                    8 if muxer.pps.is_empty() => muxer.pps = nal.clone(),
                    _ => {}
                }
            }
        }
    }

    let mut prev: Option<(f64, YuvFrame)> = None;
    let mut curr: Option<(f64, YuvFrame)> = stream.next_frame()?;
    let mut eof = curr.is_none();

    for k in 0..frames {
        let t_src = start + (k as f64) / (fps as f64);
        while !eof {
            if let Some((ct, _)) = &curr {
                if *ct + 0.002 >= t_src {
                    break;
                }
            }
            prev = curr.take();
            curr = stream.next_frame()?;
            if curr.is_none() {
                eof = true;
                break;
            }
        }

        let picked = match (&prev, &curr) {
            (Some((pt, pf)), Some((ct, cf))) => {
                if (t_src - *pt).abs() < (*ct - t_src).abs() {
                    pf
                } else {
                    cf
                }
            }
            (None, Some((_, cf))) => cf,
            (Some((_, pf)), None) => pf,
            (None, None) => return Err("carry source MP4 produced zero decodable frames".into()),
        };

        let sized = if picked.width == src_w && picked.height == src_h {
            picked.clone()
        } else {
            scale_crop_fill(picked, src_w, src_h)
        };
        let encoded = encoder.encode(&sized, k == 0)?;
        muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
    }

    muxer.write_to_file(out_path)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// probe-clip (single-pass Critic + Producer probe)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraySpec {
    pub out_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub fps: Option<f64>,
    pub single_at_sec: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThumbSpec {
    pub out_path: PathBuf,
    pub at_sec: f64,
    pub max_width: usize,
    pub max_height: Option<usize>,
    pub quality: Option<u8>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxySpec {
    pub out_path: PathBuf,
    pub max_width: usize,
    pub max_height: usize,
    pub fps: u32,
    pub bitrate_kbps: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeClipSpec {
    pub gray: Option<GraySpec>,
    pub start_thumb: Option<ThumbSpec>,
    pub mid_thumb: Option<ThumbSpec>,
    #[serde(default)]
    pub stills: Vec<ThumbSpec>,
    pub proxy: Option<ProxySpec>,
}

pub fn cmd_probe_clip(in_path: &Path, spec: &ProbeClipSpec) -> Result<ProbeOutput, String> {
    let mut stream = VideoStreamDecoder::open(in_path, 0.0)?;
    let meta_out = ProbeOutput {
        duration_sec: round3(stream.reader.meta.video.duration_sec),
        frames: stream.reader.meta.video.samples.len(),
        width: stream.reader.meta.video.width,
        height: stream.reader.meta.video.height,
        fps: round3(stream.reader.meta.video.fps),
        has_audio: stream.reader.meta.has_audio,
    };

    let mut gray_writer = match &spec.gray {
        Some(g) => Some(BufWriter::new(
            File::create(&g.out_path)
                .map_err(|e| format!("create {}: {e}", g.out_path.display()))?,
        )),
        None => None,
    };
    let mut gray_single_done = false;
    let mut gray_next_idx = 0usize;

    let mut start_done = spec.start_thumb.is_none();
    let mut mid_done = spec.mid_thumb.is_none();
    let mut stills_done = vec![false; spec.stills.len()];

    let mut proxy_ctx = if let Some(p) = &spec.proxy {
        let (pw, ph) = fit_even_dims(
            stream.reader.meta.video.width as usize,
            stream.reader.meta.video.height as usize,
            p.max_width,
            p.max_height,
        );
        let fps = p.fps.max(1);
        let kbps = p.bitrate_kbps.unwrap_or(650).max(200) as i32;
        let cfg = EncodeConfig {
            width: pw,
            height: ph,
            fps: fps as f32,
            target_bitrate_bps: kbps * 1000,
            max_bitrate_bps: kbps * 1500,
            gop_frames: fps * 2,
            min_qp: 18,
            max_qp: 38,
            high_complexity: false,
        };
        let mut enc = Encoder::new(&cfg)?;
        let mut mux = Mp4Muxer::new(pw as u32, ph as u32, fps * 1000);
        if let Ok(ps) = enc.encode_parameter_sets() {
            for nal in &ps {
                if !nal.is_empty() {
                    match nal[0] & 0x1F {
                        7 if mux.sps.is_empty() => mux.sps = nal.clone(),
                        8 if mux.pps.is_empty() => mux.pps = nal.clone(),
                        _ => {}
                    }
                }
            }
        }
        Some((enc, mux, pw, ph, fps, 0usize, p.out_path.clone()))
    } else {
        None
    };

    let gray_is_continuous = spec
        .gray
        .as_ref()
        .map(|g| g.single_at_sec.is_none())
        .unwrap_or(false);

    let mut last_frame: Option<YuvFrame> = None;

    while let Some((t, frame)) = stream.next_frame()? {
        if let (Some(g), Some(gw)) = (&spec.gray, &mut gray_writer) {
            if let Some(single_ts) = g.single_at_sec {
                if !gray_single_done && t + 0.002 >= single_ts {
                    let buf = extract_gray_plane(&frame, g.width, g.height);
                    gw.write_all(&buf).map_err(|e| e.to_string())?;
                    gray_single_done = true;
                }
            } else {
                let gfps = g.fps.unwrap_or(12.0).max(1.0);
                let max_gray = ((meta_out.duration_sec * gfps).ceil() as usize).saturating_add(4);
                while gray_next_idx < max_gray && (gray_next_idx as f64) / gfps <= t + 0.002 {
                    let buf = extract_gray_plane(&frame, g.width, g.height);
                    gw.write_all(&buf).map_err(|e| e.to_string())?;
                    gray_next_idx += 1;
                }
            }
        }

        if let Some(st) = &spec.start_thumb {
            if !start_done && t + 0.002 >= st.at_sec {
                save_yuv_as_jpeg(
                    &frame,
                    Some(st.max_width),
                    st.max_height,
                    st.quality.unwrap_or(78),
                    &st.out_path,
                )?;
                start_done = true;
            }
        }

        if let Some(mt) = &spec.mid_thumb {
            if !mid_done && t + 0.002 >= mt.at_sec {
                save_yuv_as_jpeg(
                    &frame,
                    Some(mt.max_width),
                    mt.max_height,
                    mt.quality.unwrap_or(78),
                    &mt.out_path,
                )?;
                mid_done = true;
            }
        }

        for (i, st) in spec.stills.iter().enumerate() {
            if !stills_done[i] && t + 0.002 >= st.at_sec {
                save_yuv_as_jpeg(
                    &frame,
                    Some(st.max_width),
                    st.max_height,
                    st.quality.unwrap_or(92),
                    &st.out_path,
                )?;
                stills_done[i] = true;
            }
        }

        if let Some((enc, mux, pw, ph, pfps, next_k, _)) = &mut proxy_ctx {
            let max_proxy = ((meta_out.duration_sec * (*pfps as f64)).ceil() as usize).saturating_add(4);
            while *next_k < max_proxy && (*next_k as f64) / (*pfps as f64) <= t + 0.002 {
                let scaled = scale_fit(&frame, *pw, *ph);
                let encoded = enc.encode(&scaled, *next_k == 0)?;
                mux.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
                *next_k += 1;
            }
        }

        last_frame = Some(frame);

        // Early exit if nothing continuous needs remaining frames
        if !gray_is_continuous
            && proxy_ctx.is_none()
            && (spec.gray.is_none() || gray_single_done)
            && start_done
            && mid_done
            && stills_done.iter().all(|&d| d)
        {
            break;
        }
    }

    if let Some(lf) = &last_frame {
        if let (Some(g), Some(gw)) = (&spec.gray, &mut gray_writer) {
            if g.single_at_sec.is_some() && !gray_single_done {
                let buf = extract_gray_plane(lf, g.width, g.height);
                gw.write_all(&buf).map_err(|e| e.to_string())?;
            }
        }
        if let Some(st) = &spec.start_thumb {
            if !start_done {
                save_yuv_as_jpeg(
                    lf,
                    Some(st.max_width),
                    st.max_height,
                    st.quality.unwrap_or(78),
                    &st.out_path,
                )?;
            }
        }
        if let Some(mt) = &spec.mid_thumb {
            if !mid_done {
                save_yuv_as_jpeg(
                    lf,
                    Some(mt.max_width),
                    mt.max_height,
                    mt.quality.unwrap_or(78),
                    &mt.out_path,
                )?;
            }
        }
        for (i, st) in spec.stills.iter().enumerate() {
            if !stills_done[i] {
                save_yuv_as_jpeg(
                    lf,
                    Some(st.max_width),
                    st.max_height,
                    st.quality.unwrap_or(92),
                    &st.out_path,
                )?;
            }
        }
    }

    if let Some(mut gw) = gray_writer {
        gw.flush().map_err(|e| e.to_string())?;
    }
    if let Some((_, mux, _, _, _, _, out_path)) = proxy_ctx {
        if !mux.video_samples.is_empty() {
            mux.write_to_file(&out_path)?;
        }
    }

    Ok(meta_out)
}

// ---------------------------------------------------------------------------
// normalize-segment / still-to-mp4 / black-mp4
// ---------------------------------------------------------------------------

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct GradeSpec {
    pub brightness: f64,
    pub contrast: f64,
    pub saturation: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizeSegmentSpec {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub trim_in_sec: f64,
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub frames: usize,
    #[serde(default = "default_one")]
    pub speed_factor: f64,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub gop_frames: u32,
    #[serde(default)]
    pub punch: bool,
    #[serde(default)]
    pub accent: String,
    #[serde(default)]
    pub accent_hits_sec: Vec<f64>,
    pub grade: Option<GradeSpec>,
}

fn default_one() -> f64 {
    1.0
}

fn build_uniform_encoder(
    width: usize,
    height: usize,
    fps: u32,
    target_kbps: u32,
    max_kbps: u32,
    gop_frames: u32,
) -> Result<(Encoder, Mp4Muxer), String> {
    let fps = fps.max(1);
    let target_bps = (target_kbps.max(400) as i32) * 1000;
    let max_bps = (max_kbps.max(target_kbps) as i32) * 1000;
    let cfg = EncodeConfig {
        width,
        height,
        fps: fps as f32,
        target_bitrate_bps: target_bps,
        max_bitrate_bps: max_bps,
        gop_frames: gop_frames.max(fps),
        min_qp: 14,
        max_qp: 34,
        high_complexity: true,
    };
    let mut enc = Encoder::new(&cfg)?;
    let mut mux = Mp4Muxer::new(width as u32, height as u32, fps * 1000);
    if let Ok(ps) = enc.encode_parameter_sets() {
        for nal in &ps {
            if !nal.is_empty() {
                match nal[0] & 0x1F {
                    7 if mux.sps.is_empty() => mux.sps = nal.clone(),
                    8 if mux.pps.is_empty() => mux.pps = nal.clone(),
                    _ => {}
                }
            }
        }
    }
    Ok((enc, mux))
}

pub fn cmd_normalize_segment(spec: &NormalizeSegmentSpec) -> Result<(), String> {
    if spec.frames == 0 {
        return Err("normalize-segment requires frames >= 1".into());
    }
    let fps = spec.fps.max(1);
    let speed = spec.speed_factor.clamp(0.5, 2.0);
    let trim_in = spec.trim_in_sec.max(0.0);
    let target_dur = ((spec.frames as f64) / (fps as f64)).max(0.5);

    let mut stream = VideoStreamDecoder::open(&spec.input_path, trim_in)?;
    let (mut encoder, mut muxer) = build_uniform_encoder(
        spec.width,
        spec.height,
        fps,
        spec.target_bitrate_kbps,
        spec.max_bitrate_kbps,
        spec.gop_frames,
    )?;

    let mut prev: Option<(f64, YuvFrame)> = None;
    let mut curr: Option<(f64, YuvFrame)> = stream.next_frame()?;
    let mut eof = curr.is_none();

    for out_idx in 0..spec.frames {
        let t_out = (out_idx as f64) / (fps as f64);
        let t_src = trim_in + t_out * speed;

        while !eof {
            if let Some((ct, _)) = &curr {
                if *ct + 0.002 >= t_src {
                    break;
                }
            }
            prev = curr.take();
            curr = stream.next_frame()?;
            if curr.is_none() {
                eof = true;
                break;
            }
        }

        let base = match (&prev, &curr) {
            (Some((pt, pf)), Some((ct, cf))) => {
                if (t_src - *pt).abs() < (*ct - t_src).abs() {
                    pf
                } else {
                    cf
                }
            }
            (None, Some((_, cf))) => cf,
            (Some((_, pf)), None) => pf, // tpad=stop_mode=clone
            (None, None) => return Err("normalize-segment decoded zero frames".into()),
        };

        let mut frame = if base.width == spec.width && base.height == spec.height {
            base.clone()
        } else {
            scale_crop_fill(base, spec.width, spec.height)
        };

        if spec.punch && out_idx < 6 {
            let zoom = 1.08 - 0.08 * (out_idx as f64) / 6.0;
            frame = apply_zoom_punch(&frame, zoom);
        }

        let mut brightness = 0.0f64;
        let mut contrast = 1.0f64;
        let mut saturation = 1.0f64;

        if spec.accent == "ramp" {
            let frac = (t_out / target_dur).clamp(0.0, 1.0);
            contrast *= 1.0 + 0.12 * frac;
            saturation *= 1.0 + 0.18 * frac;
        } else if spec.accent == "pulse" || spec.accent == "strobe" {
            let amp = if spec.accent == "strobe" { 0.14 } else { 0.08 };
            for &hit_t in &spec.accent_hits_sec {
                if t_out >= hit_t && t_out <= hit_t + 0.083 {
                    brightness += amp;
                }
            }
        }

        if let Some(g) = &spec.grade {
            brightness += g.brightness.clamp(-0.12, 0.12);
            contrast *= g.contrast.clamp(0.88, 1.15);
            saturation *= g.saturation.clamp(0.85, 1.20);
        }

        apply_eq_inplace(&mut frame, brightness, contrast, saturation);

        let encoded = encoder.encode(&frame, out_idx == 0)?;
        muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
    }

    muxer.write_to_file(&spec.output_path)?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StillToMp4Spec {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub frames: usize,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub gop_frames: u32,
}

pub fn cmd_still_to_mp4(spec: &StillToMp4Spec) -> Result<(), String> {
    let frame = load_still_as_yuv420(&spec.input_path, spec.width, spec.height)?;
    let (mut encoder, mut muxer) = build_uniform_encoder(
        spec.width,
        spec.height,
        spec.fps,
        spec.target_bitrate_kbps,
        spec.max_bitrate_kbps,
        spec.gop_frames,
    )?;
    for i in 0..spec.frames.max(1) {
        let encoded = encoder.encode(&frame, i == 0)?;
        muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
    }
    muxer.write_to_file(&spec.output_path)?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlackMp4Spec {
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub frames: usize,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub gop_frames: u32,
}

pub fn cmd_black_mp4(spec: &BlackMp4Spec) -> Result<(), String> {
    let frame = YuvFrame::black(spec.width, spec.height);
    let (mut encoder, mut muxer) = build_uniform_encoder(
        spec.width,
        spec.height,
        spec.fps,
        spec.target_bitrate_kbps,
        spec.max_bitrate_kbps,
        spec.gop_frames,
    )?;
    for i in 0..spec.frames.max(1) {
        let encoded = encoder.encode(&frame, i == 0)?;
        muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
    }
    muxer.write_to_file(&spec.output_path)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// join (lossless H.264 bitstream-copy concat OR decoded YUV420p xfade + MP3 mux)
// ---------------------------------------------------------------------------

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct JoinSegmentSpec {
    pub path: PathBuf,
    #[serde(default)]
    pub _frames: usize,
    pub transition: Option<String>,
    #[serde(default)]
    pub transition_frames: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JoinSpec {
    pub segments: Vec<JoinSegmentSpec>,
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub gop_frames: u32,
    pub audio_mp3_path: Option<PathBuf>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JoinOutput {
    pub duration_sec: f64,
    pub frames: usize,
}

fn attach_audio_if_present(muxer: &mut Mp4Muxer, audio_mp3_path: Option<&Path>) -> Result<(), String> {
    let Some(path) = audio_mp3_path else {
        return Ok(());
    };
    let bytes = std::fs::read(path).map_err(|e| format!("read audio {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Ok(());
    }
    let track = parse_mp3_bytes(&bytes)?;
    muxer.set_audio_mp3(track);
    Ok(())
}

fn try_lossless_concat(spec: &JoinSpec) -> Result<Option<JoinOutput>, String> {
    let mut readers = Vec::with_capacity(spec.segments.len());
    for seg in &spec.segments {
        readers.push(Mp4Reader::open(&seg.path)?);
    }
    let first = &readers[0].meta.video;
    if first.raw_avcc.is_empty() || first.nal_length_size != 4 {
        return Ok(None);
    }
    for r in &readers[1..] {
        let v = &r.meta.video;
        if v.width != first.width
            || v.height != first.height
            || v.timescale != first.timescale
            || v.raw_avcc != first.raw_avcc
            || v.nal_length_size != 4
        {
            return Ok(None);
        }
    }

    let mut muxer = Mp4Muxer::new(first.width, first.height, first.timescale);
    muxer.raw_avcc = Some(first.raw_avcc.clone());
    for r in &mut readers {
        let count = r.meta.video.samples.len();
        for i in 0..count {
            let entry = r.meta.video.samples[i].clone();
            let raw = r.read_sample(i)?;
            muxer.push_raw_avcc_sample(raw, entry.duration, entry.is_sync);
        }
    }
    attach_audio_if_present(&mut muxer, spec.audio_mp3_path.as_deref())?;
    let (dur_sec, total_frames) = muxer.write_to_file(&spec.output_path)?;
    Ok(Some(JoinOutput {
        duration_sec: round3(dur_sec),
        frames: total_frames,
    }))
}

pub fn cmd_join(spec: &JoinSpec) -> Result<JoinOutput, String> {
    if spec.segments.is_empty() {
        return Err("join requires at least one segment".into());
    }

    let has_xfade = spec
        .segments
        .iter()
        .skip(1)
        .any(|s| s.transition.is_some() && s.transition_frames >= 2);

    if !has_xfade {
        if let Some(res) = try_lossless_concat(spec)? {
            return Ok(res);
        }
    }

    // Decoded YUV420p xfade / re-encode path with streaming ring buffer
    let fps = spec.fps.max(1);
    let (mut encoder, mut muxer) = build_uniform_encoder(
        spec.width,
        spec.height,
        fps,
        spec.target_bitrate_kbps,
        spec.max_bitrate_kbps,
        spec.gop_frames,
    )?;

    // Measure exact frame count per segment from MP4 header
    let mut seg_counts = Vec::with_capacity(spec.segments.len());
    for seg in &spec.segments {
        let r = Mp4Reader::open(&seg.path)?;
        let count = r.meta.video.samples.len();
        if count == 0 {
            return Err(format!("Segment has zero frames: {}", seg.path.display()));
        }
        seg_counts.push(count);
    }

    // Precompute safe overlap frame count before each segment i >= 1
    let mut overlaps = vec![0usize; spec.segments.len()];
    let mut running_frames = seg_counts[0];
    for i in 1..spec.segments.len() {
        let seg = &spec.segments[i];
        if seg.transition.is_some() && seg.transition_frames >= 2 {
            let max_o = (running_frames / 4).min(seg_counts[i] / 4);
            let o = seg.transition_frames.min(max_o);
            if o >= 2 {
                overlaps[i] = o;
                running_frames = running_frames.saturating_sub(o) + seg_counts[i];
                continue;
            }
        }
        running_frames += seg_counts[i];
    }

    let mut tail_buf: VecDeque<YuvFrame> = VecDeque::new();
    let mut emitted_frames = 0usize;

    for i in 0..spec.segments.len() {
        let in_overlap = overlaps[i];
        let out_overlap = if i + 1 < spec.segments.len() {
            overlaps[i + 1]
        } else {
            0
        };
        let tx_name = spec.segments[i]
            .transition
            .as_deref()
            .unwrap_or("fade");

        let mut stream = VideoStreamDecoder::open(&spec.segments[i].path, 0.0)?;
        let mut prev_overlap_frames: Vec<YuvFrame> = Vec::with_capacity(in_overlap);
        if in_overlap > 0 {
            while tail_buf.len() > in_overlap {
                let f = tail_buf.pop_front().unwrap();
                let encoded = encoder.encode(&f, emitted_frames == 0)?;
                muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
                emitted_frames += 1;
            }
            while let Some(f) = tail_buf.pop_front() {
                prev_overlap_frames.push(f);
            }
        } else {
            while let Some(f) = tail_buf.pop_front() {
                let encoded = encoder.encode(&f, emitted_frames == 0)?;
                muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
                emitted_frames += 1;
            }
        }

        let actual_in = prev_overlap_frames.len();
        let mut seg_idx = 0usize;
        while let Some((_, raw_frame)) = stream.next_frame()? {
            let frame = if raw_frame.width == spec.width && raw_frame.height == spec.height {
                raw_frame
            } else {
                scale_crop_fill(&raw_frame, spec.width, spec.height)
            };

            let out_frame = if seg_idx < actual_in {
                let p = ((seg_idx + 1) as f64) / ((actual_in + 1) as f64);
                xfade_frames(&prev_overlap_frames[seg_idx], &frame, tx_name, p)
            } else {
                frame
            };
            seg_idx += 1;

            tail_buf.push_back(out_frame);
            while tail_buf.len() > out_overlap {
                let ready = tail_buf.pop_front().unwrap();
                let encoded = encoder.encode(&ready, emitted_frames == 0)?;
                muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
                emitted_frames += 1;
            }
        }
    }

    while let Some(ready) = tail_buf.pop_front() {
        let encoded = encoder.encode(&ready, emitted_frames == 0)?;
        muxer.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
        emitted_frames += 1;
    }

    attach_audio_if_present(&mut muxer, spec.audio_mp3_path.as_deref())?;
    let (dur_sec, total_frames) = muxer.write_to_file(&spec.output_path)?;
    Ok(JoinOutput {
        duration_sec: round3(dur_sec),
        frames: total_frames,
    })
}
