mod image;
mod mp4;
mod openh264;
mod ops;
mod yuv;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn load_json_arg(raw: &str) -> Result<String, String> {
    if let Some(file_path) = raw.strip_prefix('@') {
        std::fs::read_to_string(file_path)
            .map_err(|e| format!("read spec {file_path}: {e}"))
    } else {
        Ok(raw.to_string())
    }
}

fn require_flag<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args
                .get(i + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("Missing value for {name}"));
        }
        i += 1;
    }
    Err(format!("Missing required flag {name}"))
}

fn optional_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).map(|s| s.as_str());
        }
        i += 1;
    }
    None
}

fn run(args: &[String]) -> Result<(), String> {
    let cmd = args
        .first()
        .map(|s| s.as_str())
        .ok_or("Usage: media <probe|frame|normalize-image|carry|probe-clip|normalize-segment|still-to-mp4|black-mp4|join> ...")?;
    let rest = &args[1..];

    match cmd {
        "probe" => {
            let input = rest.first().ok_or("Usage: media probe <in.mp4>")?;
            let res = ops::cmd_probe(&PathBuf::from(input))?;
            println!("{}", serde_json::to_string(&res).map_err(|e| e.to_string())?);
        }
        "frame" => {
            let input = rest
                .first()
                .ok_or("Usage: media frame <in.mp4> --at <sec> --out <out.jpg>")?;
            let at: f64 = require_flag(rest, "--at")?
                .parse()
                .map_err(|_| "Invalid --at number")?;
            let out = PathBuf::from(require_flag(rest, "--out")?);
            ops::cmd_frame(&PathBuf::from(input), at, &out)?;
        }
        "normalize-image" => {
            let input = rest.first().ok_or("Usage: media normalize-image <in> ...")?;
            let mode = require_flag(rest, "--mode")?;
            let max_edge: u32 = optional_flag(rest, "--max-edge")
                .unwrap_or("1920")
                .parse()
                .map_err(|_| "Invalid --max-edge")?;
            let grid: u32 = optional_flag(rest, "--grid")
                .unwrap_or("16")
                .parse()
                .map_err(|_| "Invalid --grid")?;
            let width: u32 = optional_flag(rest, "--width")
                .unwrap_or("1360")
                .parse()
                .map_err(|_| "Invalid --width")?;
            let height: u32 = optional_flag(rest, "--height")
                .unwrap_or("768")
                .parse()
                .map_err(|_| "Invalid --height")?;
            let out = PathBuf::from(require_flag(rest, "--out")?);
            ops::cmd_normalize_image(
                &PathBuf::from(input),
                mode,
                max_edge,
                grid,
                width,
                height,
                &out,
            )?;
        }
        "carry" => {
            let input = rest.first().ok_or("Usage: media carry <in.mp4> ...")?;
            let start: f64 = require_flag(rest, "--start")?
                .parse()
                .map_err(|_| "Invalid --start")?;
            let frames: usize = require_flag(rest, "--frames")?
                .parse()
                .map_err(|_| "Invalid --frames")?;
            let fps: u32 = optional_flag(rest, "--fps")
                .unwrap_or("24")
                .parse()
                .map_err(|_| "Invalid --fps")?;
            let out = PathBuf::from(require_flag(rest, "--out")?);
            ops::cmd_carry(&PathBuf::from(input), start, frames, fps, &out)?;
        }
        "probe-clip" => {
            let input = rest
                .first()
                .ok_or("Usage: media probe-clip <in.mp4> --spec <json>")?;
            let raw_spec = load_json_arg(require_flag(rest, "--spec")?)?;
            let spec: ops::ProbeClipSpec =
                serde_json::from_str(&raw_spec).map_err(|e| format!("Invalid probe-clip spec: {e}"))?;
            let res = ops::cmd_probe_clip(&PathBuf::from(input), &spec)?;
            println!("{}", serde_json::to_string(&res).map_err(|e| e.to_string())?);
        }
        "normalize-segment" => {
            let raw_spec = load_json_arg(require_flag(rest, "--spec")?)?;
            let spec: ops::NormalizeSegmentSpec = serde_json::from_str(&raw_spec)
                .map_err(|e| format!("Invalid normalize-segment spec: {e}"))?;
            ops::cmd_normalize_segment(&spec)?;
        }
        "still-to-mp4" => {
            let raw_spec = load_json_arg(require_flag(rest, "--spec")?)?;
            let spec: ops::StillToMp4Spec = serde_json::from_str(&raw_spec)
                .map_err(|e| format!("Invalid still-to-mp4 spec: {e}"))?;
            ops::cmd_still_to_mp4(&spec)?;
        }
        "black-mp4" => {
            let raw_spec = load_json_arg(require_flag(rest, "--spec")?)?;
            let spec: ops::BlackMp4Spec = serde_json::from_str(&raw_spec)
                .map_err(|e| format!("Invalid black-mp4 spec: {e}"))?;
            ops::cmd_black_mp4(&spec)?;
        }
        "join" => {
            let raw_spec = load_json_arg(require_flag(rest, "--spec")?)?;
            let spec: ops::JoinSpec =
                serde_json::from_str(&raw_spec).map_err(|e| format!("Invalid join spec: {e}"))?;
            let res = ops::cmd_join(&spec)?;
            println!("{}", serde_json::to_string(&res).map_err(|e| e.to_string())?);
        }
        other => return Err(format!("Unknown subcommand: {other}")),
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::save_rgb_jpeg;
    use crate::mp4::{parse_mp3_bytes, Mp4Muxer, Mp4Reader};
    use crate::openh264::{EncodeConfig, Encoder};
    use crate::yuv::rgb_to_yuv420_bt709;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("rawchunks-media-test-{tag}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_synthetic_mp3_48k_192k(num_frames: usize) -> Vec<u8> {
        // MPEG-1 Layer III, 48kHz, 192kbps, stereo, no padding:
        // frame_len = 144 * 192000 / 48000 = 576 bytes
        let mut out = Vec::with_capacity(num_frames * 576);
        for f in 0..num_frames {
            let mut frame = vec![0u8; 576];
            frame[0] = 0xFF;
            frame[1] = 0xFB; // MPEG1, Layer III, no CRC
            frame[2] = 0xB4; // bitrate_idx=11 (192k), sr_idx=1 (48k), pad=0
            frame[3] = 0x00; // stereo
            frame[4] = (f & 0xFF) as u8;
            out.extend_from_slice(&frame);
        }
        out
    }

    fn make_color_mp4(path: &Path, width: usize, height: usize, frames: usize, color: [u8; 3]) {
        let cfg = EncodeConfig {
            width,
            height,
            fps: 24.0,
            target_bitrate_bps: 2_000_000,
            max_bitrate_bps: 3_000_000,
            gop_frames: 48,
            min_qp: 14,
            max_qp: 32,
            high_complexity: true,
        };
        let mut enc = Encoder::new(&cfg).expect("Cisco libopenh264 encoder init");
        let mut mux = Mp4Muxer::new(width as u32, height as u32, 24000);
        for i in 0..frames {
            let mut rgb = vec![0u8; width * height * 3];
            let shift = ((i * 3) % 36) as u8;
            for y in 0..height {
                for x in 0..width {
                    let off = (y * width + x) * 3;
                    let stripe = if ((x + i * 8) / 32) % 2 == 0 { 20 } else { 0 };
                    rgb[off] = color[0].saturating_add(shift).saturating_add(stripe);
                    rgb[off + 1] = color[1].saturating_add(stripe);
                    rgb[off + 2] = color[2].saturating_sub(shift / 3);
                }
            }
            let yuv = rgb_to_yuv420_bt709(&rgb, width, height);
            let encoded = enc.encode(&yuv, i == 0).expect("encode frame");
            mux.push_encoded_nalus(&encoded.nalus, 1000, encoded.is_keyframe);
        }
        mux.write_to_file(path).expect("write mp4");
    }

    #[test]
    fn end_to_end_openh264_mp4_mp3_probe_frame_carry_probe_clip_normalize_and_join() {
        let dir = test_dir("e2e");
        let seg_a = dir.join("seg_a.mp4");
        let seg_b = dir.join("seg_b.mp4");
        make_color_mp4(&seg_a, 320, 180, 24, [180, 40, 40]);
        make_color_mp4(&seg_b, 320, 180, 24, [40, 60, 180]);

        // 1. Verify +faststart (`moov` before `mdat`) and `colr` BT.709 box
        let raw_a = fs::read(&seg_a).unwrap();
        let moov_pos = raw_a.windows(4).position(|w| w == b"moov").expect("moov");
        let mdat_pos = raw_a.windows(4).position(|w| w == b"mdat").expect("mdat");
        assert!(moov_pos < mdat_pos, "MP4 must be +faststart (moov before mdat)");
        assert!(raw_a.windows(4).any(|w| w == b"colr"), "MP4 must include BT.709 colr");

        // 2. probe
        let p = ops::cmd_probe(&seg_a).unwrap();
        assert_eq!(p.width, 320);
        assert_eq!(p.height, 180);
        assert_eq!(p.frames, 24);
        assert!((p.duration_sec - 1.0).abs() < 0.02);
        assert!(!p.has_audio);

        // 3. frame extract
        let frame_jpg = dir.join("frame.jpg");
        ops::cmd_frame(&seg_a, 0.5, &frame_jpg).unwrap();
        let decoded_jpg = ::image::open(&frame_jpg).unwrap().to_rgb8();
        assert_eq!(decoded_jpg.dimensions(), (320, 180));
        // Reddish source frame should have R > B
        let px = decoded_jpg.get_pixel(160, 90);
        assert!(px[0] > px[2] + 50, "expected reddish pixel, got {:?}", px);

        // 4. normalize-image (assets & frames)
        let img_in = dir.join("upload.jpg");
        let img_rgb = vec![120u8; 600 * 400 * 3];
        save_rgb_jpeg(&img_rgb, 600, 400, 90, &img_in).unwrap();
        let img_asset = dir.join("norm_asset.jpg");
        ops::cmd_normalize_image(&img_in, "assets", 1920, 16, 1360, 768, &img_asset).unwrap();
        let asset_dims = ::image::open(&img_asset).unwrap().to_rgb8().dimensions();
        assert_eq!(asset_dims.0 % 16, 0);
        assert_eq!(asset_dims.1 % 16, 0);
        let img_frame = dir.join("norm_frame.jpg");
        ops::cmd_normalize_image(&img_in, "frames", 1920, 16, 640, 360, &img_frame).unwrap();
        assert_eq!(::image::open(&img_frame).unwrap().to_rgb8().dimensions(), (640, 360));

        // 5. carry
        let carry_mp4 = dir.join("carry.mp4");
        ops::cmd_carry(&seg_a, 0.25, 17, 24, &carry_mp4).unwrap();
        let cp = ops::cmd_probe(&carry_mp4).unwrap();
        assert_eq!(cp.frames, 17);
        assert_eq!(cp.width, 320);
        assert_eq!(cp.height, 180);

        // 6. probe-clip (gray + startThumb + midThumb + stills + proxy)
        let gray_path = dir.join("gray.raw");
        let st_path = dir.join("start.jpg");
        let mt_path = dir.join("mid.jpg");
        let still_path = dir.join("still0.jpg");
        let proxy_path = dir.join("proxy.mp4");
        let pc = ops::cmd_probe_clip(
            &seg_a,
            &ops::ProbeClipSpec {
                gray: Some(ops::GraySpec {
                    out_path: gray_path.clone(),
                    width: 64,
                    height: 36,
                    fps: Some(12.0),
                    single_at_sec: None,
                }),
                start_thumb: Some(ops::ThumbSpec {
                    out_path: st_path.clone(),
                    at_sec: 0.15,
                    max_width: 160,
                    max_height: Some(90),
                    quality: Some(78),
                }),
                mid_thumb: Some(ops::ThumbSpec {
                    out_path: mt_path.clone(),
                    at_sec: 0.5,
                    max_width: 160,
                    max_height: Some(90),
                    quality: Some(78),
                }),
                stills: vec![ops::ThumbSpec {
                    out_path: still_path.clone(),
                    at_sec: 0.4,
                    max_width: 320,
                    max_height: None,
                    quality: Some(90),
                }],
                proxy: Some(ops::ProxySpec {
                    out_path: proxy_path.clone(),
                    max_width: 160,
                    max_height: 90,
                    fps: 12,
                    bitrate_kbps: Some(400),
                }),
            },
        )
        .unwrap();
        assert_eq!(pc.frames, 24);
        let gray_bytes = fs::read(&gray_path).unwrap();
        assert!(gray_bytes.len() >= 64 * 36 * 10, "expected >=10 gray frames");
        assert!(fs::read(&st_path).unwrap().len() > 256);
        assert!(fs::read(&mt_path).unwrap().len() > 256);
        assert!(fs::read(&still_path).unwrap().len() > 256);
        let pp = ops::cmd_probe(&proxy_path).unwrap();
        assert_eq!(pp.width, 160);
        assert_eq!(pp.height, 90);
        assert!(pp.frames >= 10);

        // 7. normalize-segment (punch + ramp + grade + tpad clone)
        let norm_a = dir.join("norm_a.mp4");
        let norm_b = dir.join("norm_b.mp4");
        ops::cmd_normalize_segment(&ops::NormalizeSegmentSpec {
            input_path: seg_a.clone(),
            output_path: norm_a.clone(),
            trim_in_sec: 0.1,
            width: 320,
            height: 180,
            fps: 24,
            frames: 30, // longer than remaining 21.6f -> tests tpad frame clone!
            speed_factor: 1.0,
            target_bitrate_kbps: 1800,
            max_bitrate_kbps: 2400,
            gop_frames: 48,
            punch: true,
            accent: "ramp".into(),
            accent_hits_sec: vec![],
            grade: Some(ops::GradeSpec {
                brightness: 0.03,
                contrast: 1.05,
                saturation: 1.08,
            }),
        })
        .unwrap();
        assert_eq!(ops::cmd_probe(&norm_a).unwrap().frames, 30);

        ops::cmd_normalize_segment(&ops::NormalizeSegmentSpec {
            input_path: seg_b.clone(),
            output_path: norm_b.clone(),
            trim_in_sec: 0.0,
            width: 320,
            height: 180,
            fps: 24,
            frames: 30,
            speed_factor: 1.0,
            target_bitrate_kbps: 1800,
            max_bitrate_kbps: 2400,
            gop_frames: 48,
            punch: false,
            accent: "pulse".into(),
            accent_hits_sec: vec![0.4],
            grade: None,
        })
        .unwrap();

        // 8. still-to-mp4 & black-mp4
        let still_mp4 = dir.join("still.mp4");
        ops::cmd_still_to_mp4(&ops::StillToMp4Spec {
            input_path: img_frame.clone(),
            output_path: still_mp4.clone(),
            width: 320,
            height: 180,
            fps: 24,
            frames: 24,
            target_bitrate_kbps: 1800,
            max_bitrate_kbps: 2400,
            gop_frames: 48,
        })
        .unwrap();
        assert_eq!(ops::cmd_probe(&still_mp4).unwrap().frames, 24);

        let black_mp4 = dir.join("black.mp4");
        ops::cmd_black_mp4(&ops::BlackMp4Spec {
            output_path: black_mp4.clone(),
            width: 320,
            height: 180,
            fps: 24,
            frames: 24,
            target_bitrate_kbps: 1800,
            max_bitrate_kbps: 2400,
            gop_frames: 48,
        })
        .unwrap();
        assert_eq!(ops::cmd_probe(&black_mp4).unwrap().frames, 24);

        // 9. join lossless bitstream-copy concat + MP3-in-MP4 (0x6B) audio mux
        let mp3_path = dir.join("master.mp3");
        fs::write(&mp3_path, make_synthetic_mp3_48k_192k(200)).unwrap();
        let parsed_mp3 = parse_mp3_bytes(&fs::read(&mp3_path).unwrap()).unwrap();
        assert_eq!(parsed_mp3.object_type_indication, 0x6B);
        assert_eq!(parsed_mp3.sample_rate, 48000);
        assert_eq!(parsed_mp3.frames.len(), 200);

        let concat_mp4 = dir.join("concat.mp4");
        let c_out = ops::cmd_join(&ops::JoinSpec {
            segments: vec![
                ops::JoinSegmentSpec {
                    path: norm_a.clone(),
                    _frames: 30,
                    transition: None,
                    transition_frames: 0,
                },
                ops::JoinSegmentSpec {
                    path: norm_b.clone(),
                    _frames: 30,
                    transition: None,
                    transition_frames: 0,
                },
            ],
            output_path: concat_mp4.clone(),
            width: 320,
            height: 180,
            fps: 24,
            target_bitrate_kbps: 1800,
            max_bitrate_kbps: 2400,
            gop_frames: 48,
            audio_mp3_path: Some(mp3_path.clone()),
        })
        .unwrap();
        assert_eq!(c_out.frames, 60);
        let concat_probe = ops::cmd_probe(&concat_mp4).unwrap();
        assert_eq!(concat_probe.frames, 60);
        assert!(concat_probe.has_audio);
        let concat_bytes = fs::read(&concat_mp4).unwrap();
        assert!(concat_bytes.windows(4).any(|w| w == b"mp4a"));
        assert!(concat_bytes.windows(4).any(|w| w == b"esds"));
        // Verify esds contains MPEG-1 Audio OTI 0x6B (`0x04 0x0D 0x6B 0x15`)
        assert!(concat_bytes.windows(4).any(|w| w == [0x04, 0x0D, 0x6B, 0x15]));
        // Verify +faststart
        assert!(
            concat_bytes.windows(4).position(|w| w == b"moov").unwrap()
                < concat_bytes.windows(4).position(|w| w == b"mdat").unwrap()
        );
        // Verify lossless concat preserved exact avcC
        let r_a = Mp4Reader::open(&norm_a).unwrap();
        let r_c = Mp4Reader::open(&concat_mp4).unwrap();
        assert_eq!(r_a.meta.video.raw_avcc, r_c.meta.video.raw_avcc);

        // 10. join xfade (`fade`, `fadeblack`, `fadewhite`, `smoothleft`) + MP3 audio
        for tx in ["fade", "fadeblack", "fadewhite", "smoothleft"] {
            let xfade_mp4 = dir.join(format!("xfade_{tx}.mp4"));
            let x_out = ops::cmd_join(&ops::JoinSpec {
                segments: vec![
                    ops::JoinSegmentSpec {
                        path: norm_a.clone(),
                        _frames: 30,
                        transition: None,
                        transition_frames: 0,
                    },
                    ops::JoinSegmentSpec {
                        path: norm_b.clone(),
                        _frames: 30,
                        transition: Some(tx.into()),
                        transition_frames: 6,
                    },
                ],
                output_path: xfade_mp4.clone(),
                width: 320,
                height: 180,
                fps: 24,
                target_bitrate_kbps: 1800,
                max_bitrate_kbps: 2400,
                gop_frames: 48,
                audio_mp3_path: Some(mp3_path.clone()),
            })
            .unwrap();
            assert_eq!(x_out.frames, 54, "30 + 30 - 6 overlap = 54 frames for {tx}");
            let xp = ops::cmd_probe(&xfade_mp4).unwrap();
            assert_eq!(xp.frames, 54);
            assert!(xp.has_audio);

            // Verify transition pixel behavior at midpoint (frame 27 = 1.125s)
            if tx == "fadeblack" || tx == "fadewhite" {
                let mid_jpg = dir.join(format!("mid_{tx}.jpg"));
                ops::cmd_frame(&xfade_mp4, 26.5 / 24.0, &mid_jpg).unwrap();
                let m = ::image::open(&mid_jpg).unwrap().to_rgb8();
                let p = m.get_pixel(160, 90);
                let luma = (p[0] as u32 + p[1] as u32 + p[2] as u32) / 3;
                if tx == "fadeblack" {
                    assert!(luma < 80, "fadeblack midpoint should dip dark, got luma={luma} ({p:?})");
                } else {
                    assert!(luma > 180, "fadewhite midpoint should flash bright, got luma={luma} ({p:?})");
                }
            }
        }

        // Verify frame in middle of concat segment 2 decodes cleanly as bluish
        let b_jpg = dir.join("concat_b.jpg");
        ops::cmd_frame(&concat_mp4, 1.8, &b_jpg).unwrap();
        let b_img = ::image::open(&b_jpg).unwrap().to_rgb8();
        let b_px = b_img.get_pixel(160, 90);
        assert!(b_px[2] > b_px[0] + 50, "expected bluish pixel in seg 2, got {:?}", b_px);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn openh264_encodes_1080p_and_4k_resolutions() {
        let dir = test_dir("hd4k");
        for (w, h) in [(1920usize, 1080usize), (3840usize, 2160usize)] {
            let out = dir.join(format!("test_{w}x{h}.mp4"));
            ops::cmd_black_mp4(&ops::BlackMp4Spec {
                output_path: out.clone(),
                width: w,
                height: h,
                fps: 24,
                frames: 4,
                target_bitrate_kbps: if w >= 3840 { 12000 } else { 6000 },
                max_bitrate_kbps: if w >= 3840 { 14000 } else { 7800 },
                gop_frames: 48,
            })
            .unwrap_or_else(|e| panic!("failed {w}x{h}: {e}"));
            let p = ops::cmd_probe(&out).unwrap();
            assert_eq!(p.width as usize, w);
            assert_eq!(p.height as usize, h);
            assert_eq!(p.frames, 4);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
