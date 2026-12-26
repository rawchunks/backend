mod adm;
mod iamf;
mod render;
mod scene;
mod wav;

use serde::Serialize;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

use scene::Scene;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct IamfMeta {
    format: &'static str,
    profile: &'static str,
    codec: &'static str,
    channels: usize,
    bed_channels: usize,
    object_count: usize,
    sample_rate: u32,
    bit_depth: u16,
    duration_sec: f64,
    temporal_units: usize,
    bytes: usize,
    sha256: String,
    integrated_lufs: f64,
    digital_peak_dbfs: f64,
    true_peak_dbtp: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AdmMeta {
    format: &'static str,
    container: &'static str,
    channels: usize,
    bed_channels: usize,
    object_count: usize,
    sample_rate: u32,
    bit_depth: u16,
    duration_sec: f64,
    bytes: usize,
    sha256: String,
    axml_bytes: usize,
    chna_tracks: usize,
    integrated_lufs: f64,
    digital_peak_dbfs: f64,
    true_peak_dbtp: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BinauralMeta {
    format: &'static str,
    channels: usize,
    sample_rate: u32,
    bit_depth: u16,
    duration_sec: f64,
    bytes: usize,
    sha256: String,
    integrated_lufs: f64,
    digital_peak_dbfs: f64,
    true_peak_dbtp: f64,
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err("Usage: master <iamf|adm|binaural> [--in <scene.json>] --out <output>".to_string());
    }
    let command = args[1].as_str();
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" => {
                i += 1;
                in_path = Some(
                    args.get(i)
                        .ok_or_else(|| "Missing path after --in".to_string())?
                        .clone(),
                );
            }
            "--out" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "Missing path after --out".to_string())?
                        .clone(),
                );
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
        i += 1;
    }

    let out_file = out_path.ok_or_else(|| "--out <path> is required".to_string())?;
    let raw_json = match in_path {
        Some(p) => fs::read_to_string(&p).map_err(|e| format!("Failed to read {p}: {e}"))?,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("Failed to read stdin: {e}"))?;
            buf
        }
    };

    let scene: Scene =
        serde_json::from_str(&raw_json).map_err(|e| format!("Invalid scene JSON: {e}"))?;

    match command {
        "iamf" => {
            let out = iamf::encode(&scene)?;
            fs::write(&out_file, &out.mp4)
                .map_err(|e| format!("Failed to write {out_file}: {e}"))?;
            let meta = IamfMeta {
                format: "iamf-v2.0.0",
                profile: out.profile.as_str(),
                codec: out.codec.as_str(),
                channels: out.channels,
                bed_channels: out.bed_channels,
                object_count: out.object_count,
                sample_rate: out.sample_rate,
                bit_depth: out.bit_depth,
                duration_sec: out.duration_sec,
                temporal_units: out.temporal_units,
                bytes: out.mp4.len(),
                sha256: out.sha256,
                integrated_lufs: out.loudness.integrated_lufs,
                digital_peak_dbfs: out.loudness.digital_peak_dbfs,
                true_peak_dbtp: out.loudness.true_peak_dbtp,
            };
            let json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
            println!("{json}");
        }
        "adm" => {
            let out = adm::encode(&scene)?;
            fs::write(&out_file, &out.wav)
                .map_err(|e| format!("Failed to write {out_file}: {e}"))?;
            let meta = AdmMeta {
                format: "adm-bwf",
                container: out.container.as_str(),
                channels: out.channels,
                bed_channels: out.bed_channels,
                object_count: out.object_count,
                sample_rate: out.sample_rate,
                bit_depth: out.bit_depth,
                duration_sec: out.duration_sec,
                bytes: out.wav.len(),
                sha256: out.sha256,
                axml_bytes: out.axml_bytes,
                chna_tracks: out.chna_tracks,
                integrated_lufs: out.loudness.integrated_lufs,
                digital_peak_dbfs: out.loudness.digital_peak_dbfs,
                true_peak_dbtp: out.loudness.true_peak_dbtp,
            };
            let json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
            println!("{json}");
        }
        "binaural" => {
            let prepared = scene.prepare(false)?;
            let out = render::binaural(&scene, &prepared)?;
            fs::write(&out_file, &out.wav)
                .map_err(|e| format!("Failed to write {out_file}: {e}"))?;
            let meta = BinauralMeta {
                format: "binaural-wav",
                channels: 2,
                sample_rate: out.rate,
                bit_depth: out.bits,
                duration_sec: out.duration_sec,
                bytes: out.wav.len(),
                sha256: out.sha256,
                integrated_lufs: out.meter.lufs,
                digital_peak_dbfs: out.meter.peak,
                true_peak_dbtp: out.meter.true_peak,
            };
            let json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
            println!("{json}");
        }
        other => return Err(format!("Unknown subcommand: {other}")),
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use claxon::FlacReader;
    use opus_pure::OpusDecoder;
    use scene::{Bed, BedKind, Codec, Container, Filter, Interpolation, Keyframe, Object, Profile};
    use std::io::Cursor;

    fn make_harmonic_wav(rate: u32, channels: usize, duration_sec: f64, freqs: &[f64]) -> (Vec<Vec<f32>>, String) {
        let frames = (rate as f64 * duration_sec).round() as usize;
        let mut chs = vec![vec![0.0f32; frames]; channels];
        for (ci, ch) in chs.iter_mut().enumerate() {
            let phase_shift = (ci as f64) * 0.35;
            for (i, sample) in ch.iter_mut().enumerate() {
                let t = (i as f64) / (rate as f64);
                let mut acc = 0.0f64;
                for (fi, &freq) in freqs.iter().enumerate() {
                    let amp = 0.35 / ((fi + 1) as f64);
                    acc += amp * (2.0 * std::f64::consts::PI * freq * t + phase_shift).sin();
                }
                *sample = acc.clamp(-0.95, 0.95) as f32;
            }
        }
        let wav_bytes = wav::encode(&chs, rate, 24);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        (chs, b64)
    }

    fn read_uleb128(buf: &[u8], mut pos: usize) -> (u64, usize) {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = buf[pos];
            pos += 1;
            val |= ((byte & 0x7f) as u64) << shift;
            if (byte & 0x80) == 0 {
                return (val, pos);
            }
            shift += 7;
        }
    }

    fn find_box<'a>(buf: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
        let mut pos = 0usize;
        while pos + 8 <= buf.len() {
            let size = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            if size < 8 || pos + size > buf.len() {
                break;
            }
            if &buf[pos + 4..pos + 8] == target {
                return Some(&buf[pos + 8..pos + size]);
            }
            pos += size;
        }
        None
    }

    /// Extract (descriptor_obu_types, codec_config_decoder_config, substream_frames_by_id) directly from IAMF MP4.
    fn extract_iamf(mp4: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<Vec<Vec<u8>>>) {
        let moov = find_box(mp4, b"moov").expect("moov missing");
        let trak = find_box(moov, b"trak").expect("trak missing");
        let mdia = find_box(trak, b"mdia").expect("mdia missing");
        let minf = find_box(mdia, b"minf").expect("minf missing");
        let stbl = find_box(minf, b"stbl").expect("stbl missing");
        let stsd = find_box(stbl, b"stsd").expect("stsd missing");
        let iamf_entry = find_box(&stsd[8..], b"iamf").expect("iamf entry missing");
        let iacb = find_box(&iamf_entry[28..], b"iacb").expect("iacb missing");
        assert_eq!(iacb[0], 1, "iacb configurationVersion must be 1");
        let (obu_bytes_len, mut cur) = read_uleb128(iacb, 1);
        let obu_end = cur + obu_bytes_len as usize;

        let mut desc_types = Vec::new();
        let mut decoder_config = Vec::new();
        while cur < obu_end {
            let obu_type = (iacb[cur] >> 3) & 0x1f;
            cur += 1;
            let (sz, payload_start) = read_uleb128(iacb, cur);
            let payload = &iacb[payload_start..payload_start + sz as usize];
            desc_types.push(obu_type);
            if obu_type == 0 {
                // CODEC_CONFIG: codec_config_id(uleb), codec_id(4), num_samples(uleb), roll_distance(2), decoder_config(...)
                let (_, p1) = read_uleb128(payload, 0);
                let (_, p2) = read_uleb128(payload, p1 + 4);
                decoder_config = payload[p2 + 2..].to_vec();
            }
            cur = payload_start + sz as usize;
        }

        let mdat = find_box(mp4, b"mdat").expect("mdat missing");
        let mut substreams: Vec<Vec<Vec<u8>>> = Vec::new();
        let mut pos = 0usize;
        while pos < mdat.len() {
            let obu_type = (mdat[pos] >> 3) & 0x1f;
            pos += 1;
            let (sz, payload_start) = read_uleb128(mdat, pos);
            let payload = &mdat[payload_start..payload_start + sz as usize];
            if (6..=23).contains(&obu_type) {
                let sid = (obu_type - 6) as usize;
                if substreams.len() <= sid {
                    substreams.resize_with(sid + 1, Vec::new);
                }
                substreams[sid].push(payload.to_vec());
            } else if obu_type == 5 {
                let (sid, frame_start) = read_uleb128(payload, 0);
                let sid = sid as usize;
                if substreams.len() <= sid {
                    substreams.resize_with(sid + 1, Vec::new);
                }
                substreams[sid].push(payload[frame_start..].to_vec());
            }
            pos = payload_start + sz as usize;
        }

        (desc_types, decoder_config, substreams)
    }

    fn compute_aligned_snr_db(decoded: &[f32], reference: &[f32], max_lag: usize) -> (f64, f64) {
        let mut best_snr = f64::NEG_INFINITY;
        let mut best_corr = 0.0f64;
        let skip = 960 * 3; // skip initial codec warmup frames
        let len = decoded.len().min(reference.len());
        for lag in 0..=max_lag {
            if skip + lag >= len {
                break;
            }
            let n = len - skip - lag;
            let mut sig_pow = 0.0f64;
            let mut err_pow = 0.0f64;
            let mut dot = 0.0f64;
            let mut dec_pow = 0.0f64;
            for i in 0..n {
                let r = reference[skip + i] as f64;
                let d = decoded[skip + lag + i] as f64;
                let e = d - r;
                sig_pow += r * r;
                err_pow += e * e;
                dot += r * d;
                dec_pow += d * d;
            }
            if err_pow > 0.0 && sig_pow > 0.0 && dec_pow > 0.0 {
                let snr = 10.0 * (sig_pow / err_pow).log10();
                let corr = dot / (sig_pow * dec_pow).sqrt();
                if snr > best_snr {
                    best_snr = snr;
                    best_corr = corr;
                }
            }
        }
        (best_snr, best_corr)
    }

    #[test]
    fn opus_iamf_real_rfc6716_roundtrip_snr_gt_30db() {
        let (src_stereo, stereo_b64) = make_harmonic_wav(48_000, 2, 1.0, &[440.0, 880.0, 1320.0]);
        let (src_mono, mono_b64) = make_harmonic_wav(48_000, 1, 1.0, &[1000.0]);

        let scene = Scene {
            title: "Opus Verification Master".to_string(),
            profile: None,
            codec: Codec::Opus,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: Some(256_000),
            container: Container::Rf64,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: None,
            bed: Bed {
                kind: BedKind::Stereo,
                order: None,
                label: "Stereo Bed".to_string(),
                gain_db: 0.0,
                audio_base64: Some(stereo_b64),
            },
            objects: vec![Object {
                id: "obj-1k".to_string(),
                name: "1 kHz Tone".to_string(),
                gain_db: 0.0,
                azimuth_deg: 30.0,
                elevation_deg: 10.0,
                distance: 1.0,
                spread: 0.0,
                keyframes: vec![],
                audio_base64: Some(mono_b64),
            }],
            loudness: None,
        };

        let out = iamf::encode(&scene).expect("IAMF Opus encode failed");
        assert_eq!(out.codec, Codec::Opus);
        assert_eq!(out.profile, Profile::BaseAdvanced);
        assert_eq!(out.channels, 3);
        assert_eq!(&out.mp4[4..8], b"ftyp");

        let (desc_types, dc, substreams) = extract_iamf(&out.mp4);
        assert!(desc_types.contains(&31));
        assert!(desc_types.contains(&0));
        assert!(desc_types.contains(&1));
        assert!(desc_types.contains(&2));
        assert_eq!(dc.len(), 11, "Opus decoder config must be 11 bytes");
        assert_eq!(substreams.len(), 2);

        // Decode stereo substream 0 via RFC-6716 OpusDecoder
        let mut dec_stereo = OpusDecoder::new(48_000, 2).unwrap();
        let mut dec_left = Vec::new();
        let mut frame_pcm = vec![0.0f32; 960 * 2];
        for pkt in &substreams[0] {
            let n = dec_stereo.decode(pkt, 960, &mut frame_pcm).expect("Opus stereo decode failed");
            assert_eq!(n, 960);
            for i in 0..n {
                dec_left.push(frame_pcm[i * 2]);
            }
        }
        let rms = (dec_left.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / dec_left.len() as f64).sqrt();
        let rms_dbfs = 20.0 * rms.log10();
        let (snr_stereo, corr_stereo) = compute_aligned_snr_db(&dec_left, &src_stereo[0], 600);
        assert!(rms_dbfs > -30.0, "Decoded stereo RMS too low: {rms_dbfs:.2} dBFS");
        assert!(snr_stereo > 30.0, "Opus stereo SNR {snr_stereo:.2} dB <= 30 dB");
        assert!(corr_stereo > 0.995, "Opus stereo corr {corr_stereo:.5} <= 0.995");

        // Decode mono object substream 1 via RFC-6716 OpusDecoder
        let mut dec_mono = OpusDecoder::new(48_000, 1).unwrap();
        let mut dec_obj = Vec::new();
        let mut mono_pcm = vec![0.0f32; 960];
        for pkt in &substreams[1] {
            let n = dec_mono.decode(pkt, 960, &mut mono_pcm).expect("Opus mono decode failed");
            assert_eq!(n, 960);
            dec_obj.extend_from_slice(&mono_pcm[..n]);
        }
        let (snr_mono, corr_mono) = compute_aligned_snr_db(&dec_obj, &src_mono[0], 600);
        assert!(snr_mono > 30.0, "Opus mono 1kHz SNR {snr_mono:.2} dB <= 30 dB");
        assert!(corr_mono > 0.995, "Opus mono corr {corr_mono:.5} <= 0.995");
        println!(
            "[PROOF opus] stereo SNR={snr_stereo:.2} dB corr={corr_stereo:.5} rms={rms_dbfs:.2} dBFS | mono 1kHz SNR={snr_mono:.2} dB corr={corr_mono:.5} | bytes={}",
            out.mp4.len()
        );
    }

    #[test]
    fn flac_iamf_real_lpc_compression_and_claxon_md5_exact_roundtrip() {
        let (src_stereo, stereo_b64) = make_harmonic_wav(48_000, 2, 1.0, &[440.0, 660.0, 990.0]);
        let scene = Scene {
            title: "FLAC Verification Master".to_string(),
            profile: None,
            codec: Codec::Flac,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: None,
            container: Container::Rf64,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: None,
            bed: Bed {
                kind: BedKind::Stereo,
                order: None,
                label: "Stereo Bed".to_string(),
                gain_db: 0.0,
                audio_base64: Some(stereo_b64),
            },
            objects: vec![],
            loudness: None,
        };

        let out = iamf::encode(&scene).expect("IAMF FLAC encode failed");
        let (_, dc, substreams) = extract_iamf(&out.mp4);
        assert_eq!(dc.len(), 38, "FLAC STREAMINFO metadata block must be 38 bytes");
        assert_eq!(substreams.len(), 1);

        // Non-zero MD5 must be populated for single-substream FLAC
        let md5 = &dc[22..38];
        assert!(md5.iter().any(|&b| b != 0), "Single-substream FLAC STREAMINFO MD5 must be non-zero");

        // Verify genuine LPC compression (< 70% of raw 24-bit LPCM)
        let compressed_bytes: usize = substreams[0].iter().map(|f| f.len()).sum();
        let raw_pcm_bytes = src_stereo[0].len() * 2 * 3;
        let ratio = (compressed_bytes as f64) / (raw_pcm_bytes as f64);
        assert!(
            ratio < 0.70,
            "FLAC compression ratio {:.2}% >= 70% (compressed={compressed_bytes}, raw={raw_pcm_bytes})",
            ratio * 100.0
        );

        // Reconstruct standalone FLAC stream directly from IAMF iacb + mdat and verify via independent claxon decoder!
        let mut flac_file = Vec::with_capacity(4 + dc.len() + compressed_bytes);
        flac_file.extend_from_slice(b"fLaC");
        flac_file.extend_from_slice(&dc);
        for frame in &substreams[0] {
            flac_file.extend_from_slice(frame);
        }

        let mut reader = FlacReader::new(Cursor::new(flac_file)).expect("claxon failed to parse IAMF FLAC stream");
        let info = reader.streaminfo();
        assert_eq!(info.channels, 2);
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.bits_per_sample, 24);
        assert_eq!(info.samples, Some(48_000));

        let decoded: Vec<i32> = reader.samples().map(|s| s.expect("claxon sample error")).collect();
        assert_eq!(decoded.len(), 48_000 * 2);

        // Compute RFC 9639 MD5 directly over decoded 24-bit LE PCM samples and assert byte-exact match with STREAMINFO
        use md5::{Digest as Md5Digest, Md5};
        let mut hasher = Md5::new();
        for &s in &decoded {
            let b = s.to_le_bytes();
            hasher.update(&b[0..3]);
        }
        let computed_md5: [u8; 16] = hasher.finalize().into();
        assert_eq!(
            computed_md5, info.md5sum,
            "Decoded PCM MD5 mismatch against FLAC STREAMINFO MD5"
        );

        // Compare reconstructed float against source 24-bit PCM (within 2 LSB for TPDF dither)
        let mut max_err = 0.0f64;
        for f in 0..48_000 {
            let l_dec = (decoded[f * 2] as f64) / 8_388_607.0;
            let err = (l_dec - src_stereo[0][f] as f64).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1e-5, "Decoded FLAC diverges from source: max_err={max_err}");
        println!(
            "[PROOF flac] compressed={compressed_bytes} B / raw={raw_pcm_bytes} B ({:.2}%) | claxon MD5={} MATCH | max_err={max_err:.2e}",
            ratio * 100.0,
            render::hex(&computed_md5)
        );
    }

    #[test]
    fn hoa3_surround_and_inter_bezier_objects_iamf_and_binaural() {
        let (_, wav_44k_b64) = make_harmonic_wav(44_100, 2, 0.3, &[523.25, 659.25]);
        let (_, obj_b64) = make_harmonic_wav(48_000, 1, 0.3, &[880.0]);

        // 3rd-order HOA (16 ch) + 3 objects = 19 ch -> Advanced-2
        let scene = Scene {
            title: "3OA + Orbit Objects".to_string(),
            profile: None,
            codec: Codec::Flac,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: None,
            container: Container::Rf64,
            filter_profile: Filter::Direct,
            ceiling_dbtp: Some(-1.0),
            duration_sec: Some(0.3),
            bed: Bed {
                kind: BedKind::Hoa,
                order: Some(3),
                label: "3rd Order Ambisonic Bed".to_string(),
                gain_db: 0.0,
                audio_base64: Some(wav_44k_b64.clone()),
            },
            objects: vec![
                Object {
                    id: "vox".to_string(),
                    name: "Lead Vocal".to_string(),
                    gain_db: 0.0,
                    azimuth_deg: 0.0,
                    elevation_deg: 15.0,
                    distance: 1.0,
                    spread: 0.1,
                    keyframes: vec![
                        Keyframe {
                            time_sec: 0.0,
                            azimuth_deg: -45.0,
                            elevation_deg: 10.0,
                            distance: 1.0,
                            spread: 0.1,
                            interpolation: Interpolation::Bezier,
                            control_point_time: 0.5,
                            control_point_azimuth_deg: Some(0.0),
                            control_point_elevation_deg: Some(25.0),
                        },
                        Keyframe {
                            time_sec: 0.3,
                            azimuth_deg: 45.0,
                            elevation_deg: 15.0,
                            distance: 1.0,
                            spread: 0.1,
                            interpolation: Interpolation::Bezier,
                            control_point_time: 0.5,
                            control_point_azimuth_deg: None,
                            control_point_elevation_deg: None,
                        },
                    ],
                    audio_base64: Some(obj_b64.clone()),
                },
                Object {
                    id: "synth".to_string(),
                    name: "Orbit Synth".to_string(),
                    gain_db: -2.0,
                    azimuth_deg: 90.0,
                    elevation_deg: 30.0,
                    distance: 1.5,
                    spread: 0.25,
                    keyframes: vec![],
                    audio_base64: Some(obj_b64.clone()),
                },
                Object {
                    id: "perc".to_string(),
                    name: "Percussion".to_string(),
                    gain_db: -1.0,
                    azimuth_deg: -90.0,
                    elevation_deg: 0.0,
                    distance: 1.4,
                    spread: 0.2,
                    keyframes: vec![],
                    audio_base64: Some(obj_b64.clone()),
                },
            ],
            loudness: None,
        };

        let iamf_out = iamf::encode(&scene).expect("3OA IAMF FLAC encode failed");
        assert_eq!(iamf_out.profile, Profile::Advanced2);
        assert_eq!(iamf_out.channels, 19);
        assert_eq!(iamf_out.object_count, 3);

        // Verify aom-roar 1.2.0 binaural rendering & true-peak ceiling
        let prepared = scene.prepare(false).expect("prepare failed");
        let bin = render::binaural(&scene, &prepared).expect("aom-roar binaural render failed");
        assert!(bin.meter.true_peak <= -1.0, "True peak {:.2} exceeds -1.0 dBTP", bin.meter.true_peak);
        let decoded_bin = wav::decode(&bin.wav).expect("Binaural WAV decode failed");
        assert_eq!(decoded_bin.channels.len(), 2);
        assert_eq!(decoded_bin.rate, 48_000);
        let energy: f64 = decoded_bin.channels[0].iter().map(|&s| (s as f64) * (s as f64)).sum();
        assert!(energy > 1.0, "Binaural output unexpectedly silent: energy={energy}");

        // Verify directional binaural panning (+90 deg left vs -90 deg right)
        let pan_scene = |az: f64| -> (f64, f64) {
            let s = Scene {
                title: "Pan Check".to_string(),
                profile: None,
                codec: Codec::Lpcm,
                sample_rate: 48_000,
                bit_depth: 24,
                opus_bitrate_bps: None,
                container: Container::Rf64,
                filter_profile: Filter::Direct,
                ceiling_dbtp: Some(-1.0),
                duration_sec: Some(0.25),
                bed: Bed {
                    kind: BedKind::Stereo,
                    order: None,
                    label: "Silent Bed".to_string(),
                    gain_db: 0.0,
                    audio_base64: None,
                },
                objects: vec![Object {
                    id: "pan".to_string(),
                    name: "Pan Tone".to_string(),
                    gain_db: 0.0,
                    azimuth_deg: az,
                    elevation_deg: 0.0,
                    distance: 1.0,
                    spread: 0.0,
                    keyframes: vec![],
                    audio_base64: Some(obj_b64.clone()),
                }],
                loudness: None,
            };
            let p = s.prepare(false).unwrap();
            let b = render::binaural(&s, &p).unwrap();
            let d = wav::decode(&b.wav).unwrap();
            let l_rms = (d.channels[0].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / d.frames as f64).sqrt();
            let r_rms = (d.channels[1].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / d.frames as f64).sqrt();
            (l_rms, r_rms)
        };
        let (ll, lr) = pan_scene(90.0);
        let (rl, rr) = pan_scene(-90.0);
        assert!(ll > lr * 1.5, "Left-panned object (+90 deg) must be louder in L: L={ll:.4} R={lr:.4}");
        assert!(rr > rl * 1.5, "Right-panned object (-90 deg) must be louder in R: L={rl:.4} R={rr:.4}");
        println!(
            "[PROOF binaural] 3OA+3obj LUFS={:.2} dBTP={:.2} | pan +90deg L/R={:.4}/{:.4} | pan -90deg L/R={:.4}/{:.4}",
            bin.meter.lufs, bin.meter.true_peak, ll, lr, rl, rr
        );

        // Verify 5.1 and 7.1.4 bed support in IAMF
        for (kind, expected_ch) in [(BedKind::Surround51, 6usize), (BedKind::Surround714, 12usize)] {
            let mut s = scene.clone();
            s.bed.kind = kind;
            s.bed.order = None;
            s.objects.clear();
            let res = iamf::encode(&s).expect("Surround IAMF encode failed");
            assert_eq!(res.channels, expected_ch);
        }
    }

    #[test]
    fn adm_bwf_rf64_and_bw64_emit_valid_chna_axml_and_pcm() {
        let (_, bed_b64) = make_harmonic_wav(48_000, 12, 0.2, &[220.0, 440.0]);
        let (_, obj_b64) = make_harmonic_wav(48_000, 1, 0.2, &[660.0]);

        let scene = Scene {
            title: "Atmos Open Master & <Test>".to_string(),
            profile: None,
            codec: Codec::Lpcm,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: None,
            container: Container::Rf64,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: Some(0.2),
            bed: Bed {
                kind: BedKind::Surround714,
                order: None,
                label: "7.1.4 Bed".to_string(),
                gain_db: 0.0,
                audio_base64: Some(bed_b64),
            },
            objects: vec![Object {
                id: "vox".to_string(),
                name: "Vocal <Lead>".to_string(),
                gain_db: 0.0,
                azimuth_deg: -30.0,
                elevation_deg: 20.0,
                distance: 1.0,
                spread: 0.15,
                keyframes: vec![
                    Keyframe {
                        time_sec: 0.0,
                        azimuth_deg: -30.0,
                        elevation_deg: 20.0,
                        distance: 1.0,
                        spread: 0.15,
                        interpolation: Interpolation::Bezier,
                        control_point_time: 0.5,
                        control_point_azimuth_deg: Some(0.0),
                        control_point_elevation_deg: Some(35.0),
                    },
                    Keyframe {
                        time_sec: 0.2,
                        azimuth_deg: 30.0,
                        elevation_deg: 10.0,
                        distance: 1.0,
                        spread: 0.15,
                        interpolation: Interpolation::Bezier,
                        control_point_time: 0.5,
                        control_point_azimuth_deg: None,
                        control_point_elevation_deg: None,
                    },
                ],
                audio_base64: Some(obj_b64.clone()),
            }],
            loudness: None,
        };

        let adm24 = adm::encode(&scene).expect("ADM 24-bit RF64 encode failed");
        assert_eq!(&adm24.wav[0..4], b"RF64");
        assert_eq!(&adm24.wav[8..12], b"WAVE");
        assert_eq!(adm24.channels, 13);
        assert_eq!(adm24.chna_tracks, 13);

        // Parse chunks from RF64 WAV
        let mut has_ds64 = false;
        let mut chna_body: Option<&[u8]> = None;
        let mut axml_body: Option<&[u8]> = None;
        let mut ds64_data_size = 0usize;
        let mut off = 12usize;
        while off + 8 <= adm24.wav.len() {
            let id = &adm24.wav[off..off + 4];
            let raw_sz = u32::from_le_bytes([
                adm24.wav[off + 4],
                adm24.wav[off + 5],
                adm24.wav[off + 6],
                adm24.wav[off + 7],
            ]) as usize;
            let sz = if id == b"data" && raw_sz == 0xFFFF_FFFF {
                ds64_data_size
            } else {
                raw_sz
            };
            let body = &adm24.wav[off + 8..off + 8 + sz];
            if id == b"ds64" {
                has_ds64 = true;
                ds64_data_size = u64::from_le_bytes(body[8..16].try_into().unwrap()) as usize;
            } else if id == b"chna" {
                chna_body = Some(body);
            } else if id == b"axml" {
                axml_body = Some(body);
            }
            off += 8 + sz + (sz & 1);
        }

        assert!(has_ds64, "RF64 missing ds64 chunk");
        let chna = chna_body.expect("ADM missing chna chunk");
        assert_eq!(chna.len(), 4 + 13 * 40);
        assert_eq!(u16::from_le_bytes([chna[0], chna[1]]), 13);
        assert_eq!(u16::from_le_bytes([chna[2], chna[3]]), 13);
        assert_eq!(&chna[6..18], b"ATU_00000001");

        let axml = std::str::from_utf8(axml_body.expect("ADM missing axml chunk")).unwrap();
        assert!(axml.contains("version=\"ITU-R_BS.2076-3\""));
        assert!(axml.contains("Atmos Open Master &amp; &lt;Test&gt;"));
        assert!(axml.contains("typeDefinition=\"DirectSpeakers\""));
        assert!(axml.contains("typeDefinition=\"Objects\""));
        assert!(axml.contains("<cartesian>1</cartesian>"));
        assert!(axml.contains("ATU_00000013"));

        // Round-trip decode PCM from RF64 ADM BWF
        let decoded = wav::decode(&adm24.wav).expect("RF64 ADM BWF decode failed");
        assert_eq!(decoded.channels.len(), 13);
        assert_eq!(decoded.rate, 48_000);
        assert_eq!(decoded.frames, 9600);

        // Also test 32-bit float BW64 with 3rd-order HOA
        let mut hoa_scene = scene.clone();
        hoa_scene.bit_depth = 32;
        hoa_scene.container = Container::Bw64;
        hoa_scene.bed.kind = BedKind::Hoa;
        hoa_scene.bed.order = Some(3);
        let adm32 = adm::encode(&hoa_scene).expect("ADM 32f BW64 encode failed");
        assert_eq!(&adm32.wav[0..4], b"BW64");
        assert_eq!(adm32.channels, 17);
        let decoded32 = wav::decode(&adm32.wav).expect("BW64 32f decode failed");
        assert_eq!(decoded32.channels.len(), 17);

        // Verify default container is RIFF (< 4 GB) with valid 602-byte EBU Tech 3285 v2 bext chunk
        assert_eq!(Container::default(), Container::Riff);
        let mut riff_scene = scene.clone();
        riff_scene.container = Container::default();
        let adm_riff = adm::encode(&riff_scene).expect("ADM RIFF encode failed");
        assert_eq!(adm_riff.container, Container::Riff);
        assert_eq!(&adm_riff.wav[0..4], b"RIFF");
        assert_eq!(&adm_riff.wav[8..12], b"WAVE");
        let mut bext_body: Option<&[u8]> = None;
        let mut r_off = 12usize;
        while r_off + 8 <= adm_riff.wav.len() {
            let cid = &adm_riff.wav[r_off..r_off + 4];
            let csz = u32::from_le_bytes([
                adm_riff.wav[r_off + 4],
                adm_riff.wav[r_off + 5],
                adm_riff.wav[r_off + 6],
                adm_riff.wav[r_off + 7],
            ]) as usize;
            if cid == b"bext" {
                bext_body = Some(&adm_riff.wav[r_off + 8..r_off + 8 + csz]);
            }
            r_off += 8 + csz + (csz & 1);
        }
        let bext = bext_body.expect("ADM RIFF missing bext chunk");
        assert_eq!(bext.len(), 602, "EBU Tech 3285 v2 bext chunk must be exactly 602 bytes");
        assert_eq!(u16::from_le_bytes([bext[346], bext[347]]), 2, "bext version must be 2");
        let originator = std::str::from_utf8(&bext[256..288]).unwrap().trim_end_matches('\0');
        assert_eq!(originator, "Studio ADM Mastering");
        let orig_date = std::str::from_utf8(&bext[320..330]).unwrap();
        let orig_time = std::str::from_utf8(&bext[330..338]).unwrap();
        assert_eq!(orig_date.len(), 10);
        assert_eq!(&orig_date[4..5], "-");
        assert_eq!(&orig_date[7..8], "-");
        assert!(orig_date[0..4].parse::<u32>().unwrap() >= 2026);
        assert_eq!(orig_time.len(), 8);
        assert_eq!(&orig_time[2..3], ":");
        assert_eq!(&orig_time[5..6], ":");
        let decoded_riff = wav::decode(&adm_riff.wav).expect("RIFF ADM BWF decode failed");
        assert_eq!(decoded_riff.channels.len(), 13);
        println!(
            "[PROOF adm] RIFF 7.1.4+1obj 24b={} B (bext=602 B, date={orig_date} {orig_time}) | RF64={} B (chna={} tracks, axml={} B) | BW64 3OA+1obj 32f={} B (17 ch)",
            adm_riff.wav.len(),
            adm24.wav.len(),
            adm24.chna_tracks,
            adm24.axml_bytes,
            adm32.wav.len()
        );
    }

    #[test]
    fn iamf_continuous_oar_parameter_blocks_opus_ch2_and_co64_checked_offsets() {
        let (_mono, mono_b64) = make_harmonic_wav(48_000, 1, 0.2, &[440.0]);
        let scene = Scene {
            title: "Continuous OAR & Opus §3.5.1".to_string(),
            profile: None,
            codec: Codec::Opus,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: Some(128_000),
            container: Container::Riff,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: Some(0.2),
            bed: Bed {
                kind: BedKind::Hoa,
                order: Some(1),
                label: "1OA Bed".to_string(),
                gain_db: 0.0,
                audio_base64: None,
            },
            objects: vec![Object {
                id: "obj-pan".to_string(),
                name: "Panning Lead".to_string(),
                gain_db: 0.0,
                azimuth_deg: -60.0,
                elevation_deg: 0.0,
                distance: 1.0,
                spread: 0.0,
                keyframes: vec![
                    Keyframe {
                        time_sec: 0.0,
                        azimuth_deg: -60.0,
                        elevation_deg: 0.0,
                        distance: 1.0,
                        spread: 0.0,
                        interpolation: Interpolation::Linear,
                        control_point_time: 0.5,
                        control_point_azimuth_deg: None,
                        control_point_elevation_deg: None,
                    },
                    Keyframe {
                        time_sec: 0.2,
                        azimuth_deg: 60.0,
                        elevation_deg: 20.0,
                        distance: 1.5,
                        spread: 0.25,
                        interpolation: Interpolation::Linear,
                        control_point_time: 0.5,
                        control_point_azimuth_deg: None,
                        control_point_elevation_deg: None,
                    },
                ],
                audio_base64: Some(mono_b64),
            }],
            loudness: None,
        };

        let out = iamf::encode(&scene).expect("IAMF HOA+Object Opus encode failed");
        assert_eq!(out.temporal_units, 10); // 0.2s / 0.02s = 10 temporal units
        let (_desc, dc, _substreams) = extract_iamf(&out.mp4);
        // IAMF §3.5.1: Opus output_channel_count MUST be 2 even when all substreams are mono (HOA + object)
        assert_eq!(dc[1], 2, "IAMF §3.5.1 Opus decoder_config output_channel_count must be 2");

        // IAMF §3.8: EVERY temporal unit must contain an OAR parameter block OBU (type 3) with smooth linear progression
        let mdat = find_box(&out.mp4, b"mdat").expect("mdat missing");
        let mut pos = 0usize;
        let mut param_blocks: Vec<(i16, i16)> = Vec::new();
        let mut tu_count = 0usize;
        while pos < mdat.len() {
            let obu_type = (mdat[pos] >> 3) & 0x1f;
            pos += 1;
            let (sz, payload_start) = read_uleb128(mdat, pos);
            let payload = &mdat[payload_start..payload_start + sz as usize];
            if obu_type == 4 {
                tu_count += 1;
            } else if obu_type == 3 {
                let (_pid, p1) = read_uleb128(payload, 0);
                let (_dur, p2) = read_uleb128(payload, p1);
                let (_sub, p3) = read_uleb128(payload, p2);
                let (anim, p4) = read_uleb128(payload, p3);
                assert_eq!(anim, 1, "per-TU OAR parameter block must use LINEAR interpolation");
                let az0 = i16::from_be_bytes([payload[p4], payload[p4 + 1]]);
                let az1 = i16::from_be_bytes([payload[p4 + 8], payload[p4 + 9]]);
                param_blocks.push((az0, az1));
            }
            pos = payload_start + sz as usize;
        }
        assert_eq!(tu_count, out.temporal_units);
        assert_eq!(
            param_blocks.len(),
            out.temporal_units,
            "every temporal unit must emit an OAR parameter block OBU"
        );
        // Verify smooth monotonic linear ramp from -60 deg -> +60 deg across all 10 TUs
        assert!((param_blocks[0].0 as f64 / 256.0 + 60.0).abs() < 0.05);
        assert!((param_blocks[9].1 as f64 / 256.0 - 60.0).abs() < 0.05);
        for i in 1..param_blocks.len() {
            assert_eq!(param_blocks[i].0, param_blocks[i - 1].1, "parameter block continuity broken at TU {i}");
            assert!(param_blocks[i].1 > param_blocks[i].0);
        }

        // Verify checked stco rejects >u32::MAX while co64 encodes exact 64-bit offset
        let large_offset: u64 = (u32::MAX as u64) + 4096;
        assert!(iamf::build_moov_box(48_000, 960, 960, 2, 24, &[0u8; 8], &[128], large_offset, false).is_err());
        let moov64 = iamf::build_moov_box(48_000, 960, 960, 2, 24, &[0u8; 8], &[128], large_offset, true)
            .expect("co64 moov build failed");
        let moov64_body = find_box(&moov64, b"moov").expect("moov");
        let trak = find_box(moov64_body, b"trak").expect("trak");
        let mdia = find_box(trak, b"mdia").expect("mdia");
        let minf = find_box(mdia, b"minf").expect("minf");
        let stbl = find_box(minf, b"stbl").expect("stbl");
        let co64 = find_box(stbl, b"co64").expect("co64 box missing");
        assert!(find_box(stbl, b"stco").is_none(), "stco must not coexist with co64");
        assert_eq!(u64::from_be_bytes(co64[8..16].try_into().unwrap()), large_offset);
    }

    #[test]
    fn iamf_v200_advanced2_28ch_mp4_iacb_obu_conformance() {
        // IAMF v2.0.0 profile version codes: 3 = Base-Advanced, 4 = Advanced-1 (18 ch), 5 = Advanced-2 (28 ch)
        assert_eq!(Profile::BaseAdvanced.version_code(), 3);
        assert_eq!(Profile::Advanced2.version_code(), 5);
        assert_eq!(Profile::Advanced2.max_channels(), 28);

        let (_, obj_b64) = make_harmonic_wav(48_000, 1, 0.2, &[440.0]);
        let make_objects = |count: usize| -> Vec<Object> {
            (0..count)
                .map(|i| {
                    let az = -150.0 + (i as f64) * 25.0;
                    Object {
                        id: format!("obj-{i}"),
                        name: format!("Orbit Object {i}"),
                        gain_db: 0.0,
                        azimuth_deg: az,
                        elevation_deg: ((i % 3) as f64) * 15.0,
                        distance: 1.0,
                        spread: 0.1,
                        keyframes: vec![
                            Keyframe {
                                time_sec: 0.0,
                                azimuth_deg: az,
                                elevation_deg: 0.0,
                                distance: 1.0,
                                spread: 0.1,
                                interpolation: Interpolation::Linear,
                                control_point_time: 0.5,
                                control_point_azimuth_deg: None,
                                control_point_elevation_deg: None,
                            },
                            Keyframe {
                                time_sec: 0.2,
                                azimuth_deg: (az + 30.0).clamp(-180.0, 180.0),
                                elevation_deg: 20.0,
                                distance: 1.25,
                                spread: 0.2,
                                interpolation: Interpolation::Linear,
                                control_point_time: 0.5,
                                control_point_azimuth_deg: None,
                                control_point_elevation_deg: None,
                            },
                        ],
                        audio_base64: Some(obj_b64.clone()),
                    }
                })
                .collect()
        };

        // 3rd-order HOA (16 ch) + 12 OAR objects = 28 ch (full Advanced-2 ceiling)
        let scene_28 = Scene {
            title: "IAMF v2.0.0 Advanced-2 28ch".to_string(),
            profile: None,
            codec: Codec::Lpcm,
            sample_rate: 48_000,
            bit_depth: 24,
            opus_bitrate_bps: None,
            container: Container::Riff,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: Some(0.2),
            bed: Bed {
                kind: BedKind::Hoa,
                order: Some(3),
                label: "3OA 16ch Bed".to_string(),
                gain_db: 0.0,
                audio_base64: None,
            },
            objects: make_objects(12),
            loudness: Some(scene::Loudness {
                integrated_lufs: -14.0,
                digital_peak_dbfs: -1.5,
                true_peak_dbtp: -1.0,
            }),
        };

        let out = iamf::encode(&scene_28).expect("IAMF v2.0.0 Advanced-2 28-ch encode failed");
        assert_eq!(out.profile, Profile::Advanced2);
        assert_eq!(out.channels, 28);
        assert_eq!(out.bed_channels, 16);
        assert_eq!(out.object_count, 12);

        // Parse ISO-BMFF container -> moov -> trak -> mdia -> minf -> stbl -> stsd -> iamf -> iacb
        let ftyp = find_box(&out.mp4, b"ftyp").expect("ftyp box missing");
        assert!(ftyp.windows(4).any(|w| w == b"iamf"), "ftyp missing iamf compatible brand");
        let moov = find_box(&out.mp4, b"moov").expect("moov box missing");
        let trak = find_box(moov, b"trak").expect("trak box missing");
        let mdia = find_box(trak, b"mdia").expect("mdia box missing");
        let minf = find_box(mdia, b"minf").expect("minf box missing");
        let stbl = find_box(minf, b"stbl").expect("stbl box missing");
        let stsd = find_box(stbl, b"stsd").expect("stsd box missing");
        let iamf_entry = find_box(&stsd[8..], b"iamf").expect("iamf sample entry missing");
        assert_eq!(u16::from_be_bytes([iamf_entry[16], iamf_entry[17]]), 28);
        let iacb = find_box(&iamf_entry[28..], b"iacb").expect("iacb box missing");
        assert_eq!(iacb[0], 0x01, "iacb configurationVersion must be 1");
        let (desc_size, desc_start) = read_uleb128(iacb, 1);
        let desc = &iacb[desc_start..desc_start + desc_size as usize];

        let mut pos = 0usize;
        let mut seq_header_checked = false;
        let mut codec_config_checked = false;
        let mut bed_elements = 0usize;
        let mut object_elements = 0usize;
        let mut mix_presentations = 0usize;
        while pos < desc.len() {
            let obu_type = (desc[pos] >> 3) & 0x1f;
            pos += 1;
            let (sz, p_start) = read_uleb128(desc, pos);
            let payload = &desc[p_start..p_start + sz as usize];
            match obu_type {
                31 => {
                    assert_eq!(&payload[0..4], b"iamf");
                    assert_eq!(payload[4], 5, "IAMF v2.0.0 Advanced-2 primary_profile must be 5");
                    assert_eq!(payload[5], 5, "IAMF v2.0.0 Advanced-2 additional_profile must be 5");
                    seq_header_checked = true;
                }
                0 => {
                    let (cid, p1) = read_uleb128(payload, 0);
                    assert_eq!(cid, 1);
                    assert_eq!(&payload[p1..p1 + 4], b"ipcm");
                    codec_config_checked = true;
                }
                1 => {
                    let (eid, p1) = read_uleb128(payload, 0);
                    let elem_type = (payload[p1] >> 5) & 0x07;
                    let (ccid, p2) = read_uleb128(payload, p1 + 1);
                    let (nsub, mut p3) = read_uleb128(payload, p2);
                    assert_eq!(ccid, 1);
                    if elem_type == 1 {
                        // Scene-based 3OA bed (16 substreams)
                        assert_eq!(eid, 1);
                        assert_eq!(nsub, 16);
                        bed_elements += 1;
                    } else if elem_type == 2 {
                        // Object-based OAR element
                        assert_eq!(nsub, 1);
                        let (_sub_id, p4) = read_uleb128(payload, p3);
                        let (nparam, p5) = read_uleb128(payload, p4);
                        assert_eq!(nparam, 1);
                        let (ptype, _p6) = read_uleb128(payload, p5);
                        assert_eq!(ptype, 3, "Object AudioElement must declare OAR param_definition_type=3");
                        p3 = p5;
                        let _ = p3;
                        object_elements += 1;
                    } else {
                        panic!("Unexpected AudioElement type {elem_type}");
                    }
                }
                2 => {
                    let (mp_id, p1) = read_uleb128(payload, 0);
                    assert_eq!(mp_id, 1);
                    let (count_label, p2) = read_uleb128(payload, p1);
                    assert_eq!(count_label, 1);
                    let lang_end = payload[p2..].iter().position(|&b| b == 0).expect("lang nul") + p2 + 1;
                    let title_end = payload[lang_end..].iter().position(|&b| b == 0).expect("title nul") + lang_end + 1;
                    let (num_sub_mixes, p3) = read_uleb128(payload, title_end);
                    let (num_elems, _) = read_uleb128(payload, p3);
                    assert_eq!(num_sub_mixes, 1);
                    assert_eq!(num_elems, 13, "MixPresentation must list 1 bed + 12 objects = 13 elements");
                    mix_presentations += 1;
                }
                other => panic!("Unexpected descriptor OBU type {other}"),
            }
            pos = p_start + sz as usize;
        }
        assert!(seq_header_checked, "SequenceHeaderOBU missing");
        assert!(codec_config_checked, "CodecConfigOBU missing");
        assert_eq!(bed_elements, 1);
        assert_eq!(object_elements, 12);
        assert_eq!(mix_presentations, 1);

        // Parse mdat temporal units: verify OAR parameter blocks and all 28 substreams (0..17 implicit + 18..27 explicit OBU type 5)
        let mdat = find_box(&out.mp4, b"mdat").expect("mdat missing");
        let mut mpos = 0usize;
        let mut tu_count = 0usize;
        let mut oar_blocks = 0usize;
        let mut seen_substreams = std::collections::HashSet::new();
        while mpos < mdat.len() {
            let obu_type = (mdat[mpos] >> 3) & 0x1f;
            mpos += 1;
            let (sz, p_start) = read_uleb128(mdat, mpos);
            let payload = &mdat[p_start..p_start + sz as usize];
            match obu_type {
                4 => tu_count += 1,
                3 => oar_blocks += 1,
                6..=23 => {
                    seen_substreams.insert((obu_type - 6) as usize);
                }
                5 => {
                    let (sid, _) = read_uleb128(payload, 0);
                    assert!(sid >= 18, "Explicit OBU_AUDIO_FRAME should carry substream_id >= 18");
                    seen_substreams.insert(sid as usize);
                }
                other => panic!("Unexpected mdat OBU type {other}"),
            }
            mpos = p_start + sz as usize;
        }
        assert_eq!(tu_count, out.temporal_units);
        assert_eq!(oar_blocks, 12 * out.temporal_units);
        assert_eq!(seen_substreams.len(), 28, "All 28 substreams (0..=27) must be encoded");
        for sid in 0..28 {
            assert!(seen_substreams.contains(&sid), "Missing substream {sid}");
        }

        // Verify 29 channels fails closed cleanly (exceeds IAMF v2.0.0 Advanced-2 28-ch cap)
        let mut scene_29 = scene_28.clone();
        scene_29.objects = make_objects(13);
        assert!(iamf::encode(&scene_29).is_err(), "29 channels must be rejected above Advanced-2 cap");
    }

    #[test]
    fn adm_native_linear_and_step_blocks_only_subdivide_bezier() {
        let (_obj_pcm, obj_b64) = make_harmonic_wav(48_000, 1, 0.04, &[440.0]);
        let kf = |t: f64, az: f64, el: f64, interp: Interpolation, cp_az: Option<f64>, cp_el: Option<f64>| Keyframe {
            time_sec: t,
            azimuth_deg: az,
            elevation_deg: el,
            distance: 1.0,
            spread: 0.0,
            interpolation: interp,
            control_point_time: 0.5,
            control_point_azimuth_deg: cp_az,
            control_point_elevation_deg: cp_el,
        };

        let scene = Scene {
            title: "ADM Native Trajectory Blocks".to_string(),
            profile: None,
            codec: Codec::Lpcm,
            sample_rate: 48_000,
            bit_depth: 16,
            opus_bitrate_bps: None,
            container: Container::Riff,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: Some(10.0),
            bed: Bed {
                kind: BedKind::Stereo,
                order: None,
                label: "Stereo Bed".to_string(),
                gain_db: 0.0,
                audio_base64: None,
            },
            objects: vec![
                Object {
                    id: "obj-linear".to_string(),
                    name: "Linear Sweep".to_string(),
                    gain_db: 0.0,
                    azimuth_deg: -60.0,
                    elevation_deg: 0.0,
                    distance: 1.0,
                    spread: 0.0,
                    keyframes: vec![
                        kf(0.0, -60.0, 0.0, Interpolation::Linear, None, None),
                        kf(10.0, 60.0, 0.0, Interpolation::Linear, None, None),
                    ],
                    audio_base64: Some(obj_b64.clone()),
                },
                Object {
                    id: "obj-step".to_string(),
                    name: "Step Jump".to_string(),
                    gain_db: 0.0,
                    azimuth_deg: -30.0,
                    elevation_deg: 0.0,
                    distance: 1.0,
                    spread: 0.0,
                    keyframes: vec![
                        kf(0.0, -30.0, 0.0, Interpolation::Step, None, None),
                        kf(4.0, 45.0, 0.0, Interpolation::Step, None, None),
                    ],
                    audio_base64: Some(obj_b64.clone()),
                },
                Object {
                    id: "obj-mixed".to_string(),
                    name: "Mixed Bezier".to_string(),
                    gain_db: 0.0,
                    azimuth_deg: -45.0,
                    elevation_deg: 0.0,
                    distance: 1.0,
                    spread: 0.0,
                    keyframes: vec![
                        kf(0.0, -45.0, 0.0, Interpolation::Linear, None, None),
                        kf(5.0, -30.0, 0.0, Interpolation::Linear, None, None),
                        kf(5.2, 30.0, 0.0, Interpolation::Bezier, Some(0.0), Some(60.0)),
                        kf(10.0, 45.0, 0.0, Interpolation::Linear, None, None),
                    ],
                    audio_base64: Some(obj_b64),
                },
            ],
            loudness: Some(scene::Loudness {
                integrated_lufs: -14.0,
                digital_peak_dbfs: -1.0,
                true_peak_dbtp: -1.0,
            }),
        };

        let out = adm::encode(&scene).expect("ADM encode failed");
        let mut axml_body: Option<&[u8]> = None;
        let mut off = 12usize;
        while off + 8 <= out.wav.len() {
            let id = &out.wav[off..off + 4];
            let sz = u32::from_le_bytes([
                out.wav[off + 4],
                out.wav[off + 5],
                out.wav[off + 6],
                out.wav[off + 7],
            ]) as usize;
            if id == b"axml" {
                axml_body = Some(&out.wav[off + 8..off + 8 + sz]);
            }
            off += 8 + sz + (sz & 1);
        }
        let axml = std::str::from_utf8(axml_body.expect("axml missing")).unwrap();

        let extract_channel = |channel_id: &str| -> &str {
            let needle = format!("audioChannelFormatID=\"{channel_id}\"");
            let start = axml.find(&needle).expect("channel missing");
            let rest = &axml[start..];
            let end = rest.find("</audioChannelFormat>").expect("channel close missing");
            &rest[..end]
        };

        // 1. Linear Sweep (AC_00031001): 1 initial 0s anchor + 1 native 10s linear block (NOT 500 blocks!)
        let ch_linear = extract_channel("AC_00031001");
        assert_eq!(ch_linear.matches("<audioBlockFormat ").count(), 2);
        assert!(ch_linear.contains("rtime=\"00:00:00.00000\" duration=\"00:00:10.00000\""));
        assert!(ch_linear.contains("<jumpPosition interpolationLength=\"00:00:10.00000\">0</jumpPosition>"));

        // 2. Step Jump (AC_00031002): 1 step hold [0,4s] + 1 step hold [4s,10s] (NOT 500 blocks!)
        let ch_step = extract_channel("AC_00031002");
        assert_eq!(ch_step.matches("<audioBlockFormat ").count(), 2);
        assert!(ch_step.contains("rtime=\"00:00:00.00000\" duration=\"00:00:04.00000\""));
        assert!(ch_step.contains("rtime=\"00:00:04.00000\" duration=\"00:00:06.00000\""));
        assert_eq!(
            ch_step.matches("<jumpPosition interpolationLength=\"00:00:00.00000\">1</jumpPosition>").count(),
            2
        );

        // 3. Mixed Bezier (AC_00031003): 1 anchor + 1 linear [0,5s] + 10 Bezier 20ms blocks [5.0,5.2s] + 1 linear [5.2,10s] = 13
        let ch_mixed = extract_channel("AC_00031003");
        assert_eq!(ch_mixed.matches("<audioBlockFormat ").count(), 13);
        assert!(ch_mixed.contains("rtime=\"00:00:00.00000\" duration=\"00:00:05.00000\""));
        assert!(ch_mixed.contains("rtime=\"00:00:05.00000\" duration=\"00:00:00.02000\""));
        assert!(ch_mixed.contains("rtime=\"00:00:05.20000\" duration=\"00:00:04.80000\""));
        // Verify curved Bezier midpoint elevates Z well above 0.0 (cp_el = 60 deg -> midpoint el = 30 deg -> Z = 0.50000)
        assert!(ch_mixed.contains("<position coordinate=\"Z\">0.50000</position>"));
    }

    #[test]
    fn adm_bwf_supports_128_channels_and_bs2076_3_while_rejecting_129_and_preserving_iamf_28_cap() {
        let make_objects = |count: usize| -> Vec<Object> {
            (0..count)
                .map(|i| Object {
                    id: format!("obj-{i:03}"),
                    name: format!("Object {i}"),
                    gain_db: -6.0,
                    azimuth_deg: -170.0 + ((i as f64) * 340.0 / (count.max(1) as f64)),
                    elevation_deg: ((i % 5) as f64) * 10.0,
                    distance: 1.0,
                    spread: 0.05,
                    keyframes: vec![],
                    audio_base64: None,
                })
                .collect()
        };

        // 1. Stereo bed (2 ch) + 126 objects = 128 channels (full ADM BWF cap) with automatic loudness calculation
        let scene_128 = Scene {
            title: "ADM 128ch Master".to_string(),
            profile: None,
            codec: Codec::Lpcm,
            sample_rate: 48_000,
            bit_depth: 16,
            opus_bitrate_bps: None,
            container: Container::Rf64,
            filter_profile: Filter::Direct,
            ceiling_dbtp: None,
            duration_sec: Some(0.04),
            bed: Bed {
                kind: BedKind::Stereo,
                order: None,
                label: "Stereo Bed".to_string(),
                gain_db: 0.0,
                audio_base64: None,
            },
            objects: make_objects(126),
            loudness: None,
        };

        let out = adm::encode(&scene_128).expect("ADM BWF 128-channel encode failed");
        assert_eq!(out.channels, 128);
        assert_eq!(out.bed_channels, 2);
        assert_eq!(out.object_count, 126);
        assert_eq!(out.chna_tracks, 128);

        let mut axml_body: Option<&[u8]> = None;
        let mut chna_body: Option<&[u8]> = None;
        let mut ds64_data_size = 0usize;
        let mut off = 12usize;
        while off + 8 <= out.wav.len() {
            let id = &out.wav[off..off + 4];
            let raw_sz = u32::from_le_bytes([
                out.wav[off + 4],
                out.wav[off + 5],
                out.wav[off + 6],
                out.wav[off + 7],
            ]) as usize;
            let sz = if id == b"data" && raw_sz == 0xFFFF_FFFF {
                ds64_data_size
            } else {
                raw_sz
            };
            let body = &out.wav[off + 8..off + 8 + sz];
            if id == b"ds64" {
                ds64_data_size = u64::from_le_bytes(body[8..16].try_into().unwrap()) as usize;
            } else if id == b"chna" {
                chna_body = Some(body);
            } else if id == b"axml" {
                axml_body = Some(body);
            }
            off += 8 + sz + (sz & 1);
        }

        let chna = chna_body.expect("128-ch ADM missing chna");
        assert_eq!(chna.len(), 4 + 128 * 40);
        assert_eq!(u16::from_le_bytes([chna[0], chna[1]]), 128);
        let axml = std::str::from_utf8(axml_body.expect("128-ch ADM missing axml")).unwrap();
        assert!(axml.contains("version=\"ITU-R_BS.2076-3\""));
        assert!(axml.contains("ATU_00000001"));
        assert!(axml.contains("ATU_00000128"));
        let decoded = wav::decode(&out.wav).expect("128-ch ADM WAV decode failed");
        assert_eq!(decoded.channels.len(), 128);

        // 2. 129 channels (2 + 127) fails closed for ADM BWF
        let mut scene_129 = scene_128.clone();
        scene_129.objects = make_objects(127);
        let err_adm = adm::encode(&scene_129).err().expect("129-ch ADM must fail closed");
        assert!(err_adm.contains("128"), "Expected 128-ch ADM error, got: {err_adm}");

        // 3. IAMF strictly preserves 28-channel Advanced-2 limit (29 ch rejected)
        let mut scene_iamf_29 = scene_128.clone();
        scene_iamf_29.objects = make_objects(27);
        let err_iamf = iamf::encode(&scene_iamf_29).err().expect("29-ch IAMF must fail closed");
        assert!(err_iamf.contains("28"), "Expected 28-ch IAMF error, got: {err_iamf}");
    }
}
