use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::config;
use flacenc::error::Verify;
use flacenc::source::MemSource;
use opus_pure::{Application, Bandwidth, MAX_PACKET_BYTES, OpusEncoder, OpusHead, Signal};
use sha2::{Digest, Sha256};

use crate::render;
use crate::scene::{
    Bed, BedKind, Codec, Interpolation, Keyframe, Loudness, Object, Profile, Scene,
    evaluate_trajectory,
};
use crate::wav;

const OBU_CODEC_CONFIG: u8 = 0;
const OBU_AUDIO_ELEMENT: u8 = 1;
const OBU_MIX_PRESENTATION: u8 = 2;
const OBU_PARAMETER_BLOCK: u8 = 3;
const OBU_TEMPORAL_DELIMITER: u8 = 4;
const OBU_AUDIO_FRAME: u8 = 5;
const OBU_SEQUENCE_HEADER: u8 = 31;

const ELEMENT_CHANNEL_BASED: u8 = 0;
const ELEMENT_SCENE_BASED: u8 = 1;
const ELEMENT_OBJECT_BASED: u8 = 2;

pub struct Output {
    pub mp4: Vec<u8>,
    pub profile: Profile,
    pub codec: Codec,
    pub channels: usize,
    pub bed_channels: usize,
    pub object_count: usize,
    pub sample_rate: u32,
    pub bit_depth: u16,
    pub duration_sec: f64,
    pub temporal_units: usize,
    pub sha256: String,
    pub loudness: Loudness,
}

fn push_uleb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn to_q78(val: f64) -> i16 {
    (val * 256.0).round().clamp(-32768.0, 32767.0) as i16
}

fn write_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + payload.len());
    out.push((obu_type & 0x1f) << 3);
    push_uleb128(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

fn write_box(fourcc: &[u8; 4], payloads: &[&[u8]]) -> Vec<u8> {
    let body_len: usize = payloads.iter().map(|p| p.len()).sum();
    let standard_total = 8u64.saturating_add(body_len as u64);
    if let Ok(total32) = u32::try_from(standard_total) {
        let mut out = Vec::with_capacity(8 + body_len);
        out.extend_from_slice(&total32.to_be_bytes());
        out.extend_from_slice(fourcc);
        for p in payloads {
            out.extend_from_slice(p);
        }
        return out;
    }
    let large_total = 16u64.saturating_add(body_len as u64);
    let mut out = Vec::with_capacity(16 + body_len);
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&large_total.to_be_bytes());
    for p in payloads {
        out.extend_from_slice(p);
    }
    out
}

fn write_full_box(fourcc: &[u8; 4], version: u8, flags: u32, payloads: &[&[u8]]) -> Vec<u8> {
    let vf = (((version as u32) & 0xff) << 24) | (flags & 0x00ff_ffff);
    let vf_bytes = vf.to_be_bytes();
    let mut all = Vec::with_capacity(1 + payloads.len());
    all.push(&vf_bytes[..]);
    all.extend_from_slice(payloads);
    write_box(fourcc, &all)
}

fn build_sequence_header_obu(profile: Profile) -> Vec<u8> {
    let code = profile.version_code();
    let payload = [b'i', b'a', b'm', b'f', code, code];
    write_obu(OBU_SEQUENCE_HEADER, &payload)
}

fn build_codec_config_obu(
    codec: Codec,
    samples_per_frame: usize,
    decoder_config: &[u8],
) -> Vec<u8> {
    let codec_id: &[u8; 4] = match codec {
        Codec::Lpcm => b"ipcm",
        Codec::Flac => b"fLaC",
        Codec::Opus => b"Opus",
    };
    let roll_distance: i16 = if codec == Codec::Opus { -4 } else { 0 };
    let mut payload = Vec::with_capacity(16 + decoder_config.len());
    push_uleb128(&mut payload, 1); // codec_config_id = 1
    payload.extend_from_slice(codec_id);
    push_uleb128(&mut payload, samples_per_frame as u64);
    payload.extend_from_slice(&roll_distance.to_be_bytes());
    payload.extend_from_slice(decoder_config);
    write_obu(OBU_CODEC_CONFIG, &payload)
}

fn build_bed_audio_element_obu(element_id: u32, bed: &Bed, substream_ids: &[usize]) -> Vec<u8> {
    let is_hoa = bed.kind == BedKind::Hoa;
    let elem_type = if is_hoa {
        ELEMENT_SCENE_BASED
    } else {
        ELEMENT_CHANNEL_BASED
    };
    let mut payload = Vec::with_capacity(64);
    push_uleb128(&mut payload, element_id as u64);
    payload.push((elem_type & 0x07) << 5);
    push_uleb128(&mut payload, 1); // codec_config_id
    push_uleb128(&mut payload, substream_ids.len() as u64);
    for &id in substream_ids {
        push_uleb128(&mut payload, id as u64);
    }
    push_uleb128(&mut payload, 0); // num_parameters

    match bed.kind {
        BedKind::Hoa => {
            let ch_count = substream_ids.len() as u8;
            push_uleb128(&mut payload, 0); // ambisonics_mode = MONO (ACN/SN3D)
            payload.push(ch_count); // output_channel_count
            payload.push(ch_count); // substream_count
            payload.push(0); // coupled_substream_count
            for i in 0..ch_count {
                payload.push(i);
            }
        }
        BedKind::Stereo => {
            // ScalableChannelLayoutConfig: 1 layer, Stereo (layout=1), 1 substream, 1 coupled
            payload.extend_from_slice(&[1 << 5, 1 << 4, 1, 1]);
        }
        BedKind::Surround51 => {
            // ScalableChannelLayoutConfig: 1 layer, 5.1 (layout=2), 4 substreams, 2 coupled
            payload.extend_from_slice(&[1 << 5, 2 << 4, 4, 2]);
        }
        BedKind::Surround714 => {
            // ScalableChannelLayoutConfig: 1 layer, 7.1.4 (layout=7), 7 substreams, 5 coupled
            payload.extend_from_slice(&[1 << 5, 7 << 4, 7, 5]);
        }
    }

    write_obu(OBU_AUDIO_ELEMENT, &payload)
}

fn build_object_audio_element_obu(
    element_id: u32,
    substream_id: usize,
    parameter_id: u32,
    obj: &Object,
    sample_rate: u32,
    samples_per_frame: usize,
) -> Vec<u8> {
    let mut param_def = Vec::with_capacity(24);
    push_uleb128(&mut param_def, 3); // param_definition_type = 3 (OAR v1.0 3D object position)
    push_uleb128(&mut param_def, parameter_id as u64);
    param_def.push(0x00); // param_definition_mode = 0
    push_uleb128(&mut param_def, sample_rate as u64);
    push_uleb128(&mut param_def, samples_per_frame as u64);
    push_uleb128(&mut param_def, samples_per_frame as u64);

    let mut initial = Vec::with_capacity(9);
    initial.push(1); // num_objects = 1
    initial.extend_from_slice(&to_q78(obj.azimuth_deg).to_be_bytes());
    initial.extend_from_slice(&to_q78(obj.elevation_deg).to_be_bytes());
    initial.extend_from_slice(&((obj.distance * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());
    initial.extend_from_slice(&((obj.spread * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());

    let mut payload = Vec::with_capacity(64);
    push_uleb128(&mut payload, element_id as u64);
    payload.push((ELEMENT_OBJECT_BASED & 0x07) << 5);
    push_uleb128(&mut payload, 1); // codec_config_id
    push_uleb128(&mut payload, 1); // num_substreams
    push_uleb128(&mut payload, substream_id as u64);
    push_uleb128(&mut payload, 1); // num_parameters
    payload.extend_from_slice(&param_def);
    push_uleb128(&mut payload, initial.len() as u64);
    payload.extend_from_slice(&initial);

    write_obu(OBU_AUDIO_ELEMENT, &payload)
}

fn build_oar_parameter_block_obu(
    parameter_id: u32,
    prev: &Keyframe,
    next: &Keyframe,
    samples_per_frame: usize,
) -> Vec<u8> {
    let anim = next.interpolation.code();
    let cp_az = next
        .control_point_azimuth_deg
        .unwrap_or((prev.azimuth_deg + next.azimuth_deg) * 0.5);
    let cp_el = next
        .control_point_elevation_deg
        .unwrap_or((prev.elevation_deg + next.elevation_deg) * 0.5);

    let mut payload = Vec::with_capacity(36);
    push_uleb128(&mut payload, parameter_id as u64);
    push_uleb128(&mut payload, samples_per_frame as u64);
    push_uleb128(&mut payload, 1); // num_subblocks
    push_uleb128(&mut payload, anim as u64);
    payload.extend_from_slice(&to_q78(prev.azimuth_deg).to_be_bytes());
    payload.extend_from_slice(&to_q78(prev.elevation_deg).to_be_bytes());
    payload.extend_from_slice(&((prev.distance * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());
    payload.extend_from_slice(&((prev.spread * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());
    payload.extend_from_slice(&to_q78(next.azimuth_deg).to_be_bytes());
    payload.extend_from_slice(&to_q78(next.elevation_deg).to_be_bytes());
    payload.extend_from_slice(&((next.distance * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());
    payload.extend_from_slice(&((next.spread * 256.0).round().clamp(0.0, 65535.0) as u16).to_be_bytes());
    if anim == 2 {
        payload.push((next.control_point_time * 255.0).round().clamp(0.0, 255.0) as u8);
        payload.extend_from_slice(&to_q78(cp_az).to_be_bytes());
        payload.extend_from_slice(&to_q78(cp_el).to_be_bytes());
    }
    write_obu(OBU_PARAMETER_BLOCK, &payload)
}

fn build_mix_presentation_obu(
    title: &str,
    elements: &[(u32, String, f64)],
    loudness: Loudness,
) -> Vec<u8> {
    let mut entries = Vec::new();
    let mut gain_param_id = 1000u64;
    for (id, label, gain_db) in elements {
        push_uleb128(&mut entries, *id as u64);
        entries.extend_from_slice(label.as_bytes());
        entries.push(0);
        entries.push(0x40); // headphones_rendering_mode = 1 (Binaural)
        push_uleb128(&mut entries, 0); // rendering_config_extension_size
        push_uleb128(&mut entries, gain_param_id);
        gain_param_id += 1;
        entries.extend_from_slice(&to_q78(*gain_db).to_be_bytes());
    }

    let mut loudness_block = Vec::with_capacity(7);
    loudness_block.push(0x01); // info_type = true_peak present
    loudness_block.extend_from_slice(&to_q78(loudness.integrated_lufs).to_be_bytes());
    loudness_block.extend_from_slice(&to_q78(loudness.digital_peak_dbfs).to_be_bytes());
    loudness_block.extend_from_slice(&to_q78(loudness.true_peak_dbtp).to_be_bytes());

    let mut stereo_layout = Vec::with_capacity(8);
    stereo_layout.push((2 << 6) | (1 << 2));
    stereo_layout.extend_from_slice(&loudness_block);

    let mut binaural_layout = Vec::with_capacity(8);
    binaural_layout.push(3 << 6);
    binaural_layout.extend_from_slice(&loudness_block);

    let mut payload = Vec::with_capacity(64 + entries.len());
    push_uleb128(&mut payload, 1); // mix_presentation_id
    push_uleb128(&mut payload, 1); // count_label
    payload.extend_from_slice(b"en-us\0");
    payload.extend_from_slice(title.as_bytes());
    payload.push(0);
    push_uleb128(&mut payload, 1); // num_sub_mixes
    push_uleb128(&mut payload, elements.len() as u64);
    payload.extend_from_slice(&entries);
    push_uleb128(&mut payload, gain_param_id); // output_mix_gain parameter_id
    payload.extend_from_slice(&0i16.to_be_bytes());
    push_uleb128(&mut payload, 2); // num_layouts
    payload.extend_from_slice(&stereo_layout);
    payload.extend_from_slice(&binaural_layout);

    write_obu(OBU_MIX_PRESENTATION, &payload)
}

fn build_audio_frame_obu(substream_id: usize, frame_bytes: &[u8]) -> Vec<u8> {
    if substream_id <= 17 {
        return write_obu(6 + substream_id as u8, frame_bytes);
    }
    let mut payload = Vec::with_capacity(4 + frame_bytes.len());
    push_uleb128(&mut payload, substream_id as u64);
    payload.extend_from_slice(frame_bytes);
    write_obu(OBU_AUDIO_FRAME, &payload)
}

fn encode_lpcm_substream_frames(
    channels: &[Vec<f32>],
    samples_per_frame: usize,
    temporal_units: usize,
    bit_depth: u16,
    seed_salt: u64,
) -> Vec<Vec<u8>> {
    let num_ch = channels.len();
    let bytes_per_sample = (bit_depth / 8) as usize;
    let mut seed = 0x517C_C1B7_2722_0A95u64 ^ seed_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut frames_out = Vec::with_capacity(temporal_units);

    for tu in 0..temporal_units {
        let start = tu * samples_per_frame;
        let mut buf = Vec::with_capacity(samples_per_frame * num_ch * bytes_per_sample);
        for f in 0..samples_per_frame {
            let idx = start + f;
            for ch in channels {
                let s = ch.get(idx).copied().unwrap_or(0.0) as f64;
                if bit_depth == 16 {
                    let q = if s == 0.0 {
                        0i16
                    } else {
                        (s.clamp(-1.0, 1.0) * 32767.0 + wav::tpdf(&mut seed))
                            .round()
                            .clamp(-32768.0, 32767.0) as i16
                    };
                    buf.extend_from_slice(&q.to_le_bytes());
                } else {
                    let q = if s == 0.0 {
                        0i32
                    } else {
                        (s.clamp(-1.0, 1.0) * 8_388_607.0 + wav::tpdf(&mut seed))
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0) as i32
                    };
                    let b = q.to_le_bytes();
                    buf.push(b[0]);
                    buf.push(b[1]);
                    buf.push(b[2]);
                }
            }
        }
        frames_out.push(buf);
    }
    frames_out
}

/// Real RFC 9639 compressed FLAC substream encoding via `flacenc 0.5.1` (Apache-2.0):
/// Uses LPC + FIXED linear prediction, mid-side stereo decorrelation, and partitioned Golomb-Rice coding.
fn encode_flac_substream_frames(
    channels: &[Vec<f32>],
    sample_rate: u32,
    samples_per_frame: usize,
    temporal_units: usize,
    bit_depth: u16,
    seed_salt: u64,
) -> Result<(Vec<u8>, Vec<Vec<u8>>), String> {
    let num_ch = channels.len();
    let total_frames = temporal_units * samples_per_frame;
    let bps = bit_depth as usize;
    let mut seed = 0xF1AC_2400_A5A5_5A5Au64 ^ seed_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);

    let mut interleaved = Vec::with_capacity(total_frames * num_ch);
    let max_val = if bit_depth == 16 {
        32_767.0
    } else {
        8_388_607.0
    };
    let min_val = if bit_depth == 16 {
        -32_768.0
    } else {
        -8_388_608.0
    };

    for f in 0..total_frames {
        for ch in channels {
            let s = ch.get(f).copied().unwrap_or(0.0) as f64;
            let q = if s == 0.0 {
                0i32
            } else {
                (s.clamp(-1.0, 1.0) * max_val + wav::tpdf(&mut seed))
                    .round()
                    .clamp(min_val, max_val) as i32
            };
            interleaved.push(q);
        }
    }

    let mut cfg = config::Encoder::default();
    cfg.block_size = samples_per_frame;
    cfg.subframe_coding.use_fixed = true;
    cfg.subframe_coding.use_lpc = true;
    cfg.subframe_coding.fixed.order_sel = config::OrderSel::BitCount;
    let verified = cfg
        .into_verified()
        .map_err(|e| format!("FLAC encoder config error: {e:?}"))?;

    let source = MemSource::from_samples(&interleaved, num_ch, bps, sample_rate as usize);
    let stream = flacenc::encode_with_fixed_block_size(&verified, source, samples_per_frame)
        .map_err(|e| format!("FLAC encoding failed: {e:?}"))?;

    if stream.frame_count() != temporal_units {
        return Err(format!(
            "FLAC frame count mismatch: got {}, expected {temporal_units}",
            stream.frame_count()
        ));
    }

    let mut si_sink = ByteSink::new();
    stream
        .stream_info()
        .write(&mut si_sink)
        .map_err(|e| format!("FLAC STREAMINFO write failed: {e:?}"))?;
    let stream_info_body = si_sink.as_slice().to_vec();

    let mut frames_out = Vec::with_capacity(temporal_units);
    for tu in 0..temporal_units {
        let frame = stream
            .frame(tu)
            .ok_or_else(|| format!("Missing FLAC frame {tu}"))?;
        let mut sink = ByteSink::new();
        frame
            .write(&mut sink)
            .map_err(|e| format!("FLAC frame write failed: {e:?}"))?;
        frames_out.push(sink.as_slice().to_vec());
    }

    Ok((stream_info_body, frames_out))
}

/// Real RFC 6716 Opus substream encoding via `opus-pure 0.2.6` (BSD-3-Clause):
/// Genuine 48 kHz Fullband CELT/Hybrid Opus packets decodable by any RFC 6716 Opus decoder.
fn encode_opus_substream_frames(
    channels: &[Vec<f32>],
    samples_per_frame: usize,
    temporal_units: usize,
    bitrate_override: Option<u32>,
) -> Result<(u16, Vec<Vec<u8>>), String> {
    let num_ch = channels.len();
    let mut enc = OpusEncoder::new(48_000, num_ch, Application::Audio)
        .map_err(|e| format!("Opus encoder init failed: {e:?}"))?;
    let default_bitrate = if num_ch == 2 { 256_000 } else { 160_000 };
    enc.bitrate_bps = bitrate_override.unwrap_or(default_bitrate) as i32;
    enc.complexity = 10;
    enc.force_bandwidth = Some(Bandwidth::Fullband);
    enc.signal_type = Some(Signal::Music);

    let pre_skip = OpusHead::for_encoder(&enc, 48_000).pre_skip;
    let mut interleaved = vec![0.0f32; samples_per_frame * num_ch];
    let mut packet = vec![0u8; MAX_PACKET_BYTES];
    let mut frames_out = Vec::with_capacity(temporal_units);

    for tu in 0..temporal_units {
        let start = tu * samples_per_frame;
        for f in 0..samples_per_frame {
            let idx = start + f;
            for (ch_i, ch) in channels.iter().enumerate() {
                interleaved[f * num_ch + ch_i] = ch.get(idx).copied().unwrap_or(0.0);
            }
        }
        let n = enc
            .encode(&interleaved, samples_per_frame, &mut packet)
            .map_err(|e| format!("Opus frame encode failed at TU {tu}: {e:?}"))?;
        frames_out.push(packet[..n].to_vec());
    }

    Ok((pre_skip, frames_out))
}

fn build_iacb_box(descriptor_obus: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(6 + descriptor_obus.len());
    payload.push(0x01); // configurationVersion = 1
    push_uleb128(&mut payload, descriptor_obus.len() as u64);
    payload.extend_from_slice(descriptor_obus);
    write_box(b"iacb", &[&payload])
}

fn build_iamf_sample_entry(
    total_channels: usize,
    sample_rate: u32,
    bit_depth: u16,
    iacb: &[u8],
) -> Vec<u8> {
    let mut header = [0u8; 28];
    header[6..8].copy_from_slice(&1u16.to_be_bytes()); // data_reference_index = 1
    header[16..18].copy_from_slice(&(total_channels.min(65535) as u16).to_be_bytes());
    header[18..20].copy_from_slice(&bit_depth.to_be_bytes());
    header[24..28].copy_from_slice(&(sample_rate << 16).to_be_bytes());
    write_box(b"iamf", &[&header, iacb])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_moov_box(
    sample_rate: u32,
    total_frames: usize,
    samples_per_frame: usize,
    total_channels: usize,
    bit_depth: u16,
    descriptor_obus: &[u8],
    sample_sizes: &[u32],
    chunk_offset: u64,
    use_co64: bool,
) -> Result<Vec<u8>, String> {
    let total_frames_u32 = u32::try_from(total_frames)
        .map_err(|_| format!("Total frames ({total_frames}) exceeds 32-bit ISO-BMFF v0 duration"))?;
    let sample_count_u32 = u32::try_from(sample_sizes.len())
        .map_err(|_| format!("Sample count ({}) exceeds 32-bit ISO-BMFF range", sample_sizes.len()))?;
    let spf_u32 = u32::try_from(samples_per_frame)
        .map_err(|_| format!("samples_per_frame ({samples_per_frame}) exceeds 32-bit range"))?;

    let mut mvhd_body = [0u8; 96];
    mvhd_body[8..12].copy_from_slice(&sample_rate.to_be_bytes());
    mvhd_body[12..16].copy_from_slice(&total_frames_u32.to_be_bytes());
    mvhd_body[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[20..22].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd_body[32..36].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[48..52].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[64..68].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd_body[92..96].copy_from_slice(&2u32.to_be_bytes());
    let mvhd = write_full_box(b"mvhd", 0, 0, &[&mvhd_body]);

    let mut tkhd_body = [0u8; 80];
    tkhd_body[8..12].copy_from_slice(&1u32.to_be_bytes());
    tkhd_body[16..20].copy_from_slice(&total_frames_u32.to_be_bytes());
    tkhd_body[32..34].copy_from_slice(&0x0100u16.to_be_bytes());
    tkhd_body[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    let tkhd = write_full_box(b"tkhd", 0, 3, &[&tkhd_body]);

    let mut mdhd_body = [0u8; 20];
    mdhd_body[8..12].copy_from_slice(&sample_rate.to_be_bytes());
    mdhd_body[12..16].copy_from_slice(&total_frames_u32.to_be_bytes());
    mdhd_body[16..18].copy_from_slice(&0x55C4u16.to_be_bytes()); // 'und'
    let mdhd = write_full_box(b"mdhd", 0, 0, &[&mdhd_body]);

    let zeros4 = [0u8; 4];
    let zeros12 = [0u8; 12];
    let hdlr = write_full_box(
        b"hdlr",
        0,
        0,
        &[&zeros4, b"soun", &zeros12, b"IAMF Spatial Audio\0"],
    );

    let smhd = write_full_box(b"smhd", 0, 0, &[&zeros4]);
    let url_box = write_full_box(b"url ", 0, 1, &[]);
    let one_be = 1u32.to_be_bytes();
    let dref = write_full_box(b"dref", 0, 0, &[&one_be, &url_box]);
    let dinf = write_box(b"dinf", &[&dref]);

    let iacb = build_iacb_box(descriptor_obus);
    let iamf_entry = build_iamf_sample_entry(total_channels, sample_rate, bit_depth, &iacb);
    let stsd = write_full_box(b"stsd", 0, 0, &[&one_be, &iamf_entry]);

    let count_be = sample_count_u32.to_be_bytes();
    let spf_be = spf_u32.to_be_bytes();
    let stts = write_full_box(b"stts", 0, 0, &[&one_be, &count_be, &spf_be]);
    let stsc = write_full_box(b"stsc", 0, 0, &[&one_be, &one_be, &count_be, &one_be]);

    let mut stsz_body = Vec::with_capacity(8 + sample_sizes.len() * 4);
    stsz_body.extend_from_slice(&0u32.to_be_bytes());
    stsz_body.extend_from_slice(&sample_count_u32.to_be_bytes());
    for &sz in sample_sizes {
        stsz_body.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = write_full_box(b"stsz", 0, 0, &[&stsz_body]);

    let chunk_offset_box = if use_co64 {
        let offset64_be = chunk_offset.to_be_bytes();
        write_full_box(b"co64", 0, 0, &[&one_be, &offset64_be])
    } else {
        let offset32 = u32::try_from(chunk_offset)
            .map_err(|_| format!("MP4 chunk offset {chunk_offset} exceeds 32-bit stco range"))?;
        let offset32_be = offset32.to_be_bytes();
        write_full_box(b"stco", 0, 0, &[&one_be, &offset32_be])
    };

    let stbl = write_box(b"stbl", &[&stsd, &stts, &stsc, &stsz, &chunk_offset_box]);
    let minf = write_box(b"minf", &[&smhd, &dinf, &stbl]);
    let mdia = write_box(b"mdia", &[&mdhd, &hdlr, &minf]);
    let trak = write_box(b"trak", &[&tkhd, &mdia]);
    Ok(write_box(b"moov", &[&mvhd, &trak]))
}

/// Encode a spatial scene into a spec-compliant IAMF v2.0.0 ISO-BMFF MP4 container
/// with real RFC-6716 Opus (`opus-pure`), real LPC+Rice compressed FLAC (`flacenc`), or TPDF LPCM.
pub fn encode(scene: &Scene) -> Result<Output, String> {
    let prepared = scene.prepare(true)?;

    // Build substreams following IAMF §3.6.2 (coupled stereo pairs first, then mono substreams)
    let mut bed_substream_ids = Vec::new();
    let mut substreams: Vec<Vec<Vec<f32>>> = Vec::new();
    match scene.bed.kind {
        BedKind::Stereo => {
            bed_substream_ids.push(0);
            substreams.push(vec![
                prepared.bed_audio[0].clone(),
                prepared.bed_audio[1].clone(),
            ]);
        }
        BedKind::Surround51 => {
            // Input WAV order: L(0), R(1), C(2), LFE(3), Ls(4), Rs(5)
            // IAMF 5.1 substream order: [L,R] coupled, [Ls,Rs] coupled, [C] mono, [LFE] mono
            let pairs = [(0, 1), (4, 5)];
            for (l, r) in pairs {
                bed_substream_ids.push(substreams.len());
                substreams.push(vec![
                    prepared.bed_audio[l].clone(),
                    prepared.bed_audio[r].clone(),
                ]);
            }
            for mono_idx in [2, 3] {
                bed_substream_ids.push(substreams.len());
                substreams.push(vec![prepared.bed_audio[mono_idx].clone()]);
            }
        }
        BedKind::Surround714 => {
            // Input WAV order: L(0), R(1), C(2), LFE(3), Ls(4), Rs(5), Lrs(6), Rrs(7), Ltf(8), Rtf(9), Ltb(10), Rtb(11)
            // IAMF 7.1.4 substream order: 5 coupled pairs, then C & LFE mono
            let pairs = [(0, 1), (4, 5), (6, 7), (8, 9), (10, 11)];
            for (l, r) in pairs {
                bed_substream_ids.push(substreams.len());
                substreams.push(vec![
                    prepared.bed_audio[l].clone(),
                    prepared.bed_audio[r].clone(),
                ]);
            }
            for mono_idx in [2, 3] {
                bed_substream_ids.push(substreams.len());
                substreams.push(vec![prepared.bed_audio[mono_idx].clone()]);
            }
        }
        BedKind::Hoa => {
            for ch in &prepared.bed_audio {
                bed_substream_ids.push(substreams.len());
                substreams.push(vec![ch.clone()]);
            }
        }
    }

    let mut object_substream_ids = Vec::with_capacity(scene.objects.len());
    for obj_pcm in &prepared.object_audio {
        object_substream_ids.push(substreams.len());
        substreams.push(vec![obj_pcm.clone()]);
    }

    // Encode all substreams with the selected real codec
    let mut substream_frames: Vec<Vec<Vec<u8>>> = Vec::with_capacity(substreams.len());
    let mut opus_pre_skip: u16 = 312;
    let mut first_flac_stream_info: Option<Vec<u8>> = None;

    for (s_idx, chs) in substreams.iter().enumerate() {
        match scene.codec {
            Codec::Lpcm => {
                substream_frames.push(encode_lpcm_substream_frames(
                    chs,
                    prepared.samples_per_frame,
                    prepared.temporal_units,
                    scene.bit_depth,
                    s_idx as u64,
                ));
            }
            Codec::Flac => {
                let (si_body, frames) = encode_flac_substream_frames(
                    chs,
                    prepared.sample_rate,
                    prepared.samples_per_frame,
                    prepared.temporal_units,
                    scene.bit_depth,
                    s_idx as u64,
                )?;
                if first_flac_stream_info.is_none() {
                    first_flac_stream_info = Some(si_body);
                }
                substream_frames.push(frames);
            }
            Codec::Opus => {
                let (pre_skip, frames) = encode_opus_substream_frames(
                    chs,
                    prepared.samples_per_frame,
                    prepared.temporal_units,
                    scene.opus_bitrate_bps,
                )?;
                if s_idx == 0 {
                    opus_pre_skip = pre_skip;
                }
                substream_frames.push(frames);
            }
        }
    }

    // Build CodecConfig decoder_config bytes
    let decoder_config = match scene.codec {
        Codec::Lpcm => {
            let mut dc = Vec::with_capacity(6);
            dc.push(1); // little-endian PCM
            dc.push(scene.bit_depth as u8);
            dc.extend_from_slice(&prepared.sample_rate.to_be_bytes());
            dc
        }
        Codec::Opus => {
            let mut dc = Vec::with_capacity(11);
            dc.push(1); // version
            dc.push(2); // IAMF §3.5.1: output_channel_count MUST be 2
            dc.extend_from_slice(&opus_pre_skip.to_be_bytes());
            dc.extend_from_slice(&prepared.sample_rate.to_be_bytes());
            dc.extend_from_slice(&0i16.to_be_bytes()); // output_gain
            dc.push(0); // channel_mapping_family
            dc
        }
        Codec::Flac => {
            let mut si = first_flac_stream_info.ok_or_else(|| "Missing FLAC STREAMINFO".to_string())?;
            if si.len() != 34 {
                return Err(format!("Unexpected FLAC STREAMINFO length: {}", si.len()));
            }
            // Per IAMF §3.5.3: for multi-substream scenes, set min/max frame size & MD5 to 0
            if substreams.len() > 1 {
                for b in &mut si[4..10] {
                    *b = 0;
                }
                for b in &mut si[18..34] {
                    *b = 0;
                }
            }
            let mut dc = Vec::with_capacity(38);
            dc.extend_from_slice(&[0x80, 0x00, 0x00, 34]); // last metadata block = 1, type = 0 (STREAMINFO)
            dc.extend_from_slice(&si);
            dc
        }
    };

    // Determine real loudness metadata: use user-supplied loudness, or measure actual aom-roar binaural render!
    let loudness = match scene.loudness {
        Some(l) => l,
        None => {
            let bin = render::binaural(scene, &prepared)?;
            Loudness {
                integrated_lufs: bin.meter.lufs,
                digital_peak_dbfs: bin.meter.peak,
                true_peak_dbtp: bin.meter.true_peak,
            }
        }
    };

    // Assemble Descriptor OBUs
    let profile = prepared.profile.ok_or_else(|| {
        format!(
            "Total channel count ({}) exceeds IAMF v2.0.0 Advanced-2 limit of {} channels",
            prepared.total_channels,
            crate::scene::MAX_ADVANCED_2_CH
        )
    })?;
    let mut descriptor_obus = Vec::new();
    descriptor_obus.extend_from_slice(&build_sequence_header_obu(profile));
    descriptor_obus.extend_from_slice(&build_codec_config_obu(
        scene.codec,
        prepared.samples_per_frame,
        &decoder_config,
    ));
    descriptor_obus.extend_from_slice(&build_bed_audio_element_obu(
        1,
        &scene.bed,
        &bed_substream_ids,
    ));

    let mut mix_elements = vec![(1u32, scene.bed.label.clone(), scene.bed.gain_db)];
    let mut object_metas: Vec<(u32, Vec<Keyframe>)> = Vec::with_capacity(scene.objects.len());

    for (idx, obj) in scene.objects.iter().enumerate() {
        let element_id = 2 + idx as u32;
        let substream_id = object_substream_ids[idx];
        let parameter_id = 100 + idx as u32;
        descriptor_obus.extend_from_slice(&build_object_audio_element_obu(
            element_id,
            substream_id,
            parameter_id,
            obj,
            prepared.sample_rate,
            prepared.samples_per_frame,
        ));
        mix_elements.push((element_id, obj.name.clone(), obj.gain_db));
        object_metas.push((parameter_id, obj.sorted_keyframes()));
    }

    descriptor_obus.extend_from_slice(&build_mix_presentation_obu(
        &scene.title,
        &mix_elements,
        loudness,
    ));

    // Build Temporal Units inside mdat
    let temporal_delimiter = write_obu(OBU_TEMPORAL_DELIMITER, &[]);
    let mut mdat_payload = Vec::new();
    let mut sample_sizes = Vec::with_capacity(prepared.temporal_units);

    for tu in 0..prepared.temporal_units {
        let start_frame = tu * prepared.samples_per_frame;
        let unit_time = (start_frame as f64) / (prepared.sample_rate as f64);
        let next_time = ((start_frame + prepared.samples_per_frame) as f64) / (prepared.sample_rate as f64);

        let tu_start = mdat_payload.len();
        mdat_payload.extend_from_slice(&temporal_delimiter);

        // IAMF §3.8: emit OAR parameter block OBU continuously per temporal unit with
        // linear interpolation across [unit_time, next_time] evaluated along the keyframe trajectory.
        for (param_id, kfs) in &object_metas {
            let (az0, el0, d0, sp0) = evaluate_trajectory(kfs, unit_time);
            let (az1, el1, d1, sp1) = evaluate_trajectory(kfs, next_time);
            let kf_start = Keyframe {
                time_sec: unit_time,
                azimuth_deg: az0,
                elevation_deg: el0,
                distance: d0,
                spread: sp0,
                interpolation: Interpolation::Linear,
                control_point_time: 0.5,
                control_point_azimuth_deg: None,
                control_point_elevation_deg: None,
            };
            let kf_end = Keyframe {
                time_sec: next_time,
                azimuth_deg: az1,
                elevation_deg: el1,
                distance: d1,
                spread: sp1,
                interpolation: Interpolation::Linear,
                control_point_time: 0.5,
                control_point_azimuth_deg: None,
                control_point_elevation_deg: None,
            };
            mdat_payload.extend_from_slice(&build_oar_parameter_block_obu(
                *param_id,
                &kf_start,
                &kf_end,
                prepared.samples_per_frame,
            ));
        }

        for (s_idx, frames) in substream_frames.iter().enumerate() {
            mdat_payload.extend_from_slice(&build_audio_frame_obu(s_idx, &frames[tu]));
        }

        let tu_size = u32::try_from(mdat_payload.len() - tu_start)
            .map_err(|_| format!("Temporal unit {tu} size exceeds 32-bit ISO-BMFF sample limit"))?;
        sample_sizes.push(tu_size);
    }

    let ftyp = write_box(b"ftyp", &[b"iso6", &0u32.to_be_bytes(), b"iso6iamfmp41"]);
    let mdat_header_len: u64 = if 8u64.saturating_add(mdat_payload.len() as u64) > u32::MAX as u64 {
        16
    } else {
        8
    };
    let moov_placeholder = build_moov_box(
        prepared.sample_rate,
        prepared.total_frames,
        prepared.samples_per_frame,
        prepared.total_channels,
        scene.bit_depth,
        &descriptor_obus,
        &sample_sizes,
        0,
        false,
    )?;
    let offset_32 = (ftyp.len() as u64)
        .checked_add(moov_placeholder.len() as u64)
        .and_then(|v| v.checked_add(mdat_header_len))
        .ok_or_else(|| "MP4 mdat offset overflow".to_string())?;
    let moov = if u32::try_from(offset_32).is_ok() {
        build_moov_box(
            prepared.sample_rate,
            prepared.total_frames,
            prepared.samples_per_frame,
            prepared.total_channels,
            scene.bit_depth,
            &descriptor_obus,
            &sample_sizes,
            offset_32,
            false,
        )?
    } else {
        let moov_placeholder_64 = build_moov_box(
            prepared.sample_rate,
            prepared.total_frames,
            prepared.samples_per_frame,
            prepared.total_channels,
            scene.bit_depth,
            &descriptor_obus,
            &sample_sizes,
            0,
            true,
        )?;
        let offset_64 = (ftyp.len() as u64)
            .checked_add(moov_placeholder_64.len() as u64)
            .and_then(|v| v.checked_add(mdat_header_len))
            .ok_or_else(|| "MP4 64-bit mdat offset overflow".to_string())?;
        build_moov_box(
            prepared.sample_rate,
            prepared.total_frames,
            prepared.samples_per_frame,
            prepared.total_channels,
            scene.bit_depth,
            &descriptor_obus,
            &sample_sizes,
            offset_64,
            true,
        )?
    };
    let mdat = write_box(b"mdat", &[&mdat_payload]);

    let mut mp4 = Vec::with_capacity(ftyp.len() + moov.len() + mdat.len());
    mp4.extend_from_slice(&ftyp);
    mp4.extend_from_slice(&moov);
    mp4.extend_from_slice(&mdat);

    let sha256 = render::hex(&Sha256::digest(&mp4));

    Ok(Output {
        mp4,
        profile,
        codec: scene.codec,
        channels: prepared.total_channels,
        bed_channels: prepared.bed_channels,
        object_count: scene.objects.len(),
        sample_rate: prepared.sample_rate,
        bit_depth: scene.bit_depth,
        duration_sec: prepared.duration_sec,
        temporal_units: prepared.temporal_units,
        sha256,
        loudness,
    })
}
