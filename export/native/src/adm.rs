use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::render;
use crate::scene::{
    BedKind, Container, Interpolation, Loudness, Scene, evaluate_trajectory, polar_to_cartesian,
};
use crate::wav;

const GUID_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

const GUID_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

pub struct AdmOutput {
    pub wav: Vec<u8>,
    pub container: Container,
    pub channels: usize,
    pub bed_channels: usize,
    pub object_count: usize,
    pub sample_rate: u32,
    pub bit_depth: u16,
    pub duration_sec: f64,
    pub sha256: String,
    pub loudness: Loudness,
    pub axml_bytes: usize,
    pub chna_tracks: usize,
}

struct Speaker {
    label: &'static str,
    az: f64,
    el: f64,
    lfe: bool,
}

const STEREO_SPEAKERS: &[Speaker] = &[
    Speaker { label: "M+030", az: 30.0, el: 0.0, lfe: false },
    Speaker { label: "M-030", az: -30.0, el: 0.0, lfe: false },
];

const SURROUND_51_SPEAKERS: &[Speaker] = &[
    Speaker { label: "M+030", az: 30.0, el: 0.0, lfe: false },
    Speaker { label: "M-030", az: -30.0, el: 0.0, lfe: false },
    Speaker { label: "M+000", az: 0.0, el: 0.0, lfe: false },
    Speaker { label: "LFE1", az: 0.0, el: -15.0, lfe: true },
    Speaker { label: "M+110", az: 110.0, el: 0.0, lfe: false },
    Speaker { label: "M-110", az: -110.0, el: 0.0, lfe: false },
];

const SURROUND_714_SPEAKERS: &[Speaker] = &[
    Speaker { label: "M+030", az: 30.0, el: 0.0, lfe: false },
    Speaker { label: "M-030", az: -30.0, el: 0.0, lfe: false },
    Speaker { label: "M+000", az: 0.0, el: 0.0, lfe: false },
    Speaker { label: "LFE1", az: 0.0, el: -15.0, lfe: true },
    Speaker { label: "M+090", az: 90.0, el: 0.0, lfe: false },
    Speaker { label: "M-090", az: -90.0, el: 0.0, lfe: false },
    Speaker { label: "M+135", az: 135.0, el: 0.0, lfe: false },
    Speaker { label: "M-135", az: -135.0, el: 0.0, lfe: false },
    Speaker { label: "U+030", az: 30.0, el: 30.0, lfe: false },
    Speaker { label: "U-030", az: -30.0, el: 30.0, lfe: false },
    Speaker { label: "U+110", az: 110.0, el: 30.0, lfe: false },
    Speaker { label: "U-110", az: -110.0, el: 30.0, lfe: false },
];

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

fn format_adm_time(seconds: f64) -> String {
    let clamped = seconds.max(0.0);
    let total_us = (clamped * 100_000.0).round() as u64;
    let frac = total_us % 100_000;
    let total_sec = total_us / 100_000;
    let s = total_sec % 60;
    let m = (total_sec / 60) % 60;
    let h = total_sec / 3600;
    format!("{h:02}:{m:02}:{s:02}.{frac:05}")
}

fn acn_order_degree(acn: usize) -> (i32, i32) {
    let order = (acn as f64).sqrt().floor() as i32;
    let degree = (acn as i32) - order * order - order;
    (order, degree)
}

fn push_padded_ascii(out: &mut Vec<u8>, s: &str, width: usize) {
    let bytes = s.as_bytes();
    let take = bytes.len().min(width);
    out.extend_from_slice(&bytes[..take]);
    for _ in take..width {
        out.push(0);
    }
}

/// Computes the current UTC date (`YYYY-MM-DD`) and time (`HH:MM:SS`) dynamically from `SystemTime::now()`
/// using Howard Hinnant's proleptic Gregorian civil-from-days calendar conversion.
fn utc_date_time_now() -> (String, String, u64) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    (
        format!("{year:04}-{month:02}-{day:02}"),
        format!("{hour:02}:{min:02}:{sec:02}"),
        secs,
    )
}

fn encode_ebu_loudness(value_db: f64) -> i16 {
    if !value_db.is_finite() {
        return 0x7FFF;
    }
    (value_db * 100.0).round().clamp(-32_767.0, 32_766.0) as i16
}

/// Builds a valid 602-byte EBU Tech 3285 v2 Broadcast Wave Extension (`bext`) chunk.
fn build_bext(title: &str, loudness: Loudness) -> Vec<u8> {
    let (date_str, time_str, unix_secs) = utc_date_time_now();
    let mut ref_hasher = Sha256::new();
    ref_hasher.update(title.as_bytes());
    ref_hasher.update(unix_secs.to_le_bytes());
    let ref_hex = render::hex(&ref_hasher.finalize());
    let orig_ref = format!("ADM{}", &ref_hex[..29]);

    let mut body = Vec::with_capacity(602);
    push_padded_ascii(&mut body, title, 256);               // Description (256)
    push_padded_ascii(&mut body, "Studio ADM Mastering", 32); // Originator (32)
    push_padded_ascii(&mut body, &orig_ref, 32);            // OriginatorReference (32)
    push_padded_ascii(&mut body, &date_str, 10);            // OriginationDate YYYY-MM-DD (10)
    push_padded_ascii(&mut body, &time_str, 8);             // OriginationTime HH:MM:SS (8)
    body.extend_from_slice(&0u64.to_le_bytes());            // TimeReference (8)
    body.extend_from_slice(&2u16.to_le_bytes());            // Version = 2 (EBU Tech 3285 v2) (2)
    body.extend_from_slice(&[0u8; 64]);                     // UMID (64)
    body.extend_from_slice(&encode_ebu_loudness(loudness.integrated_lufs).to_le_bytes()); // LoudnessValue (2)
    body.extend_from_slice(&0i16.to_le_bytes());            // LoudnessRange (2)
    body.extend_from_slice(&encode_ebu_loudness(loudness.true_peak_dbtp).to_le_bytes());  // MaxTruePeakLevel (2)
    body.extend_from_slice(&0x7FFFi16.to_le_bytes());       // MaxMomentaryLoudness undefined (2)
    body.extend_from_slice(&0x7FFFi16.to_le_bytes());       // MaxShortTermLoudness undefined (2)
    body.extend_from_slice(&[0u8; 180]);                    // Reserved (180)
    debug_assert_eq!(body.len(), 602);
    body
}

struct TrackEntry {
    track_index: u16,
    uid: String,
    track_ref: String,
    stream_ref: String,
    channel_ref: String,
    pack_ref: String,
}

fn build_chna(entries: &[TrackEntry]) -> Vec<u8> {
    let count = entries.len() as u16;
    let mut body = Vec::with_capacity(4 + entries.len() * 40);
    body.extend_from_slice(&count.to_le_bytes()); // numTracks
    body.extend_from_slice(&count.to_le_bytes()); // numUIDs
    for e in entries {
        body.extend_from_slice(&e.track_index.to_le_bytes());
        push_padded_ascii(&mut body, &e.uid, 12);
        push_padded_ascii(&mut body, &e.track_ref, 14);
        push_padded_ascii(&mut body, &e.pack_ref, 11);
        body.push(0x00); // padding byte -> 40 bytes per audioID
    }
    body
}

fn build_axml(
    scene: &Scene,
    bed_channels: usize,
    duration_sec: f64,
    sample_rate: u32,
    bit_depth: u16,
    loudness: Loudness,
    entries: &[TrackEntry],
) -> String {
    let end_time = format_adm_time(duration_sec);
    let title = escape_xml(&scene.title);
    let bed_label = escape_xml(&scene.bed.label);

    let (bed_type_label, bed_type_def, bed_pack_id) = match scene.bed.kind {
        BedKind::Hoa => ("0004", "HOA", "AP_00041001"),
        _ => ("0001", "DirectSpeakers", "AP_00011001"),
    };

    let mut xml = String::with_capacity(4096 + entries.len() * 512);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<ebuCoreMain xmlns=\"urn:ebu:metadata-schema:ebuCore_2016\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\n");
    xml.push_str("  <coreMetadata>\n");
    xml.push_str("    <format>\n");
    xml.push_str("      <audioFormatExtended version=\"ITU-R_BS.2076-2\">\n");

    // Programme
    xml.push_str(&format!(
        "        <audioProgramme audioProgrammeID=\"APR_1001\" audioProgrammeName=\"{title}\" start=\"00:00:00.00000\" end=\"{end_time}\">\n"
    ));
    xml.push_str("          <audioContentIDRef>ACO_1001</audioContentIDRef>\n");
    if !scene.objects.is_empty() {
        xml.push_str("          <audioContentIDRef>ACO_1002</audioContentIDRef>\n");
    }
    xml.push_str("          <loudnessMetadata>\n");
    xml.push_str(&format!(
        "            <integratedLoudness>{:.2}</integratedLoudness>\n",
        loudness.integrated_lufs
    ));
    xml.push_str(&format!(
        "            <maxTruePeak>{:.2}</maxTruePeak>\n",
        loudness.true_peak_dbtp
    ));
    xml.push_str("          </loudnessMetadata>\n");
    xml.push_str("        </audioProgramme>\n");

    // Content: Bed
    xml.push_str(&format!(
        "        <audioContent audioContentID=\"ACO_1001\" audioContentName=\"{bed_label}\">\n"
    ));
    xml.push_str("          <audioObjectIDRef>AO_1001</audioObjectIDRef>\n");
    xml.push_str("        </audioContent>\n");

    // Content: Objects
    if !scene.objects.is_empty() {
        xml.push_str("        <audioContent audioContentID=\"ACO_1002\" audioContentName=\"Spatial Objects\">\n");
        for idx in 0..scene.objects.len() {
            xml.push_str(&format!(
                "          <audioObjectIDRef>AO_{:04}</audioObjectIDRef>\n",
                1002 + idx
            ));
        }
        xml.push_str("        </audioContent>\n");
    }

    // AudioObject: Bed
    xml.push_str(&format!(
        "        <audioObject audioObjectID=\"AO_1001\" audioObjectName=\"{bed_label}\" start=\"00:00:00.00000\" duration=\"{end_time}\">\n"
    ));
    xml.push_str(&format!(
        "          <gain gainUnit=\"dB\">{:.2}</gain>\n",
        scene.bed.gain_db
    ));
    xml.push_str(&format!(
        "          <audioPackFormatIDRef>{bed_pack_id}</audioPackFormatIDRef>\n"
    ));
    for entry in &entries[..bed_channels] {
        xml.push_str(&format!(
            "          <audioTrackUIDRef>{}</audioTrackUIDRef>\n",
            entry.uid
        ));
    }
    xml.push_str("        </audioObject>\n");

    // AudioObjects: Discrete 3D Objects
    for (idx, obj) in scene.objects.iter().enumerate() {
        let entry = &entries[bed_channels + idx];
        let obj_name = escape_xml(&obj.name);
        xml.push_str(&format!(
            "        <audioObject audioObjectID=\"AO_{:04}\" audioObjectName=\"{obj_name}\" start=\"00:00:00.00000\" duration=\"{end_time}\">\n",
            1002 + idx
        ));
        xml.push_str(&format!(
            "          <gain gainUnit=\"dB\">{:.2}</gain>\n",
            obj.gain_db
        ));
        xml.push_str(&format!(
            "          <audioPackFormatIDRef>{}</audioPackFormatIDRef>\n",
            entry.pack_ref
        ));
        xml.push_str(&format!(
            "          <audioTrackUIDRef>{}</audioTrackUIDRef>\n",
            entry.uid
        ));
        xml.push_str("        </audioObject>\n");
    }

    // AudioPackFormat: Bed
    xml.push_str(&format!(
        "        <audioPackFormat audioPackFormatID=\"{bed_pack_id}\" audioPackFormatName=\"{bed_label}\" typeLabel=\"{bed_type_label}\" typeDefinition=\"{bed_type_def}\">\n"
    ));
    for entry in &entries[..bed_channels] {
        xml.push_str(&format!(
            "          <audioChannelFormatIDRef>{}</audioChannelFormatIDRef>\n",
            entry.channel_ref
        ));
    }
    xml.push_str("        </audioPackFormat>\n");

    // AudioPackFormats: Objects
    for (idx, obj) in scene.objects.iter().enumerate() {
        let entry = &entries[bed_channels + idx];
        let obj_name = escape_xml(&obj.name);
        xml.push_str(&format!(
            "        <audioPackFormat audioPackFormatID=\"{}\" audioPackFormatName=\"{obj_name}\" typeLabel=\"0003\" typeDefinition=\"Objects\">\n",
            entry.pack_ref
        ));
        xml.push_str(&format!(
            "          <audioChannelFormatIDRef>{}</audioChannelFormatIDRef>\n",
            entry.channel_ref
        ));
        xml.push_str("        </audioPackFormat>\n");
    }

    // AudioChannelFormats: Bed
    let speakers: Option<&[Speaker]> = match scene.bed.kind {
        BedKind::Stereo => Some(STEREO_SPEAKERS),
        BedKind::Surround51 => Some(SURROUND_51_SPEAKERS),
        BedKind::Surround714 => Some(SURROUND_714_SPEAKERS),
        BedKind::Hoa => None,
    };

    for (ch_i, entry) in entries[..bed_channels].iter().enumerate() {
        if let Some(spks) = speakers {
            let spk = &spks[ch_i];
            xml.push_str(&format!(
                "        <audioChannelFormat audioChannelFormatID=\"{}\" audioChannelFormatName=\"{}\" typeLabel=\"0001\" typeDefinition=\"DirectSpeakers\">\n",
                entry.channel_ref, spk.label
            ));
            if spk.lfe {
                xml.push_str("          <frequency typeDefinition=\"lowPass\">120</frequency>\n");
            }
            xml.push_str(&format!(
                "          <audioBlockFormat audioBlockFormatID=\"AB_{}_00000001\">\n",
                &entry.channel_ref[3..]
            ));
            xml.push_str(&format!(
                "            <speakerLabel>{}</speakerLabel>\n",
                spk.label
            ));
            xml.push_str(&format!(
                "            <position coordinate=\"azimuth\">{:.2}</position>\n",
                spk.az
            ));
            xml.push_str(&format!(
                "            <position coordinate=\"elevation\">{:.2}</position>\n",
                spk.el
            ));
            xml.push_str("            <position coordinate=\"distance\">1.00</position>\n");
            xml.push_str("          </audioBlockFormat>\n");
            xml.push_str("        </audioChannelFormat>\n");
        } else {
            let (order, degree) = acn_order_degree(ch_i);
            xml.push_str(&format!(
                "        <audioChannelFormat audioChannelFormatID=\"{}\" audioChannelFormatName=\"ACN_{ch_i}\" typeLabel=\"0004\" typeDefinition=\"HOA\">\n",
                entry.channel_ref
            ));
            xml.push_str(&format!(
                "          <audioBlockFormat audioBlockFormatID=\"AB_{}_00000001\">\n",
                &entry.channel_ref[3..]
            ));
            xml.push_str(&format!("            <order>{order}</order>\n"));
            xml.push_str(&format!("            <degree>{degree}</degree>\n"));
            xml.push_str("            <normalization>SN3D</normalization>\n");
            xml.push_str("          </audioBlockFormat>\n");
            xml.push_str("        </audioChannelFormat>\n");
        }
    }

    // AudioChannelFormats: Discrete 3D Objects (with sampled STEP / LINEAR / INTER_BEZIER trajectories)
    for (idx, obj) in scene.objects.iter().enumerate() {
        let entry = &entries[bed_channels + idx];
        let obj_name = escape_xml(&obj.name);
        let kfs = obj.sorted_keyframes();

        xml.push_str(&format!(
            "        <audioChannelFormat audioChannelFormatID=\"{}\" audioChannelFormatName=\"{obj_name}\" typeLabel=\"0003\" typeDefinition=\"Objects\">\n",
            entry.channel_ref
        ));

        // Emit ADM audioBlockFormat blocks across the object's trajectory.
        // Emit exact single native ADM blocks for STEP and LINEAR segments, and subdivide ONLY
        // INTER_BEZIER curved segments into 20 ms blocks so ITU-R BS.2076 renderers follow exact
        // curves without exploding XML block counts on linear or static trajectories.
        let mut blocks: Vec<(f64, f64, f64, f64, f64, f64, bool)> = Vec::new();
        let eps = 1e-6f64;
        if kfs.len() == 1 {
            let k = &kfs[0];
            blocks.push((
                0.0,
                duration_sec,
                k.azimuth_deg,
                k.elevation_deg,
                k.distance,
                k.spread,
                false,
            ));
        } else {
            let pos_differs = |a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)| -> bool {
                (a.0 - b.0).abs() > 1e-6
                    || (a.1 - b.1).abs() > 1e-6
                    || (a.2 - b.2).abs() > 1e-6
                    || (a.3 - b.3).abs() > 1e-6
            };
            let mut last_pos: Option<(f64, f64, f64, f64)> = None;

            let first_t = kfs[0].time_sec.clamp(0.0, duration_sec);
            if first_t > eps {
                let p0 = (
                    kfs[0].azimuth_deg,
                    kfs[0].elevation_deg,
                    kfs[0].distance,
                    kfs[0].spread,
                );
                blocks.push((0.0, first_t, p0.0, p0.1, p0.2, p0.3, true));
                last_pos = Some(p0);
            }

            for pair in kfs.windows(2) {
                let prev = &pair[0];
                let next = &pair[1];
                let seg_start = prev.time_sec.clamp(0.0, duration_sec);
                let seg_end = next.time_sec.clamp(0.0, duration_sec);
                if seg_end <= seg_start + eps {
                    continue;
                }
                match next.interpolation {
                    Interpolation::Step => {
                        let p = (
                            prev.azimuth_deg,
                            prev.elevation_deg,
                            prev.distance,
                            prev.spread,
                        );
                        blocks.push((seg_start, seg_end - seg_start, p.0, p.1, p.2, p.3, true));
                        last_pos = Some(p);
                    }
                    Interpolation::Linear => {
                        let start_pos = evaluate_trajectory(&kfs, seg_start);
                        let needs_anchor = match last_pos {
                            None => true,
                            Some(lp) => pos_differs(lp, start_pos),
                        };
                        if needs_anchor {
                            blocks.push((
                                seg_start,
                                0.0,
                                start_pos.0,
                                start_pos.1,
                                start_pos.2,
                                start_pos.3,
                                true,
                            ));
                        }
                        let end_pos = if (seg_end - next.time_sec).abs() <= eps {
                            (
                                next.azimuth_deg,
                                next.elevation_deg,
                                next.distance,
                                next.spread,
                            )
                        } else {
                            evaluate_trajectory(&kfs, seg_end)
                        };
                        blocks.push((
                            seg_start,
                            seg_end - seg_start,
                            end_pos.0,
                            end_pos.1,
                            end_pos.2,
                            end_pos.3,
                            false,
                        ));
                        last_pos = Some(end_pos);
                    }
                    Interpolation::Bezier => {
                        let start_pos = evaluate_trajectory(&kfs, seg_start);
                        let needs_anchor = match last_pos {
                            None => true,
                            Some(lp) => pos_differs(lp, start_pos),
                        };
                        if needs_anchor {
                            blocks.push((
                                seg_start,
                                0.0,
                                start_pos.0,
                                start_pos.1,
                                start_pos.2,
                                start_pos.3,
                                true,
                            ));
                            last_pos = Some(start_pos);
                        }
                        let step_sec = 0.02f64;
                        let mut t = seg_start;
                        while t < seg_end - eps {
                            let mut dur = (seg_end - t).min(step_sec);
                            if (seg_end - (t + dur)).abs() <= eps {
                                dur = seg_end - t;
                            }
                            let t_end = (t + dur).min(seg_end);
                            let p_end = if (t_end - next.time_sec).abs() <= eps {
                                (
                                    next.azimuth_deg,
                                    next.elevation_deg,
                                    next.distance,
                                    next.spread,
                                )
                            } else {
                                evaluate_trajectory(&kfs, t_end)
                            };
                            blocks.push((t, dur, p_end.0, p_end.1, p_end.2, p_end.3, false));
                            last_pos = Some(p_end);
                            t += dur;
                        }
                    }
                }
            }

            let last_kf = kfs.last().unwrap();
            let last_t = last_kf.time_sec.clamp(0.0, duration_sec);
            if last_t < duration_sec - eps {
                let pf = (
                    last_kf.azimuth_deg,
                    last_kf.elevation_deg,
                    last_kf.distance,
                    last_kf.spread,
                );
                let is_step = match last_pos {
                    None => true,
                    Some(lp) => pos_differs(lp, pf),
                };
                blocks.push((last_t, duration_sec - last_t, pf.0, pf.1, pf.2, pf.3, is_step));
            } else if blocks.is_empty() {
                let p = evaluate_trajectory(&kfs, 0.0);
                blocks.push((0.0, duration_sec, p.0, p.1, p.2, p.3, false));
            }
        }

        for (b_idx, (rtime, dur, az, el, dist, spread, is_step)) in blocks.iter().enumerate() {
            let (x, y, z) = polar_to_cartesian(*az, *el, *dist);
            let jump_len = if *is_step { 0.0 } else { *dur };
            let width_deg = (spread.clamp(0.0, 1.0) * 180.0).min(180.0);
            xml.push_str(&format!(
                "          <audioBlockFormat audioBlockFormatID=\"AB_{}_{:08}\" rtime=\"{}\" duration=\"{}\">\n",
                &entry.channel_ref[3..],
                b_idx + 1,
                format_adm_time(*rtime),
                format_adm_time(*dur)
            ));
            xml.push_str("            <cartesian>1</cartesian>\n");
            xml.push_str(&format!(
                "            <position coordinate=\"X\">{x:.5}</position>\n"
            ));
            xml.push_str(&format!(
                "            <position coordinate=\"Y\">{y:.5}</position>\n"
            ));
            xml.push_str(&format!(
                "            <position coordinate=\"Z\">{z:.5}</position>\n"
            ));
            xml.push_str(&format!(
                "            <jumpPosition interpolationLength=\"{}\">{}</jumpPosition>\n",
                format_adm_time(jump_len),
                if *is_step { 1 } else { 0 }
            ));
            if width_deg > 0.0 {
                xml.push_str(&format!("            <width>{width_deg:.2}</width>\n"));
            }
            xml.push_str("          </audioBlockFormat>\n");
        }
        xml.push_str("        </audioChannelFormat>\n");
    }

    // AudioStreamFormat, AudioTrackFormat, AudioTrackUID per channel
    for (idx, entry) in entries.iter().enumerate() {
        let is_bed = idx < bed_channels;
        let (tl, td) = if is_bed {
            (bed_type_label, bed_type_def)
        } else {
            ("0003", "Objects")
        };
        xml.push_str(&format!(
            "        <audioStreamFormat audioStreamFormatID=\"{}\" audioStreamFormatName=\"Stream_{}\" formatLabel=\"0001\" formatDefinition=\"PCM\">\n",
            entry.stream_ref, entry.track_index
        ));
        xml.push_str(&format!(
            "          <audioChannelFormatIDRef>{}</audioChannelFormatIDRef>\n",
            entry.channel_ref
        ));
        xml.push_str(&format!(
            "          <audioPackFormatIDRef>{}</audioPackFormatIDRef>\n",
            entry.pack_ref
        ));
        xml.push_str(&format!(
            "          <audioTrackFormatIDRef>{}</audioTrackFormatIDRef>\n",
            entry.track_ref
        ));
        xml.push_str("        </audioStreamFormat>\n");

        xml.push_str(&format!(
            "        <audioTrackFormat audioTrackFormatID=\"{}\" audioTrackFormatName=\"Track_{}\" formatLabel=\"0001\" formatDefinition=\"PCM\" typeLabel=\"{tl}\" typeDefinition=\"{td}\">\n",
            entry.track_ref, entry.track_index
        ));
        xml.push_str(&format!(
            "          <audioStreamFormatIDRef>{}</audioStreamFormatIDRef>\n",
            entry.stream_ref
        ));
        xml.push_str("        </audioTrackFormat>\n");

        xml.push_str(&format!(
            "        <audioTrackUID UID=\"{}\" sampleRate=\"{sample_rate}\" bitDepth=\"{bit_depth}\">\n",
            entry.uid
        ));
        xml.push_str(&format!(
            "          <audioTrackFormatIDRef>{}</audioTrackFormatIDRef>\n",
            entry.track_ref
        ));
        xml.push_str(&format!(
            "          <audioPackFormatIDRef>{}</audioPackFormatIDRef>\n",
            entry.pack_ref
        ));
        xml.push_str("        </audioTrackUID>\n");
    }

    xml.push_str("      </audioFormatExtended>\n");
    xml.push_str("    </format>\n");
    xml.push_str("  </coreMetadata>\n");
    xml.push_str("</ebuCoreMain>\n");
    xml
}

fn push_chunk(out: &mut Vec<u8>, id: &[u8; 4], body: &[u8], force_max_size: bool) {
    out.extend_from_slice(id);
    let size_u32 = if force_max_size || body.len() > u32::MAX as usize {
        0xFFFF_FFFFu32
    } else {
        body.len() as u32
    };
    out.extend_from_slice(&size_u32.to_le_bytes());
    out.extend_from_slice(body);
    if (body.len() & 1) == 1 {
        out.push(0);
    }
}

/// Encode a spatial scene into an open ITU-R BS.2076-2 ADM BWF (RF64/BW64/RIFF WAV)
/// with 24-bit TPDF-dithered PCM or 32-bit IEEE float PCM, valid `chna` chunk, and valid `axml` XML.
pub fn encode(scene: &Scene) -> Result<AdmOutput, String> {
    let prepared = scene.prepare(false)?;
    let num_channels = prepared.total_channels;
    let total_frames = prepared.total_frames;
    let sample_rate = prepared.sample_rate;
    let bit_depth = scene.bit_depth;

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

    // Build track mapping entries for chna & axml
    let mut entries = Vec::with_capacity(num_channels);
    let (bed_prefix, bed_pack_id) = match scene.bed.kind {
        BedKind::Hoa => ("0004", "AP_00041001"),
        _ => ("0001", "AP_00011001"),
    };

    for ch in 0..prepared.bed_channels {
        let track_num = (ch + 1) as u16;
        let id_num = 1001 + ch;
        entries.push(TrackEntry {
            track_index: track_num,
            uid: format!("ATU_{track_num:08}"),
            track_ref: format!("AT_{bed_prefix}{id_num:04}_01"),
            stream_ref: format!("AS_{bed_prefix}{id_num:04}"),
            channel_ref: format!("AC_{bed_prefix}{id_num:04}"),
            pack_ref: bed_pack_id.to_string(),
        });
    }

    for idx in 0..scene.objects.len() {
        let track_num = (prepared.bed_channels + idx + 1) as u16;
        let id_num = 1001 + idx;
        entries.push(TrackEntry {
            track_index: track_num,
            uid: format!("ATU_{track_num:08}"),
            track_ref: format!("AT_0003{id_num:04}_01"),
            stream_ref: format!("AS_0003{id_num:04}"),
            channel_ref: format!("AC_0003{id_num:04}"),
            pack_ref: format!("AP_0003{id_num:04}"),
        });
    }

    // Interleave all channels (bed channels followed by object channels) into PCM payload
    let bytes_per_sample = (bit_depth / 8) as usize;
    let block_align = (num_channels * bytes_per_sample) as u16;
    let byte_rate = sample_rate * (block_align as u32);
    let data_bytes = total_frames * num_channels * bytes_per_sample;
    let mut data_body = Vec::with_capacity(data_bytes);

    let mut all_channels: Vec<&[f32]> = Vec::with_capacity(num_channels);
    for ch in &prepared.bed_audio {
        all_channels.push(ch.as_slice());
    }
    for obj in &prepared.object_audio {
        all_channels.push(obj.as_slice());
    }

    let mut seed: u64 = 0xAD11_B0F0_2076_2088;
    match bit_depth {
        16 => {
            for f in 0..total_frames {
                for ch in &all_channels {
                    let s = ch[f] as f64;
                    let q = if s == 0.0 {
                        0i16
                    } else {
                        (s.clamp(-1.0, 1.0) * 32_767.0 + wav::tpdf(&mut seed))
                            .round()
                            .clamp(-32_768.0, 32_767.0) as i16
                    };
                    data_body.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        24 => {
            for f in 0..total_frames {
                for ch in &all_channels {
                    let s = ch[f] as f64;
                    let q = if s == 0.0 {
                        0i32
                    } else {
                        (s.clamp(-1.0, 1.0) * 8_388_607.0 + wav::tpdf(&mut seed))
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0) as i32
                    };
                    let b = q.to_le_bytes();
                    data_body.push(b[0]);
                    data_body.push(b[1]);
                    data_body.push(b[2]);
                }
            }
        }
        _ => {
            for f in 0..total_frames {
                for ch in &all_channels {
                    data_body.extend_from_slice(&ch[f].to_le_bytes());
                }
            }
        }
    }

    // Build fmt chunk (WAVE_FORMAT_EXTENSIBLE for >2 channels, standard fmt for <=2 channels)
    let is_float = bit_depth == 32;
    let mut fmt_body = Vec::with_capacity(40);
    if num_channels > 2 {
        fmt_body.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
        fmt_body.extend_from_slice(&(num_channels as u16).to_le_bytes());
        fmt_body.extend_from_slice(&sample_rate.to_le_bytes());
        fmt_body.extend_from_slice(&byte_rate.to_le_bytes());
        fmt_body.extend_from_slice(&block_align.to_le_bytes());
        fmt_body.extend_from_slice(&bit_depth.to_le_bytes());
        fmt_body.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt_body.extend_from_slice(&bit_depth.to_le_bytes()); // wValidBitsPerSample
        fmt_body.extend_from_slice(&0u32.to_le_bytes()); // dwChannelMask = 0 (defined by ADM chna/axml)
        fmt_body.extend_from_slice(if is_float { &GUID_FLOAT } else { &GUID_PCM });
    } else {
        let tag: u16 = if is_float { 3 } else { 1 };
        fmt_body.extend_from_slice(&tag.to_le_bytes());
        fmt_body.extend_from_slice(&(num_channels as u16).to_le_bytes());
        fmt_body.extend_from_slice(&sample_rate.to_le_bytes());
        fmt_body.extend_from_slice(&byte_rate.to_le_bytes());
        fmt_body.extend_from_slice(&block_align.to_le_bytes());
        fmt_body.extend_from_slice(&bit_depth.to_le_bytes());
    }

    let bext_body = build_bext(&scene.title, loudness);
    let chna_body = build_chna(&entries);
    let axml_str = build_axml(
        scene,
        prepared.bed_channels,
        prepared.duration_sec,
        sample_rate,
        bit_depth,
        loudness,
        &entries,
    );
    let axml_bytes = axml_str.as_bytes();

    // Standard RIFF WAV for files < 4 GiB; auto-promote to RF64 only when payload exceeds 4 GiB RIFF ceiling.
    let total_riff_payload = 4usize
        .saturating_add(8 + bext_body.len() + (bext_body.len() & 1))
        .saturating_add(8 + fmt_body.len() + (fmt_body.len() & 1))
        .saturating_add(8 + chna_body.len() + (chna_body.len() & 1))
        .saturating_add(8 + data_body.len() + (data_body.len() & 1))
        .saturating_add(8 + axml_bytes.len() + (axml_bytes.len() & 1));
    let use_64 = scene.container != Container::Riff || total_riff_payload > u32::MAX as usize;
    let effective_container = if use_64 && scene.container == Container::Riff {
        Container::Rf64
    } else {
        scene.container
    };
    let magic: &[u8; 4] = match effective_container {
        Container::Rf64 => b"RF64",
        Container::Bw64 => b"BW64",
        Container::Riff => b"RIFF",
    };

    let mut chunks = Vec::with_capacity(
        bext_body.len() + fmt_body.len() + chna_body.len() + data_body.len() + axml_bytes.len() + 160,
    );
    push_chunk(&mut chunks, b"bext", &bext_body, false);
    push_chunk(&mut chunks, b"fmt ", &fmt_body, false);
    push_chunk(&mut chunks, b"chna", &chna_body, false);
    push_chunk(&mut chunks, b"data", &data_body, use_64);
    push_chunk(&mut chunks, b"axml", axml_bytes, false);

    let mut out = Vec::with_capacity(12 + if use_64 { 36 } else { 0 } + chunks.len());
    out.extend_from_slice(magic);
    if use_64 {
        let riff_size = (4 + 36 + chunks.len()) as u64;
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        let mut ds64 = [0u8; 28];
        ds64[0..8].copy_from_slice(&riff_size.to_le_bytes());
        ds64[8..16].copy_from_slice(&(data_body.len() as u64).to_le_bytes());
        ds64[16..24].copy_from_slice(&(total_frames as u64).to_le_bytes());
        ds64[24..28].copy_from_slice(&0u32.to_le_bytes());
        push_chunk(&mut out, b"ds64", &ds64, false);
    } else {
        let riff_size = (4 + chunks.len()) as u32;
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
    }
    out.extend_from_slice(&chunks);

    let sha256 = render::hex(&Sha256::digest(&out));

    Ok(AdmOutput {
        wav: out,
        container: effective_container,
        channels: num_channels,
        bed_channels: prepared.bed_channels,
        object_count: scene.objects.len(),
        sample_rate,
        bit_depth,
        duration_sec: prepared.duration_sec,
        sha256,
        loudness,
        axml_bytes: axml_bytes.len(),
        chna_tracks: entries.len(),
    })
}
