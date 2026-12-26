use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct SampleEntry {
    pub offset: u64,
    pub size: u32,
    pub pts: i64,
    pub duration: u32,
    pub is_sync: bool,
}

#[derive(Clone, Debug)]
pub struct VideoTrack {
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration_sec: f64,
    pub fps: f64,
    pub nal_length_size: usize,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub raw_avcc: Vec<u8>,
    pub samples: Vec<SampleEntry>,
    pub sync_indices: Vec<usize>,
    pub min_pts: i64,
}

#[derive(Clone, Debug)]
pub struct Mp4Meta {
    pub video: VideoTrack,
    pub has_audio: bool,
}

pub struct Mp4Reader {
    file: File,
    pub meta: Mp4Meta,
}

impl Mp4Reader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();

        let mut moov_bytes: Option<Vec<u8>> = None;
        let mut pos = 0u64;
        while pos + 8 <= file_len {
            let mut hdr = [0u8; 8];
            file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
            file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
            let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
            let kind = [hdr[4], hdr[5], hdr[6], hdr[7]];
            let (box_size, header_len) = if size32 == 1 {
                if pos + 16 > file_len {
                    break;
                }
                let mut ext = [0u8; 8];
                file.read_exact(&mut ext).map_err(|e| e.to_string())?;
                (u64::from_be_bytes(ext), 16u64)
            } else if size32 == 0 {
                (file_len - pos, 8u64)
            } else {
                (size32, 8u64)
            };
            if box_size < header_len || pos + box_size > file_len {
                break;
            }
            if &kind == b"moov" {
                let payload_len = (box_size - header_len) as usize;
                let mut buf = vec![0u8; payload_len];
                file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                moov_bytes = Some(buf);
                break;
            }
            pos += box_size;
        }

        let moov = moov_bytes.ok_or_else(|| format!("MP4 missing moov box: {}", path.display()))?;
        let meta = parse_moov(&moov)?;
        Ok(Self { file, meta })
    }

    pub fn read_sample(&mut self, index: usize) -> Result<Vec<u8>, String> {
        let entry = self
            .meta
            .video
            .samples
            .get(index)
            .ok_or_else(|| format!("Sample index {index} out of bounds"))?;
        let mut buf = vec![0u8; entry.size as usize];
        self.file
            .seek(SeekFrom::Start(entry.offset))
            .map_err(|e| e.to_string())?;
        self.file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }

    pub fn read_sample_annexb(&mut self, index: usize) -> Result<Vec<u8>, String> {
        let raw = self.read_sample(index)?;
        Ok(avcc_sample_to_annexb(&raw, self.meta.video.nal_length_size))
    }
}

impl VideoTrack {
    pub fn sps_pps_annexb(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for sps in &self.sps {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(sps);
        }
        for pps in &self.pps {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(pps);
        }
        out
    }

    pub fn sample_pts_sec(&self, idx: usize) -> f64 {
        let Some(s) = self.samples.get(idx) else {
            return self.duration_sec;
        };
        if self.timescale == 0 {
            return 0.0;
        }
        ((s.pts - self.min_pts).max(0) as f64) / (self.timescale as f64)
    }

    pub fn keyframe_at_or_before(&self, idx: usize) -> usize {
        if self.sync_indices.is_empty() {
            return idx.min(self.samples.len().saturating_sub(1));
        }
        match self.sync_indices.binary_search(&idx) {
            Ok(pos) => self.sync_indices[pos],
            Err(0) => self.sync_indices[0].min(idx),
            Err(pos) => self.sync_indices[pos - 1],
        }
    }

    pub fn sample_index_for_sec(&self, sec: f64) -> usize {
        if self.samples.is_empty() || sec <= 0.0 {
            return 0;
        }
        let target_units = (sec * (self.timescale as f64)).floor() as i64 + self.min_pts;
        for (i, s) in self.samples.iter().enumerate() {
            if s.pts >= target_units {
                return i;
            }
        }
        self.samples.len().saturating_sub(1)
    }
}

pub fn avcc_sample_to_annexb(sample: &[u8], nal_length_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 32);
    let mut pos = 0usize;
    let nls = nal_length_size.clamp(1, 4);
    while pos + nls <= sample.len() {
        let mut nal_len = 0usize;
        for i in 0..nls {
            nal_len = (nal_len << 8) | (sample[pos + i] as usize);
        }
        pos += nls;
        if nal_len == 0 || pos + nal_len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + nal_len]);
        pos += nal_len;
    }
    out
}

pub fn nalus_to_avcc_sample(nalus: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nalus {
        if nal.is_empty() {
            continue;
        }
        let nal_type = nal[0] & 0x1F;
        // Parameter sets (SPS=7, PPS=8) are stored in avcC for avc1 MP4 compliance
        if nal_type == 7 || nal_type == 8 {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

struct BoxSlice<'a> {
    kind: [u8; 4],
    data: &'a [u8],
}

fn iter_boxes(mut buf: &[u8]) -> Vec<BoxSlice<'_>> {
    let mut out = Vec::new();
    while buf.len() >= 8 {
        let size32 = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let kind = [buf[4], buf[5], buf[6], buf[7]];
        let (box_size, header_len) = if size32 == 1 {
            if buf.len() < 16 {
                break;
            }
            let sz = u64::from_be_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]) as usize;
            (sz, 16usize)
        } else if size32 == 0 {
            (buf.len(), 8usize)
        } else {
            (size32, 8usize)
        };
        if box_size < header_len || box_size > buf.len() {
            break;
        }
        out.push(BoxSlice {
            kind,
            data: &buf[header_len..box_size],
        });
        buf = &buf[box_size..];
    }
    out
}

fn find_box<'a>(buf: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    iter_boxes(buf).into_iter().find(|b| &b.kind == target).map(|b| b.data)
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_i32(b: &[u8], off: usize) -> i32 {
    i32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn parse_moov(moov: &[u8]) -> Result<Mp4Meta, String> {
    let mut video: Option<VideoTrack> = None;
    let mut has_audio = false;

    for child in iter_boxes(moov) {
        if &child.kind != b"trak" {
            continue;
        }
        let Some(mdia) = find_box(child.data, b"mdia") else {
            continue;
        };
        let Some(hdlr) = find_box(mdia, b"hdlr") else {
            continue;
        };
        if hdlr.len() < 12 {
            continue;
        }
        let handler = &hdlr[8..12];
        if handler == b"soun" {
            if let Some(minf) = find_box(mdia, b"minf") {
                if let Some(stbl) = find_box(minf, b"stbl") {
                    if let Some(stsz) = find_box(stbl, b"stsz") {
                        if stsz.len() >= 12 && read_u32(stsz, 8) > 0 {
                            has_audio = true;
                        }
                    }
                }
            }
            continue;
        }
        if handler != b"vide" || video.is_some() {
            continue;
        }

        let tkhd_dims = find_box(child.data, b"tkhd").and_then(parse_tkhd_dims);
        video = Some(parse_video_track(mdia, tkhd_dims)?);
    }

    let video = video.ok_or_else(|| "MP4 contains no H.264 video track".to_string())?;
    Ok(Mp4Meta { video, has_audio })
}

fn parse_tkhd_dims(tkhd: &[u8]) -> Option<(u32, u32)> {
    if tkhd.len() < 4 {
        return None;
    }
    let version = tkhd[0];
    let w_off = if version == 1 { 88 } else { 76 };
    if tkhd.len() < w_off + 8 {
        return None;
    }
    let w = read_u32(tkhd, w_off) >> 16;
    let h = read_u32(tkhd, w_off + 4) >> 16;
    if w > 0 && h > 0 {
        Some((w, h))
    } else {
        None
    }
}

fn parse_video_track(mdia: &[u8], tkhd_dims: Option<(u32, u32)>) -> Result<VideoTrack, String> {
    let mdhd = find_box(mdia, b"mdhd").ok_or("Missing mdhd")?;
    if mdhd.len() < 24 {
        return Err("Truncated mdhd".into());
    }
    let (timescale, mdhd_duration) = if mdhd[0] == 1 {
        if mdhd.len() < 32 {
            return Err("Truncated mdhd v1".into());
        }
        (read_u32(mdhd, 20), read_u64(mdhd, 24))
    } else {
        (read_u32(mdhd, 12), read_u32(mdhd, 16) as u64)
    };
    if timescale == 0 {
        return Err("Invalid zero video timescale".into());
    }

    let minf = find_box(mdia, b"minf").ok_or("Missing minf")?;
    let stbl = find_box(minf, b"stbl").ok_or("Missing stbl")?;

    let stsd = find_box(stbl, b"stsd").ok_or("Missing stsd")?;
    let (stsd_w, stsd_h, raw_avcc, nal_length_size, sps, pps) = parse_stsd_avc(stsd)?;
    let (width, height) = if stsd_w > 0 && stsd_h > 0 {
        (stsd_w, stsd_h)
    } else {
        tkhd_dims.unwrap_or((1280, 720))
    };

    // stsz
    let stsz = find_box(stbl, b"stsz").ok_or("Missing stsz")?;
    if stsz.len() < 12 {
        return Err("Truncated stsz".into());
    }
    let uniform_size = read_u32(stsz, 4);
    let sample_count = read_u32(stsz, 8) as usize;
    let mut sample_sizes = Vec::with_capacity(sample_count);
    if uniform_size != 0 {
        sample_sizes.resize(sample_count, uniform_size);
    } else {
        if stsz.len() < 12 + sample_count * 4 {
            return Err("Truncated stsz table".into());
        }
        for i in 0..sample_count {
            sample_sizes.push(read_u32(stsz, 12 + i * 4));
        }
    }

    // stco / co64
    let chunk_offsets: Vec<u64> = if let Some(stco) = find_box(stbl, b"stco") {
        if stco.len() < 8 {
            return Err("Truncated stco".into());
        }
        let count = read_u32(stco, 4) as usize;
        if stco.len() < 8 + count * 4 {
            return Err("Truncated stco entries".into());
        }
        (0..count).map(|i| read_u32(stco, 8 + i * 4) as u64).collect()
    } else if let Some(co64) = find_box(stbl, b"co64") {
        if co64.len() < 8 {
            return Err("Truncated co64".into());
        }
        let count = read_u32(co64, 4) as usize;
        if co64.len() < 8 + count * 8 {
            return Err("Truncated co64 entries".into());
        }
        (0..count).map(|i| read_u64(co64, 8 + i * 8)).collect()
    } else {
        return Err("Missing stco/co64".into());
    };

    // stsc
    let stsc = find_box(stbl, b"stsc").ok_or("Missing stsc")?;
    if stsc.len() < 8 {
        return Err("Truncated stsc".into());
    }
    let stsc_count = read_u32(stsc, 4) as usize;
    if stsc.len() < 8 + stsc_count * 12 {
        return Err("Truncated stsc entries".into());
    }
    let mut stsc_runs = Vec::with_capacity(stsc_count);
    for i in 0..stsc_count {
        let base = 8 + i * 12;
        stsc_runs.push((read_u32(stsc, base), read_u32(stsc, base + 4)));
    }

    // Expand sample offsets from chunks + stsc + stsz
    let mut sample_offsets = vec![0u64; sample_count];
    let mut sample_idx = 0usize;
    for chunk_idx in 0..chunk_offsets.len() {
        let chunk_num = (chunk_idx + 1) as u32;
        let mut spc = 1u32;
        for &(first_chunk, samples_per_chunk) in &stsc_runs {
            if first_chunk <= chunk_num {
                spc = samples_per_chunk;
            } else {
                break;
            }
        }
        let mut offset = chunk_offsets[chunk_idx];
        for _ in 0..spc {
            if sample_idx >= sample_count {
                break;
            }
            sample_offsets[sample_idx] = offset;
            offset += sample_sizes[sample_idx] as u64;
            sample_idx += 1;
        }
    }

    // stts
    let stts = find_box(stbl, b"stts").ok_or("Missing stts")?;
    if stts.len() < 8 {
        return Err("Truncated stts".into());
    }
    let stts_count = read_u32(stts, 4) as usize;
    let mut durations = Vec::with_capacity(sample_count);
    for i in 0..stts_count {
        let base = 8 + i * 8;
        if base + 8 > stts.len() {
            break;
        }
        let cnt = read_u32(stts, base) as usize;
        let delta = read_u32(stts, base + 4);
        for _ in 0..cnt {
            if durations.len() >= sample_count {
                break;
            }
            durations.push(delta);
        }
    }
    let fallback_delta = durations.last().copied().unwrap_or((timescale / 24).max(1));
    while durations.len() < sample_count {
        durations.push(fallback_delta);
    }

    // ctts (optional composition time offsets for B-frames)
    let mut ctts_offsets = vec![0i64; sample_count];
    if let Some(ctts) = find_box(stbl, b"ctts") {
        if ctts.len() >= 8 {
            let version = ctts[0];
            let count = read_u32(ctts, 4) as usize;
            let mut idx = 0usize;
            for i in 0..count {
                let base = 8 + i * 8;
                if base + 8 > ctts.len() {
                    break;
                }
                let cnt = read_u32(ctts, base) as usize;
                let off = if version == 1 {
                    read_i32(ctts, base + 4) as i64
                } else {
                    read_u32(ctts, base + 4) as i64
                };
                for _ in 0..cnt {
                    if idx >= sample_count {
                        break;
                    }
                    ctts_offsets[idx] = off;
                    idx += 1;
                }
            }
        }
    }

    // stss (sync samples)
    let mut sync_indices = Vec::new();
    let has_stss = if let Some(stss) = find_box(stbl, b"stss") {
        if stss.len() >= 8 {
            let count = read_u32(stss, 4) as usize;
            for i in 0..count {
                let base = 8 + i * 4;
                if base + 4 > stss.len() {
                    break;
                }
                let one_based = read_u32(stss, base) as usize;
                if one_based >= 1 && one_based <= sample_count {
                    sync_indices.push(one_based - 1);
                }
            }
            sync_indices.sort_unstable();
            sync_indices.dedup();
            true
        } else {
            false
        }
    } else {
        false
    };

    let mut samples = Vec::with_capacity(sample_count);
    let mut dts = 0i64;
    let mut min_pts = i64::MAX;
    let mut total_units = 0u64;
    for i in 0..sample_count {
        let dur = durations[i];
        let pts = dts + ctts_offsets[i];
        if pts < min_pts {
            min_pts = pts;
        }
        let is_sync = if has_stss {
            sync_indices.binary_search(&i).is_ok()
        } else {
            true
        };
        samples.push(SampleEntry {
            offset: sample_offsets[i],
            size: sample_sizes[i],
            pts,
            duration: dur,
            is_sync,
        });
        dts += dur as i64;
        total_units += dur as u64;
    }
    if min_pts == i64::MAX {
        min_pts = 0;
    }

    let duration_units = if total_units > 0 { total_units } else { mdhd_duration };
    let duration_sec = (duration_units as f64) / (timescale as f64);
    let fps = if duration_sec > 0.0 && sample_count > 0 {
        (sample_count as f64) / duration_sec
    } else {
        24.0
    };

    Ok(VideoTrack {
        width,
        height,
        timescale,
        duration_sec,
        fps,
        nal_length_size,
        sps,
        pps,
        raw_avcc,
        samples,
        sync_indices,
        min_pts,
    })
}

fn parse_stsd_avc(
    stsd: &[u8],
) -> Result<(u32, u32, Vec<u8>, usize, Vec<Vec<u8>>, Vec<Vec<u8>>), String> {
    if stsd.len() < 8 {
        return Err("Truncated stsd".into());
    }
    let entries = &stsd[8..];
    for entry in iter_boxes(entries) {
        if &entry.kind != b"avc1" && &entry.kind != b"avc3" {
            continue;
        }
        if entry.data.len() < 78 {
            return Err("Truncated avc1 sample entry".into());
        }
        let width = read_u16(entry.data, 24) as u32;
        let height = read_u16(entry.data, 26) as u32;
        let children = &entry.data[78..];
        let avcc = find_box(children, b"avcC").ok_or("Missing avcC in avc1")?;
        let (nal_length_size, sps, pps) = parse_avcc(avcc)?;
        return Ok((width, height, avcc.to_vec(), nal_length_size, sps, pps));
    }
    Err("No avc1/avc3 video codec entry in stsd".into())
}

fn parse_avcc(avcc: &[u8]) -> Result<(usize, Vec<Vec<u8>>, Vec<Vec<u8>>), String> {
    if avcc.len() < 7 {
        return Err("Truncated avcC".into());
    }
    let nal_length_size = ((avcc[4] & 0x03) as usize) + 1;
    let num_sps = (avcc[5] & 0x1F) as usize;
    let mut pos = 6usize;
    let mut sps = Vec::with_capacity(num_sps);
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return Err("Truncated avcC SPS length".into());
        }
        let len = read_u16(avcc, pos) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return Err("Truncated avcC SPS payload".into());
        }
        sps.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= avcc.len() {
        return Err("Missing avcC PPS count".into());
    }
    let num_pps = avcc[pos] as usize;
    pos += 1;
    let mut pps = Vec::with_capacity(num_pps);
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return Err("Truncated avcC PPS length".into());
        }
        let len = read_u16(avcc, pos) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return Err("Truncated avcC PPS payload".into());
        }
        pps.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    Ok((nal_length_size, sps, pps))
}

// ---------------------------------------------------------------------------
// MP3 Parser (for patent-free Safari/iOS/Chrome MP3-in-MP4 `mp4a` `0x6B`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Mp3Track {
    pub frames: Vec<Vec<u8>>,
    pub sample_rate: u32,
    pub channels: u16,
    pub samples_per_frame: u32,
    pub object_type_indication: u8,
    pub avg_bitrate: u32,
    pub max_bitrate: u32,
}

const MPEG1_L3_BITRATES: [u32; 16] = [
    0, 32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000, 160000, 192000, 224000,
    256000, 320000, 0,
];
const MPEG2_L3_BITRATES: [u32; 16] = [
    0, 8000, 16000, 24000, 32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000,
    144000, 160000, 0,
];
const MPEG1_SR: [u32; 4] = [44100, 48000, 32000, 0];
const MPEG2_SR: [u32; 4] = [22050, 24000, 16000, 0];
const MPEG25_SR: [u32; 4] = [11025, 12000, 8000, 0];

fn is_xing_or_info_frame(frame: &[u8], is_mpeg1: bool, is_mono: bool) -> bool {
    let side_len = match (is_mpeg1, is_mono) {
        (true, false) => 32usize,
        (true, true) => 17,
        (false, false) => 17,
        (false, true) => 9,
    };
    let xing_off = 4 + side_len;
    if frame.len() >= xing_off + 4 {
        let tag = &frame[xing_off..xing_off + 4];
        if tag == b"Xing" || tag == b"Info" {
            return true;
        }
    }
    if frame.len() >= 40 && &frame[36..40] == b"VBRI" {
        return true;
    }
    false
}

pub fn parse_mp3_bytes(data: &[u8]) -> Result<Mp3Track, String> {
    let mut pos = 0usize;
    if data.len() >= 10 && &data[0..3] == b"ID3" {
        let size = (((data[6] & 0x7F) as usize) << 21)
            | (((data[7] & 0x7F) as usize) << 14)
            | (((data[8] & 0x7F) as usize) << 7)
            | ((data[9] & 0x7F) as usize);
        let footer = if (data[5] & 0x10) != 0 { 10 } else { 0 };
        pos = (10 + size + footer).min(data.len());
    }

    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut sample_rate = 0u32;
    let mut channels = 2u16;
    let mut samples_per_frame = 1152u32;
    let mut oti = 0x6Bu8;
    let mut max_bitrate = 0u32;
    let mut bitrate_sum = 0u64;

    while pos + 4 <= data.len() {
        if &data[pos..pos + 3] == b"TAG" && data.len() - pos == 128 {
            break;
        }
        if data[pos] != 0xFF || (data[pos + 1] & 0xE0) != 0xE0 {
            pos += 1;
            continue;
        }
        let h1 = data[pos + 1];
        let h2 = data[pos + 2];
        let h3 = data[pos + 3];
        let ver_bits = (h1 >> 3) & 0x03;
        let layer_bits = (h1 >> 1) & 0x03;
        let br_idx = ((h2 >> 4) & 0x0F) as usize;
        let sr_idx = ((h2 >> 2) & 0x03) as usize;
        let pad = ((h2 >> 1) & 0x01) as usize;
        let ch_mode = (h3 >> 6) & 0x03;

        if ver_bits == 1 || layer_bits != 1 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
            pos += 1;
            continue;
        }

        let is_mpeg1 = ver_bits == 3;
        let sr = match ver_bits {
            3 => MPEG1_SR[sr_idx],
            2 => MPEG2_SR[sr_idx],
            0 => MPEG25_SR[sr_idx],
            _ => 0,
        };
        let bitrate = if is_mpeg1 {
            MPEG1_L3_BITRATES[br_idx]
        } else {
            MPEG2_L3_BITRATES[br_idx]
        };
        if sr == 0 || bitrate == 0 {
            pos += 1;
            continue;
        }

        let frame_len = if is_mpeg1 {
            (144 * (bitrate as usize)) / (sr as usize) + pad
        } else {
            (72 * (bitrate as usize)) / (sr as usize) + pad
        };
        if frame_len < 4 || pos + frame_len > data.len() {
            break;
        }

        let frame_slice = &data[pos..pos + frame_len];
        pos += frame_len;
        let is_mono = ch_mode == 3;

        if frames.is_empty() && is_xing_or_info_frame(frame_slice, is_mpeg1, is_mono) {
            continue;
        }

        if sample_rate == 0 {
            sample_rate = sr;
            channels = if is_mono { 1 } else { 2 };
            samples_per_frame = if is_mpeg1 { 1152 } else { 576 };
            oti = if is_mpeg1 { 0x6B } else { 0x69 };
        }
        if bitrate > max_bitrate {
            max_bitrate = bitrate;
        }
        bitrate_sum += bitrate as u64;
        frames.push(frame_slice.to_vec());
    }

    if frames.is_empty() || sample_rate == 0 {
        return Err("No valid MPEG Layer III audio frames found".into());
    }
    let avg_bitrate = (bitrate_sum / (frames.len() as u64)) as u32;
    Ok(Mp3Track {
        frames,
        sample_rate,
        channels,
        samples_per_frame,
        object_type_indication: oti,
        avg_bitrate,
        max_bitrate,
    })
}

// ---------------------------------------------------------------------------
// ISO-BMFF +faststart MP4 Muxer (`ftyp` + `moov` + `mdat`)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MuxVideoSample {
    pub data: Vec<u8>,
    pub duration: u32,
    pub is_keyframe: bool,
}

pub struct Mp4Muxer {
    pub width: u32,
    pub height: u32,
    pub video_timescale: u32,
    pub raw_avcc: Option<Vec<u8>>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
    pub video_samples: Vec<MuxVideoSample>,
    pub audio: Option<Mp3Track>,
}

impl Mp4Muxer {
    pub fn new(width: u32, height: u32, video_timescale: u32) -> Self {
        Self {
            width,
            height,
            video_timescale,
            raw_avcc: None,
            sps: Vec::new(),
            pps: Vec::new(),
            video_samples: Vec::new(),
            audio: None,
        }
    }

    pub fn push_encoded_nalus(&mut self, nalus: &[Vec<u8>], duration: u32, is_keyframe: bool) {
        for nal in nalus {
            if nal.is_empty() {
                continue;
            }
            match nal[0] & 0x1F {
                7 => {
                    if self.sps.is_empty() {
                        self.sps = nal.clone();
                    }
                }
                8 => {
                    if self.pps.is_empty() {
                        self.pps = nal.clone();
                    }
                }
                _ => {}
            }
        }
        let avcc_data = nalus_to_avcc_sample(nalus);
        if !avcc_data.is_empty() {
            self.video_samples.push(MuxVideoSample {
                data: avcc_data,
                duration,
                is_keyframe,
            });
        }
    }

    pub fn push_raw_avcc_sample(&mut self, data: Vec<u8>, duration: u32, is_keyframe: bool) {
        self.video_samples.push(MuxVideoSample {
            data,
            duration,
            is_keyframe,
        });
    }

    pub fn set_audio_mp3(&mut self, mut track: Mp3Track) {
        let video_dur_units: u64 = self.video_samples.iter().map(|s| s.duration as u64).sum();
        if video_dur_units > 0 && self.video_timescale > 0 {
            let video_sec = (video_dur_units as f64) / (self.video_timescale as f64);
            let max_frames =
                ((video_sec * (track.sample_rate as f64)) / (track.samples_per_frame as f64)).ceil()
                    as usize;
            if track.frames.len() > max_frames.max(1) {
                track.frames.truncate(max_frames.max(1));
            }
        }
        self.audio = Some(track);
    }

    pub fn write_to_file(&self, path: &Path) -> Result<(f64, usize), String> {
        if self.video_samples.is_empty() {
            return Err("Cannot write MP4 with zero video frames".into());
        }
        let avcc = match &self.raw_avcc {
            Some(raw) if !raw.is_empty() => raw.clone(),
            _ => build_avcc_payload(&self.sps, &self.pps)?,
        };

        // Plan interleaved chunks (~24 video frames per chunk, matching audio frames per ~1s)
        let vid_chunk_len = 24usize;
        let aud_chunk_len = self
            .audio
            .as_ref()
            .map(|a| ((a.sample_rate as usize) / (a.samples_per_frame as usize).max(1)).max(1))
            .unwrap_or(0);

        enum ChunkRef {
            Video(usize, usize), // start..end index in video_samples
            Audio(usize, usize), // start..end index in audio.frames
        }

        let mut chunks: Vec<ChunkRef> = Vec::new();
        let mut v_pos = 0usize;
        let mut a_pos = 0usize;
        let a_total = self.audio.as_ref().map(|a| a.frames.len()).unwrap_or(0);

        while v_pos < self.video_samples.len() || a_pos < a_total {
            if v_pos < self.video_samples.len() {
                let end = (v_pos + vid_chunk_len).min(self.video_samples.len());
                chunks.push(ChunkRef::Video(v_pos, end));
                v_pos = end;
            }
            if a_pos < a_total {
                let end = (a_pos + aud_chunk_len).min(a_total);
                chunks.push(ChunkRef::Audio(a_pos, end));
                a_pos = end;
            }
        }

        let mut mdat_payload_len = 0u64;
        let mut vid_rel_offsets: Vec<u64> = Vec::new();
        let mut vid_chunk_counts: Vec<u32> = Vec::new();
        let mut aud_rel_offsets: Vec<u64> = Vec::new();
        let mut aud_chunk_counts: Vec<u32> = Vec::new();

        for ch in &chunks {
            match *ch {
                ChunkRef::Video(s, e) => {
                    vid_rel_offsets.push(mdat_payload_len);
                    vid_chunk_counts.push((e - s) as u32);
                    for i in s..e {
                        mdat_payload_len += self.video_samples[i].data.len() as u64;
                    }
                }
                ChunkRef::Audio(s, e) => {
                    let aud = self.audio.as_ref().unwrap();
                    aud_rel_offsets.push(mdat_payload_len);
                    aud_chunk_counts.push((e - s) as u32);
                    for i in s..e {
                        mdat_payload_len += aud.frames[i].len() as u64;
                    }
                }
            }
        }

        let ftyp = build_ftyp();
        let use_co64 = (ftyp.len() as u64 + mdat_payload_len + 16_000_000) > (u32::MAX as u64);
        let mdat_hdr_len: u64 = if mdat_payload_len + 8 > (u32::MAX as u64) {
            16
        } else {
            8
        };

        // Pass 1: measure moov size with placeholder 0 offsets
        let moov_pass1 = self.build_moov(
            &avcc,
            &vid_rel_offsets,
            &vid_chunk_counts,
            &aud_rel_offsets,
            &aud_chunk_counts,
            0,
            use_co64,
        );
        let mdat_data_base = (ftyp.len() as u64) + (moov_pass1.len() as u64) + mdat_hdr_len;

        // Pass 2: finalize moov with exact +faststart chunk offsets
        let moov = self.build_moov(
            &avcc,
            &vid_rel_offsets,
            &vid_chunk_counts,
            &aud_rel_offsets,
            &aud_chunk_counts,
            mdat_data_base,
            use_co64,
        );
        if moov.len() != moov_pass1.len() {
            return Err("Internal moov size mismatch during +faststart layout".into());
        }

        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);
        w.write_all(&ftyp).map_err(|e| e.to_string())?;
        w.write_all(&moov).map_err(|e| e.to_string())?;

        if mdat_hdr_len == 16 {
            w.write_all(&1u32.to_be_bytes()).map_err(|e| e.to_string())?;
            w.write_all(b"mdat").map_err(|e| e.to_string())?;
            w.write_all(&(mdat_payload_len + 16).to_be_bytes())
                .map_err(|e| e.to_string())?;
        } else {
            w.write_all(&((mdat_payload_len + 8) as u32).to_be_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(b"mdat").map_err(|e| e.to_string())?;
        }

        for ch in &chunks {
            match *ch {
                ChunkRef::Video(s, e) => {
                    for i in s..e {
                        w.write_all(&self.video_samples[i].data)
                            .map_err(|e| e.to_string())?;
                    }
                }
                ChunkRef::Audio(s, e) => {
                    let aud = self.audio.as_ref().unwrap();
                    for i in s..e {
                        w.write_all(&aud.frames[i]).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        w.flush().map_err(|e| e.to_string())?;

        let total_units: u64 = self.video_samples.iter().map(|s| s.duration as u64).sum();
        let dur_sec = (total_units as f64) / (self.video_timescale as f64);
        Ok((dur_sec, self.video_samples.len()))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_moov(
        &self,
        avcc: &[u8],
        vid_rel_offsets: &[u64],
        vid_chunk_counts: &[u32],
        aud_rel_offsets: &[u64],
        aud_chunk_counts: &[u32],
        mdat_data_base: u64,
        use_co64: bool,
    ) -> Vec<u8> {
        let movie_timescale = 1000u32;
        let vid_dur_units: u64 = self.video_samples.iter().map(|s| s.duration as u64).sum();
        let vid_dur_ms = ((vid_dur_units * (movie_timescale as u64))
            + (self.video_timescale as u64 / 2))
            / (self.video_timescale as u64);

        let aud_dur_ms = self
            .audio
            .as_ref()
            .map(|a| {
                let total_samples = (a.frames.len() as u64) * (a.samples_per_frame as u64);
                (total_samples * (movie_timescale as u64)) / (a.sample_rate as u64)
            })
            .unwrap_or(0);

        let movie_dur_ms = vid_dur_ms.max(aud_dur_ms);
        let next_track_id = if self.audio.is_some() { 3u32 } else { 2u32 };

        let mvhd = build_mvhd(movie_timescale, movie_dur_ms, next_track_id);
        let vid_trak = self.build_video_trak(
            avcc,
            vid_dur_units,
            vid_dur_ms,
            vid_rel_offsets,
            vid_chunk_counts,
            mdat_data_base,
            use_co64,
        );

        let mut moov_body = Vec::with_capacity(mvhd.len() + vid_trak.len() + 2048);
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&vid_trak);

        if let Some(aud) = &self.audio {
            let aud_trak = build_audio_trak(
                aud,
                aud_dur_ms,
                aud_rel_offsets,
                aud_chunk_counts,
                mdat_data_base,
                use_co64,
            );
            moov_body.extend_from_slice(&aud_trak);
        }

        wrap_box(b"moov", &moov_body)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_video_trak(
        &self,
        avcc: &[u8],
        dur_units: u64,
        dur_ms: u64,
        rel_offsets: &[u64],
        chunk_counts: &[u32],
        mdat_data_base: u64,
        use_co64: bool,
    ) -> Vec<u8> {
        let tkhd = build_tkhd(1, dur_ms, self.width, self.height, 0);
        let mdhd = build_mdhd(self.video_timescale, dur_units);
        let hdlr = build_hdlr(b"vide", "VideoHandler");

        let vmhd = build_vmhd();
        let dinf = build_dinf();

        let stsd = build_video_stsd(self.width, self.height, avcc);
        let durations: Vec<u32> = self.video_samples.iter().map(|s| s.duration).collect();
        let stts = build_stts(&durations);

        let syncs: Vec<u32> = self
            .video_samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if s.is_keyframe { Some((i + 1) as u32) } else { None })
            .collect();
        let stss = build_stss(&syncs);
        let stsc = build_stsc(chunk_counts);
        let sizes: Vec<u32> = self
            .video_samples
            .iter()
            .map(|s| s.data.len() as u32)
            .collect();
        let stsz = build_stsz(&sizes);
        let stco = build_chunk_offsets(rel_offsets, mdat_data_base, use_co64);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        if !syncs.is_empty() {
            stbl_body.extend_from_slice(&stss);
        }
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = wrap_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = wrap_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = wrap_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        wrap_box(b"trak", &trak_body)
    }
}

fn build_audio_trak(
    aud: &Mp3Track,
    dur_ms: u64,
    rel_offsets: &[u64],
    chunk_counts: &[u32],
    mdat_data_base: u64,
    use_co64: bool,
) -> Vec<u8> {
    let total_samples = (aud.frames.len() as u64) * (aud.samples_per_frame as u64);
    let tkhd = build_tkhd(2, dur_ms, 0, 0, 0x0100);
    let mdhd = build_mdhd(aud.sample_rate, total_samples);
    let hdlr = build_hdlr(b"soun", "SoundHandler");

    let smhd = build_smhd();
    let dinf = build_dinf();

    let stsd = build_audio_stsd(aud);
    let stts = build_stts_uniform(aud.frames.len() as u32, aud.samples_per_frame);
    let stsc = build_stsc(chunk_counts);
    let sizes: Vec<u32> = aud.frames.iter().map(|f| f.len() as u32).collect();
    let stsz = build_stsz(&sizes);
    let stco = build_chunk_offsets(rel_offsets, mdat_data_base, use_co64);

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stts);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&stco);
    let stbl = wrap_box(b"stbl", &stbl_body);

    let mut minf_body = Vec::new();
    minf_body.extend_from_slice(&smhd);
    minf_body.extend_from_slice(&dinf);
    minf_body.extend_from_slice(&stbl);
    let minf = wrap_box(b"minf", &minf_body);

    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = wrap_box(b"mdia", &mdia_body);

    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    wrap_box(b"trak", &trak_body)
}

fn wrap_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn build_ftyp() -> Vec<u8> {
    let mut p = Vec::with_capacity(24);
    p.extend_from_slice(b"isom");
    p.extend_from_slice(&0x00000200u32.to_be_bytes());
    p.extend_from_slice(b"isom");
    p.extend_from_slice(b"iso2");
    p.extend_from_slice(b"avc1");
    p.extend_from_slice(b"mp41");
    wrap_box(b"ftyp", &p)
}

fn build_mvhd(timescale: u32, duration: u64, next_track_id: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(100);
    p.extend_from_slice(&[0, 0, 0, 0]); // version 0, flags 0
    p.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    p.extend_from_slice(&0x00010000u32.to_be_bytes()); // rate 1.0
    p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    p.extend_from_slice(&[0u8; 10]); // reserved
    // Identity matrix (36 bytes)
    for &v in &[0x00010000u32, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 24]); // pre_defined
    p.extend_from_slice(&next_track_id.to_be_bytes());
    wrap_box(b"mvhd", &p)
}

fn build_tkhd(track_id: u32, duration: u64, width: u32, height: u32, volume: u16) -> Vec<u8> {
    let mut p = Vec::with_capacity(84);
    p.extend_from_slice(&[0, 0, 0, 3]); // version 0, flags = track_enabled | track_in_movie
    p.extend_from_slice(&0u32.to_be_bytes()); // creation
    p.extend_from_slice(&0u32.to_be_bytes()); // modification
    p.extend_from_slice(&track_id.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    p.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    p.extend_from_slice(&[0u8; 8]); // reserved
    p.extend_from_slice(&0u16.to_be_bytes()); // layer
    p.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    p.extend_from_slice(&volume.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for &v in &[0x00010000u32, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&(width << 16).to_be_bytes());
    p.extend_from_slice(&(height << 16).to_be_bytes());
    wrap_box(b"tkhd", &p)
}

fn build_mdhd(timescale: u32, duration: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(24);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    p.extend_from_slice(&0x55C4u16.to_be_bytes()); // "und"
    p.extend_from_slice(&0u16.to_be_bytes());
    wrap_box(b"mdhd", &p)
}

fn build_hdlr(handler_type: &[u8; 4], name: &str) -> Vec<u8> {
    let mut p = Vec::with_capacity(25 + name.len());
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(handler_type);
    p.extend_from_slice(&[0u8; 12]);
    p.extend_from_slice(name.as_bytes());
    p.push(0);
    wrap_box(b"hdlr", &p)
}

fn build_vmhd() -> Vec<u8> {
    wrap_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
}

fn build_smhd() -> Vec<u8> {
    wrap_box(b"smhd", &[0, 0, 0, 0, 0, 0, 0, 0])
}

fn build_dinf() -> Vec<u8> {
    let url = wrap_box(b"url ", &[0, 0, 0, 1]);
    let mut dref_p = Vec::with_capacity(8 + url.len());
    dref_p.extend_from_slice(&[0, 0, 0, 0]);
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url);
    let dref = wrap_box(b"dref", &dref_p);
    wrap_box(b"dinf", &dref)
}

fn build_avcc_payload(sps: &[u8], pps: &[u8]) -> Result<Vec<u8>, String> {
    if sps.len() < 4 || pps.is_empty() {
        return Err("Missing H.264 SPS or PPS for avcC box".into());
    }
    let profile_idc = sps[1];
    let profile_compat = sps[2];
    let level_idc = sps[3];
    let mut p = Vec::with_capacity(16 + sps.len() + pps.len());
    p.push(1); // configurationVersion
    p.push(profile_idc);
    p.push(profile_compat);
    p.push(level_idc);
    p.push(0xFF); // 4-byte NAL length prefix
    p.push(0xE1); // 1 SPS
    p.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    p.extend_from_slice(sps);
    p.push(1); // 1 PPS
    p.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    p.extend_from_slice(pps);
    if matches!(profile_idc, 100 | 110 | 122 | 244) {
        // ISO/IEC 14496-15 High profile chroma_format=1 (4:2:0 -> 0xFD), 8-bit luma/chroma, 0 SPS ext
        p.extend_from_slice(&[0xFD, 0xF8, 0xF8, 0x00]);
    }
    Ok(p)
}

fn build_video_stsd(width: u32, height: u32, avcc_payload: &[u8]) -> Vec<u8> {
    let avcc = wrap_box(b"avcC", avcc_payload);
    // BT.709 limited-range nclx colr box
    let colr = wrap_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0]);
    let pasp = wrap_box(b"pasp", &[0, 0, 0, 1, 0, 0, 0, 1]);

    let mut avc1_p = Vec::with_capacity(78 + avcc.len() + colr.len() + pasp.len());
    avc1_p.extend_from_slice(&[0u8; 6]); // reserved
    avc1_p.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    avc1_p.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
    avc1_p.extend_from_slice(&(width as u16).to_be_bytes());
    avc1_p.extend_from_slice(&(height as u16).to_be_bytes());
    avc1_p.extend_from_slice(&0x00480000u32.to_be_bytes()); // 72 dpi
    avc1_p.extend_from_slice(&0x00480000u32.to_be_bytes()); // 72 dpi
    avc1_p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    avc1_p.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    avc1_p.extend_from_slice(&[0u8; 32]); // compressorname
    avc1_p.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    avc1_p.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
    avc1_p.extend_from_slice(&avcc);
    avc1_p.extend_from_slice(&colr);
    avc1_p.extend_from_slice(&pasp);
    let avc1 = wrap_box(b"avc1", &avc1_p);

    let mut stsd_p = Vec::with_capacity(8 + avc1.len());
    stsd_p.extend_from_slice(&[0, 0, 0, 0]);
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&avc1);
    wrap_box(b"stsd", &stsd_p)
}

fn build_audio_stsd(aud: &Mp3Track) -> Vec<u8> {
    // ISO 14496-14 ESDS for MPEG-1 Audio Layer III (objectTypeIndication = 0x6B)
    let mut dec_cfg = Vec::with_capacity(15);
    dec_cfg.push(0x04); // DecoderConfigDescrTag
    dec_cfg.push(13); // payload size
    dec_cfg.push(aud.object_type_indication); // 0x6B MPEG-1 Audio / 0x69 MPEG-2 Audio
    dec_cfg.push(0x15); // streamType=5 (audio) << 2 | upstream=0 | reserved=1
    // bufferSizeDB (24-bit) = 6144 bytes
    dec_cfg.extend_from_slice(&[0x00, 0x18, 0x00]);
    dec_cfg.extend_from_slice(&aud.max_bitrate.to_be_bytes());
    dec_cfg.extend_from_slice(&aud.avg_bitrate.to_be_bytes());

    let sl_cfg = [0x06u8, 0x01, 0x02]; // SLConfigDescrTag, len 1, predefined MP4

    let es_payload_len = (3 + dec_cfg.len() + sl_cfg.len()) as u8;
    let mut esds_p = Vec::with_capacity(4 + 2 + es_payload_len as usize);
    esds_p.extend_from_slice(&[0, 0, 0, 0]); // FullBox version=0, flags=0
    esds_p.push(0x03); // ES_DescrTag
    esds_p.push(es_payload_len);
    esds_p.extend_from_slice(&2u16.to_be_bytes()); // ES_ID = 2
    esds_p.push(0x00); // flags
    esds_p.extend_from_slice(&dec_cfg);
    esds_p.extend_from_slice(&sl_cfg);
    let esds = wrap_box(b"esds", &esds_p);

    let mut mp4a_p = Vec::with_capacity(28 + esds.len());
    mp4a_p.extend_from_slice(&[0u8; 6]); // reserved
    mp4a_p.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    mp4a_p.extend_from_slice(&[0u8; 8]); // reserved
    mp4a_p.extend_from_slice(&aud.channels.to_be_bytes());
    mp4a_p.extend_from_slice(&16u16.to_be_bytes()); // samplesize
    mp4a_p.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    mp4a_p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    mp4a_p.extend_from_slice(&(aud.sample_rate << 16).to_be_bytes()); // 16.16 fixed point
    mp4a_p.extend_from_slice(&esds);
    let mp4a = wrap_box(b"mp4a", &mp4a_p);

    let mut stsd_p = Vec::with_capacity(8 + mp4a.len());
    stsd_p.extend_from_slice(&[0, 0, 0, 0]);
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&mp4a);
    wrap_box(b"stsd", &stsd_p)
}

fn build_stts(durations: &[u32]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &d in durations {
        if let Some(last) = runs.last_mut() {
            if last.1 == d {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, d));
    }
    let mut p = Vec::with_capacity(8 + runs.len() * 8);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (cnt, delta) in runs {
        p.extend_from_slice(&cnt.to_be_bytes());
        p.extend_from_slice(&delta.to_be_bytes());
    }
    wrap_box(b"stts", &p)
}

fn build_stts_uniform(count: u32, delta: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(16);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&1u32.to_be_bytes());
    p.extend_from_slice(&count.to_be_bytes());
    p.extend_from_slice(&delta.to_be_bytes());
    wrap_box(b"stts", &p)
}

fn build_stss(syncs: &[u32]) -> Vec<u8> {
    let mut p = Vec::with_capacity(8 + syncs.len() * 4);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&(syncs.len() as u32).to_be_bytes());
    for &idx in syncs {
        p.extend_from_slice(&idx.to_be_bytes());
    }
    wrap_box(b"stss", &p)
}

fn build_stsc(chunk_counts: &[u32]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (i, &cnt) in chunk_counts.iter().enumerate() {
        let first_chunk = (i + 1) as u32;
        if let Some(&(_, prev_cnt)) = runs.last() {
            if prev_cnt == cnt {
                continue;
            }
        }
        runs.push((first_chunk, cnt));
    }
    let mut p = Vec::with_capacity(8 + runs.len() * 12);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (first_chunk, spc) in runs {
        p.extend_from_slice(&first_chunk.to_be_bytes());
        p.extend_from_slice(&spc.to_be_bytes());
        p.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
    }
    wrap_box(b"stsc", &p)
}

fn build_stsz(sizes: &[u32]) -> Vec<u8> {
    let mut p = Vec::with_capacity(12 + sizes.len() * 4);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&0u32.to_be_bytes()); // variable size
    p.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
    for &sz in sizes {
        p.extend_from_slice(&sz.to_be_bytes());
    }
    wrap_box(b"stsz", &p)
}

fn build_chunk_offsets(rel_offsets: &[u64], base: u64, use_co64: bool) -> Vec<u8> {
    if use_co64 {
        let mut p = Vec::with_capacity(8 + rel_offsets.len() * 8);
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.extend_from_slice(&(rel_offsets.len() as u32).to_be_bytes());
        for &rel in rel_offsets {
            p.extend_from_slice(&(base + rel).to_be_bytes());
        }
        wrap_box(b"co64", &p)
    } else {
        let mut p = Vec::with_capacity(8 + rel_offsets.len() * 4);
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.extend_from_slice(&(rel_offsets.len() as u32).to_be_bytes());
        for &rel in rel_offsets {
            p.extend_from_slice(&((base + rel) as u32).to_be_bytes());
        }
        wrap_box(b"stco", &p)
    }
}

#[cfg(test)]
mod tests {
    use super::build_avcc_payload;

    #[test]
    fn avcc_high_profile_encodes_420_chroma_bitfields() {
        // High Profile (profile_idc = 100 = 0x64), compat = 0x00, level 3.1 (0x1F)
        let sps = [0x67, 0x64, 0x00, 0x1F, 0xAC, 0xD9];
        let pps = [0x68, 0xEB, 0xEF, 0x20];
        let avcc = build_avcc_payload(&sps, &pps).expect("high profile avcC");

        // Header(6) + sps_len(2) + sps(6) + num_pps(1) + pps_len(2) + pps(4) + high_ext(4) = 25
        assert_eq!(avcc.len(), 25);
        assert_eq!(avcc[0], 1); // configurationVersion
        assert_eq!(avcc[1], 100); // High profile_idc
        assert_eq!(avcc[4] & 0x03, 0x03); // lengthSizeMinusOne = 3 (4-byte NAL length)
        assert_eq!(avcc[5] & 0x1F, 1); // numOfSequenceParameterSets = 1

        let ext = &avcc[avcc.len() - 4..];
        assert_eq!(ext, &[0xFD, 0xF8, 0xF8, 0x00]);
        assert_eq!(ext[0] & 0xFC, 0xFC); // reserved 6 bits all 1
        assert_eq!(ext[0] & 0x03, 0x01); // chroma_format = 1 (YUV 4:2:0, NOT 0 monochrome)
        assert_eq!(ext[1] & 0xF8, 0xF8); // reserved 5 bits all 1
        assert_eq!(ext[1] & 0x07, 0x00); // bit_depth_luma_minus8 = 0 (8-bit)
        assert_eq!(ext[2] & 0xF8, 0xF8); // reserved 5 bits all 1
        assert_eq!(ext[2] & 0x07, 0x00); // bit_depth_chroma_minus8 = 0 (8-bit)
        assert_eq!(ext[3], 0x00); // numOfSequenceParameterSetExt = 0
    }

    #[test]
    fn avcc_baseline_profile_omits_high_profile_extension() {
        let sps = [0x67, 0x42, 0xC0, 0x1E, 0xDA];
        let pps = [0x68, 0xCE, 0x38, 0x80];
        let avcc = build_avcc_payload(&sps, &pps).expect("baseline avcC");
        // Header(6) + sps_len(2) + sps(5) + num_pps(1) + pps_len(2) + pps(4) = 20 (no 4-byte ext)
        assert_eq!(avcc.len(), 20);
        assert_eq!(avcc[1], 0x42);
    }
}
