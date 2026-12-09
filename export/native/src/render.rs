use aom_roar::{
    AnimatedCartesian, AudioElementConfig, BinauralFilterProfile, CartesianControlRelativeTime,
    CartesianCoordinate, ChannelBasedConfig, Config, ElementRenderingConfig,
    HeadphonesRenderingMode, HighOrderAmbisonics, InputLayout, ObjectBasedConfig, ObjectPosition,
    OutputLayout, PlanarBufferMut, PlanarBufferRef, RoarRenderer, SampleRate, Samples,
    SceneBasedConfig,
};
use sha2::{Digest, Sha256};

use crate::scene::{
    BedKind, Filter, Interpolation, Prepared, Scene, evaluate_trajectory, polar_to_cartesian,
};
use crate::wav::{self, Meter};

const ROAR_RATE: u32 = 48_000;
const ROAR_BLOCK: usize = 960; // 20 ms @ 48 kHz

pub struct Binaural {
    pub wav: Vec<u8>,
    pub rate: u32,
    pub bits: u16,
    pub duration_sec: f64,
    pub meter: Meter,
    pub sha256: String,
}

fn filter_profile(f: Filter) -> BinauralFilterProfile {
    match f {
        Filter::Direct => BinauralFilterProfile::Direct,
        Filter::Ambient => BinauralFilterProfile::Ambient,
        Filter::Reverberant => BinauralFilterProfile::Reverberant,
    }
}

/// Render a spatial scene (channel bed, 1st–3rd order HOA, + discrete 3D objects with OAR v1.0
/// INTER_BEZIER trajectories) into a 2-channel binaural master using AOMedia's official pure-Rust
/// `aom-roar 1.2.0` renderer (`BSD-3-Clause-Clear` + AOM Patent 1.0) and `rubato 5.1.0` resampling.
pub fn binaural(scene: &Scene, prepared: &Prepared) -> Result<Binaural, String> {
    let bed_48 = wav::resample(&prepared.bed_audio, prepared.sample_rate, ROAR_RATE)?;
    let mut obj_48 = Vec::with_capacity(prepared.object_audio.len());
    for obj in &prepared.object_audio {
        let resampled = wav::resample(&[obj.clone()], prepared.sample_rate, ROAR_RATE)?;
        obj_48.push(resampled.into_iter().next().unwrap_or_default());
    }

    let total_48 = bed_48
        .first()
        .map(|c| c.len())
        .unwrap_or(ROAR_BLOCK)
        .max(ROAR_BLOCK);
    let blocks = total_48.div_ceil(ROAR_BLOCK);
    let padded_len = blocks * ROAR_BLOCK;

    let mut bed_padded = bed_48;
    for ch in &mut bed_padded {
        ch.resize(padded_len, 0.0);
    }
    for ch in &mut obj_48 {
        ch.resize(padded_len, 0.0);
    }

    let rendering_cfg = ElementRenderingConfig {
        headphones_rendering_mode: HeadphonesRenderingMode::WorldLocked,
        binaural_filter_profile: filter_profile(scene.filter_profile),
    };

    let block_samples =
        Samples::new(ROAR_BLOCK as u32).map_err(|e| format!("ROAR block size error: {e:?}"))?;
    let roar_cfg = Config::new(
        OutputLayout::Binaural,
        block_samples,
        SampleRate::new(ROAR_RATE).map_err(|e| format!("ROAR sample rate error: {e:?}"))?,
    )
    .map_err(|e| format!("ROAR config error: {e:?}"))?;

    let mut renderer =
        RoarRenderer::create(&roar_cfg).map_err(|e| format!("ROAR create error: {e:?}"))?;
    let group_id = renderer
        .add_audio_group()
        .map_err(|e| format!("ROAR group error: {e:?}"))?;

    let bed_element_id: u32 = 1;
    let bed_cfg = match scene.bed.kind {
        BedKind::Stereo => AudioElementConfig::ChannelBased(ChannelBasedConfig {
            layout: InputLayout::Stereo,
            downmix_info: None,
            rendering_config: Some(rendering_cfg),
        }),
        BedKind::Surround51 => AudioElementConfig::ChannelBased(ChannelBasedConfig {
            layout: InputLayout::Layout51,
            downmix_info: None,
            rendering_config: Some(rendering_cfg),
        }),
        BedKind::Surround714 => AudioElementConfig::ChannelBased(ChannelBasedConfig {
            layout: InputLayout::Layout714,
            downmix_info: None,
            rendering_config: Some(rendering_cfg),
        }),
        BedKind::Hoa => {
            let order = match scene.bed.order.unwrap_or(1) {
                1 => HighOrderAmbisonics::Order1,
                2 => HighOrderAmbisonics::Order2,
                _ => HighOrderAmbisonics::Order3,
            };
            AudioElementConfig::SceneBased(SceneBasedConfig {
                order,
                rendering_config: Some(rendering_cfg),
            })
        }
    };
    renderer
        .add_element(group_id, bed_element_id, &bed_cfg)
        .map_err(|e| format!("ROAR add bed element error: {e:?}"))?;

    let mut sorted_kfs = Vec::with_capacity(scene.objects.len());
    for (idx, obj) in scene.objects.iter().enumerate() {
        let element_id = 2 + idx as u32;
        let obj_cfg = AudioElementConfig::ObjectBased(
            ObjectBasedConfig::new(1, Some(rendering_cfg))
                .map_err(|e| format!("ROAR object config error: {e:?}"))?,
        );
        renderer
            .add_element(group_id, element_id, &obj_cfg)
            .map_err(|e| format!("ROAR add object element error: {e:?}"))?;
        sorted_kfs.push(obj.sorted_keyframes());
    }

    let mut out_l = vec![0.0f32; padded_len];
    let mut out_r = vec![0.0f32; padded_len];
    let mut block_l = vec![0.0f32; ROAR_BLOCK];
    let mut block_r = vec![0.0f32; ROAR_BLOCK];

    for b in 0..blocks {
        let start = b * ROAR_BLOCK;
        let end = start + ROAR_BLOCK;
        let t0 = (start as f64) / (ROAR_RATE as f64);
        let t1 = (end as f64) / (ROAR_RATE as f64);
        let tm = (t0 + t1) * 0.5;

        for (idx, kfs) in sorted_kfs.iter().enumerate() {
            let element_id = 2 + idx as u32;
            let (az0, el0, d0, _) = evaluate_trajectory(kfs, t0);
            let (az1, el1, d1, _) = evaluate_trajectory(kfs, t1);
            let (azm, elm, dm, _) = evaluate_trajectory(kfs, tm);
            let (x0, y0, z0) = polar_to_cartesian(az0, el0, d0);
            let (x1, y1, z1) = polar_to_cartesian(az1, el1, d1);
            let (xm, ym, zm) = polar_to_cartesian(azm, elm, dm);

            let c_start = CartesianCoordinate::new(x0, y0, z0)
                .map_err(|e| format!("ROAR start coord error: {e:?}"))?;
            let c_end = CartesianCoordinate::new(x1, y1, z1)
                .map_err(|e| format!("ROAR end coord error: {e:?}"))?;
            // Quadratic Bezier control point passing through midpoint (xm, ym, zm) at t=0.5:
            // P_ctrl = 2*M - 0.5*(P0 + P1)
            let c_ctrl = CartesianCoordinate::new(
                2.0 * xm - 0.5 * (x0 + x1),
                2.0 * ym - 0.5 * (y0 + y1),
                2.0 * zm - 0.5 * (z0 + z1),
            )
            .map_err(|e| format!("ROAR ctrl coord error: {e:?}"))?;

            let interp = kfs
                .iter()
                .find(|k| k.time_sec >= t0)
                .map(|k| k.interpolation)
                .unwrap_or(Interpolation::Bezier);

            let anim = match interp {
                Interpolation::Step => AnimatedCartesian::Step { value: c_start },
                Interpolation::Linear => AnimatedCartesian::Linear {
                    start: c_start,
                    end: c_end,
                },
                Interpolation::Bezier => AnimatedCartesian::Bezier {
                    start: c_start,
                    end: c_end,
                    control: c_ctrl,
                    control_relative_time: CartesianControlRelativeTime {
                        x: 0.5,
                        y: 0.5,
                        z: 0.5,
                    },
                },
            };

            let pos = ObjectPosition::AnimatedCartesian(vec![anim]);
            renderer
                .update_element_positions(element_id, &pos, block_samples)
                .map_err(|e| format!("ROAR update position error: {e:?}"))?;
        }

        let bed_slices: Vec<&[f32]> = bed_padded.iter().map(|c| &c[start..end]).collect();
        let obj_slices: Vec<[&[f32]; 1]> = obj_48.iter().map(|c| [&c[start..end]]).collect();

        let mut inputs = Vec::with_capacity(1 + obj_slices.len());
        let bed_buf = PlanarBufferRef::new(&bed_slices, bed_slices.len(), block_samples)
            .map_err(|e| format!("ROAR bed buffer error: {e:?}"))?;
        inputs.push((bed_element_id, bed_buf));
        for (idx, slice_arr) in obj_slices.iter().enumerate() {
            let obj_buf = PlanarBufferRef::new(slice_arr, 1, block_samples)
                .map_err(|e| format!("ROAR object buffer error: {e:?}"))?;
            inputs.push((2 + idx as u32, obj_buf));
        }

        block_l.fill(0.0);
        block_r.fill(0.0);
        let mut out_slices: [&mut [f32]; 2] = [block_l.as_mut_slice(), block_r.as_mut_slice()];
        let mut out_buf = PlanarBufferMut::new(&mut out_slices, 2, block_samples)
            .map_err(|e| format!("ROAR output buffer error: {e:?}"))?;
        renderer
            .render(&inputs, &mut out_buf)
            .map_err(|e| format!("ROAR render error: {e:?}"))?;

        out_l[start..end].copy_from_slice(&block_l);
        out_r[start..end].copy_from_slice(&block_r);
    }

    out_l.truncate(total_48);
    out_r.truncate(total_48);

    let mut stereo = if prepared.sample_rate != ROAR_RATE {
        wav::resample(&[out_l, out_r], ROAR_RATE, prepared.sample_rate)?
    } else {
        vec![out_l, out_r]
    };
    for ch in &mut stereo {
        ch.truncate(prepared.total_frames);
        if ch.len() < prepared.total_frames {
            ch.resize(prepared.total_frames, 0.0);
        }
    }

    // Enforce ITU-R BS.1770-4 true-peak ceiling (default <= -1.0 dBTP)
    let ceiling_dbtp = scene.ceiling_dbtp.unwrap_or(-1.0).clamp(-12.0, 0.0);
    let mut meter = wav::loudness(&stereo, prepared.sample_rate);
    for _ in 0..2 {
        if meter.true_peak <= ceiling_dbtp {
            break;
        }
        let trim_linear = 10.0f64.powf((ceiling_dbtp - meter.true_peak - 0.05) / 20.0) as f32;
        for ch in &mut stereo {
            for s in ch.iter_mut() {
                *s *= trim_linear;
            }
        }
        meter = wav::loudness(&stereo, prepared.sample_rate);
    }
    for ch in &mut stereo {
        for s in ch.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
    }

    let wav_bytes = wav::encode(&stereo, prepared.sample_rate, scene.bit_depth);
    let sha256 = hex(&Sha256::digest(&wav_bytes));

    Ok(Binaural {
        wav: wav_bytes,
        rate: prepared.sample_rate,
        bits: scene.bit_depth,
        duration_sec: prepared.duration_sec,
        meter,
        sha256,
    })
}

pub fn hex(bytes: &[u8]) -> String {
    const TABLE: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(TABLE[(b >> 4) as usize] as char);
        out.push(TABLE[(b & 0x0f) as usize] as char);
    }
    out
}
