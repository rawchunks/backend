use crate::openh264::YuvFrame;

pub fn rgb_to_yuv420_bt709(rgb: &[u8], width: usize, height: usize) -> YuvFrame {
    let cw = width / 2;
    let ch = height / 2;
    let mut y = vec![16u8; width * height];
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];

    for row in 0..height {
        let row_rgb = &rgb[row * width * 3..(row + 1) * width * 3];
        let row_y = &mut y[row * width..(row + 1) * width];
        for col in 0..width {
            let r = row_rgb[col * 3] as f32;
            let g = row_rgb[col * 3 + 1] as f32;
            let b = row_rgb[col * 3 + 2] as f32;
            let yv = 16.0 + 0.182586 * r + 0.614231 * g + 0.062007 * b;
            row_y[col] = yv.round().clamp(16.0, 235.0) as u8;
        }
    }

    for crow in 0..ch {
        let r0 = crow * 2;
        let r1 = (r0 + 1).min(height - 1);
        let row0 = &rgb[r0 * width * 3..(r0 + 1) * width * 3];
        let row1 = &rgb[r1 * width * 3..(r1 + 1) * width * 3];
        let u_row = &mut u[crow * cw..(crow + 1) * cw];
        let v_row = &mut v[crow * cw..(crow + 1) * cw];
        for ccol in 0..cw {
            let c0 = ccol * 2;
            let c1 = (c0 + 1).min(width - 1);
            let r = 0.25
                * (row0[c0 * 3] as f32
                    + row0[c1 * 3] as f32
                    + row1[c0 * 3] as f32
                    + row1[c1 * 3] as f32);
            let g = 0.25
                * (row0[c0 * 3 + 1] as f32
                    + row0[c1 * 3 + 1] as f32
                    + row1[c0 * 3 + 1] as f32
                    + row1[c1 * 3 + 1] as f32);
            let b = 0.25
                * (row0[c0 * 3 + 2] as f32
                    + row0[c1 * 3 + 2] as f32
                    + row1[c0 * 3 + 2] as f32
                    + row1[c1 * 3 + 2] as f32);
            let uv = 128.0 - 0.100644 * r - 0.338572 * g + 0.439216 * b;
            let vv = 128.0 + 0.439216 * r - 0.398942 * g - 0.040274 * b;
            u_row[ccol] = uv.round().clamp(16.0, 240.0) as u8;
            v_row[ccol] = vv.round().clamp(16.0, 240.0) as u8;
        }
    }

    YuvFrame {
        width,
        height,
        y,
        u,
        v,
        pts: 0,
    }
}

pub fn yuv420_bt709_to_rgb(frame: &YuvFrame) -> Vec<u8> {
    let w = frame.width;
    let h = frame.height;
    let cw = w / 2;
    let mut rgb = vec![0u8; w * h * 3];

    // Precompute integer fixed-point (<< 10) BT.709 limited-range tables
    let mut y_tab = [0i32; 256];
    let mut rv_tab = [0i32; 256];
    let mut gu_tab = [0i32; 256];
    let mut gv_tab = [0i32; 256];
    let mut bu_tab = [0i32; 256];
    for i in 0..256 {
        let y_c = ((i as f64) - 16.0) * (255.0 / 219.0);
        let c_d = ((i as f64) - 128.0) * (255.0 / 224.0);
        y_tab[i] = (y_c * 1024.0).round() as i32;
        rv_tab[i] = (1.5748 * c_d * 1024.0).round() as i32;
        gu_tab[i] = (-0.187324 * c_d * 1024.0).round() as i32;
        gv_tab[i] = (-0.468124 * c_d * 1024.0).round() as i32;
        bu_tab[i] = (1.8556 * c_d * 1024.0).round() as i32;
    }

    for row in 0..h {
        let crow = row >> 1;
        let y_row = &frame.y[row * w..(row + 1) * w];
        let u_row = &frame.u[crow * cw..(crow + 1) * cw];
        let v_row = &frame.v[crow * cw..(crow + 1) * cw];
        let out_row = &mut rgb[row * w * 3..(row + 1) * w * 3];
        for col in 0..w {
            let ccol = col >> 1;
            let yc = y_tab[y_row[col] as usize];
            let ui = u_row[ccol] as usize;
            let vi = v_row[ccol] as usize;
            let r = ((yc + rv_tab[vi] + 512) >> 10).clamp(0, 255) as u8;
            let g = ((yc + gu_tab[ui] + gv_tab[vi] + 512) >> 10).clamp(0, 255) as u8;
            let b = ((yc + bu_tab[ui] + 512) >> 10).clamp(0, 255) as u8;
            let base = col * 3;
            out_row[base] = r;
            out_row[base + 1] = g;
            out_row[base + 2] = b;
        }
    }
    rgb
}

fn resize_plane_crop(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    crop_x: f64,
    crop_y: f64,
    crop_w: f64,
    crop_h: f64,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let mut dst = vec![0u8; dst_w * dst_h];
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return dst;
    }

    let scale_x = crop_w / (dst_w as f64);
    let scale_y = crop_h / (dst_h as f64);

    // Use box-area averaging when downscaling >= 1.5x to eliminate aliasing
    if scale_x >= 1.5 && scale_y >= 1.5 {
        for dy in 0..dst_h {
            let y0 = (crop_y + (dy as f64) * scale_y).clamp(0.0, (src_h - 1) as f64);
            let y1 = (crop_y + ((dy + 1) as f64) * scale_y).clamp(y0 + 1e-4, src_h as f64);
            let iy0 = y0.floor() as usize;
            let iy1 = (y1.ceil() as usize).min(src_h).max(iy0 + 1);
            let dst_row = &mut dst[dy * dst_w..(dy + 1) * dst_w];
            for dx in 0..dst_w {
                let x0 = (crop_x + (dx as f64) * scale_x).clamp(0.0, (src_w - 1) as f64);
                let x1 = (crop_x + ((dx + 1) as f64) * scale_x).clamp(x0 + 1e-4, src_w as f64);
                let ix0 = x0.floor() as usize;
                let ix1 = (x1.ceil() as usize).min(src_w).max(ix0 + 1);
                let mut sum = 0u32;
                let mut count = 0u32;
                for sy in iy0..iy1 {
                    let row_off = sy * src_w;
                    for sx in ix0..ix1 {
                        sum += src[row_off + sx] as u32;
                        count += 1;
                    }
                }
                dst_row[dx] = ((sum + count / 2) / count.max(1)) as u8;
            }
        }
        return dst;
    }

    // Separable bilinear interpolation (precomputed x indices & weights)
    let mut x_idx0 = Vec::with_capacity(dst_w);
    let mut x_idx1 = Vec::with_capacity(dst_w);
    let mut x_w = Vec::with_capacity(dst_w);
    let max_x = (src_w - 1) as f64;
    let max_y = (src_h - 1) as f64;

    for dx in 0..dst_w {
        let sx = (crop_x + ((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let ix0 = sx.floor() as usize;
        let ix1 = (ix0 + 1).min(src_w - 1);
        let w = ((sx - (ix0 as f64)) * 256.0).round() as u32;
        x_idx0.push(ix0);
        x_idx1.push(ix1);
        x_w.push(w);
    }

    for dy in 0..dst_h {
        let sy = (crop_y + ((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let iy0 = sy.floor() as usize;
        let iy1 = (iy0 + 1).min(src_h - 1);
        let wy = ((sy - (iy0 as f64)) * 256.0).round() as u32;
        let wy0 = 256 - wy;
        let r0 = &src[iy0 * src_w..(iy0 + 1) * src_w];
        let r1 = &src[iy1 * src_w..(iy1 + 1) * src_w];
        let dst_row = &mut dst[dy * dst_w..(dy + 1) * dst_w];
        for dx in 0..dst_w {
            let ix0 = x_idx0[dx];
            let ix1 = x_idx1[dx];
            let wx = x_w[dx];
            let wx0 = 256 - wx;
            let top = (r0[ix0] as u32) * wx0 + (r0[ix1] as u32) * wx;
            let bot = (r1[ix0] as u32) * wx0 + (r1[ix1] as u32) * wx;
            let val = (top * wy0 + bot * wy + 32768) >> 16;
            dst_row[dx] = val.min(255) as u8;
        }
    }
    dst
}

/// Aspect-fill scale + center crop (`force_original_aspect_ratio=increase, crop=dst_w:dst_h`).
pub fn scale_crop_fill(frame: &YuvFrame, dst_w: usize, dst_h: usize) -> YuvFrame {
    if frame.width == dst_w && frame.height == dst_h {
        return frame.clone();
    }
    let src_aspect = (frame.width as f64) / (frame.height as f64);
    let dst_aspect = (dst_w as f64) / (dst_h as f64);
    let (crop_w, crop_h) = if src_aspect > dst_aspect {
        ((frame.height as f64) * dst_aspect, frame.height as f64)
    } else {
        (frame.width as f64, (frame.width as f64) / dst_aspect)
    };
    let crop_x = ((frame.width as f64) - crop_w) * 0.5;
    let crop_y = ((frame.height as f64) - crop_h) * 0.5;

    let y = resize_plane_crop(
        &frame.y,
        frame.width,
        frame.height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        dst_w,
        dst_h,
    );
    let u = resize_plane_crop(
        &frame.u,
        frame.width / 2,
        frame.height / 2,
        crop_x * 0.5,
        crop_y * 0.5,
        crop_w * 0.5,
        crop_h * 0.5,
        dst_w / 2,
        dst_h / 2,
    );
    let v = resize_plane_crop(
        &frame.v,
        frame.width / 2,
        frame.height / 2,
        crop_x * 0.5,
        crop_y * 0.5,
        crop_w * 0.5,
        crop_h * 0.5,
        dst_w / 2,
        dst_h / 2,
    );
    YuvFrame {
        width: dst_w,
        height: dst_h,
        y,
        u,
        v,
        pts: frame.pts,
    }
}

/// Fit inside `max_w x max_h` preserving aspect ratio, ensuring even output dimensions.
pub fn fit_even_dims(src_w: usize, src_h: usize, max_w: usize, max_h: usize) -> (usize, usize) {
    if src_w == 0 || src_h == 0 {
        return (2, 2);
    }
    let scale = ((max_w as f64) / (src_w as f64))
        .min((max_h as f64) / (src_h as f64))
        .min(1.0);
    let w = ((((src_w as f64) * scale).round() as usize) & !1).max(2);
    let h = ((((src_h as f64) * scale).round() as usize) & !1).max(2);
    (w, h)
}

pub fn scale_fit(frame: &YuvFrame, max_w: usize, max_h: usize) -> YuvFrame {
    let (dst_w, dst_h) = fit_even_dims(frame.width, frame.height, max_w, max_h);
    if dst_w == frame.width && dst_h == frame.height {
        return frame.clone();
    }
    let y = resize_plane_crop(
        &frame.y,
        frame.width,
        frame.height,
        0.0,
        0.0,
        frame.width as f64,
        frame.height as f64,
        dst_w,
        dst_h,
    );
    let u = resize_plane_crop(
        &frame.u,
        frame.width / 2,
        frame.height / 2,
        0.0,
        0.0,
        (frame.width / 2) as f64,
        (frame.height / 2) as f64,
        dst_w / 2,
        dst_h / 2,
    );
    let v = resize_plane_crop(
        &frame.v,
        frame.width / 2,
        frame.height / 2,
        0.0,
        0.0,
        (frame.width / 2) as f64,
        (frame.height / 2) as f64,
        dst_w / 2,
        dst_h / 2,
    );
    YuvFrame {
        width: dst_w,
        height: dst_h,
        y,
        u,
        v,
        pts: frame.pts,
    }
}

/// Extract full-range 8-bit grayscale (`dst_w x dst_h`) from Y plane (expanding limited-range BT.709).
pub fn extract_gray_plane(frame: &YuvFrame, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut scaled = resize_plane_crop(
        &frame.y,
        frame.width,
        frame.height,
        0.0,
        0.0,
        frame.width as f64,
        frame.height as f64,
        dst_w,
        dst_h,
    );
    for px in &mut scaled {
        let v = ((*px as i32) - 16).clamp(0, 219);
        *px = ((v * 255 + 109) / 219).clamp(0, 255) as u8;
    }
    scaled
}

/// Centered zoom punch (`zoom = 1.08 - 0.08 * on / 6` for `on < 6`).
pub fn apply_zoom_punch(frame: &YuvFrame, zoom: f64) -> YuvFrame {
    if zoom <= 1.0001 {
        return frame.clone();
    }
    let crop_w = (frame.width as f64) / zoom;
    let crop_h = (frame.height as f64) / zoom;
    let crop_x = ((frame.width as f64) - crop_w) * 0.5;
    let crop_y = ((frame.height as f64) - crop_h) * 0.5;
    let y = resize_plane_crop(
        &frame.y,
        frame.width,
        frame.height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        frame.width,
        frame.height,
    );
    let u = resize_plane_crop(
        &frame.u,
        frame.width / 2,
        frame.height / 2,
        crop_x * 0.5,
        crop_y * 0.5,
        crop_w * 0.5,
        crop_h * 0.5,
        frame.width / 2,
        frame.height / 2,
    );
    let v = resize_plane_crop(
        &frame.v,
        frame.width / 2,
        frame.height / 2,
        crop_x * 0.5,
        crop_y * 0.5,
        crop_w * 0.5,
        crop_h * 0.5,
        frame.width / 2,
        frame.height / 2,
    );
    YuvFrame {
        width: frame.width,
        height: frame.height,
        y,
        u,
        v,
        pts: frame.pts,
    }
}

/// Apply brightness, contrast, and saturation adjustments directly in BT.709 limited-range YUV420p.
pub fn apply_eq_inplace(frame: &mut YuvFrame, brightness: f64, contrast: f64, saturation: f64) {
    let need_y = brightness.abs() >= 1e-4 || (contrast - 1.0).abs() >= 1e-4;
    let need_uv = (saturation - 1.0).abs() >= 1e-4;
    if !need_y && !need_uv {
        return;
    }

    if need_y {
        let mut y_lut = [0u8; 256];
        for i in 0..256 {
            let yn = ((i as f64) - 16.0) / 219.0;
            let out = ((yn - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0);
            y_lut[i] = (out * 219.0 + 16.0).round().clamp(16.0, 235.0) as u8;
        }
        for px in &mut frame.y {
            *px = y_lut[*px as usize];
        }
    }

    if need_uv {
        let mut uv_lut = [0u8; 256];
        for i in 0..256 {
            let out = ((i as f64) - 128.0) * saturation + 128.0;
            uv_lut[i] = out.round().clamp(16.0, 240.0) as u8;
        }
        for px in &mut frame.u {
            *px = uv_lut[*px as usize];
        }
        for px in &mut frame.v {
            *px = uv_lut[*px as usize];
        }
    }
}

/// Blend two identical-resolution YUV420p frames with transition `kind` at progress `p` in `(0, 1)`.
pub fn xfade_frames(a: &YuvFrame, b: &YuvFrame, kind: &str, p: f64) -> YuvFrame {
    let p = p.clamp(0.0, 1.0);
    let w = a.width;
    let h = a.height;
    let cw = w / 2;
    let ch = h / 2;
    let mut y = vec![16u8; w * h];
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];

    match kind {
        "fadeblack" | "fadewhite" => {
            let target_y = if kind == "fadewhite" { 235.0 } else { 16.0 };
            let target_uv = 128.0;
            if p < 0.5 {
                let t = p * 2.0; // 0 -> 1 toward target
                let inv = 1.0 - t;
                for i in 0..y.len() {
                    y[i] = ((a.y[i] as f64) * inv + target_y * t).round().clamp(16.0, 235.0) as u8;
                }
                for i in 0..u.len() {
                    u[i] = ((a.u[i] as f64) * inv + target_uv * t).round().clamp(16.0, 240.0) as u8;
                    v[i] = ((a.v[i] as f64) * inv + target_uv * t).round().clamp(16.0, 240.0) as u8;
                }
            } else {
                let t = (p - 0.5) * 2.0; // 0 -> 1 from target to b
                let inv = 1.0 - t;
                for i in 0..y.len() {
                    y[i] = (target_y * inv + (b.y[i] as f64) * t).round().clamp(16.0, 235.0) as u8;
                }
                for i in 0..u.len() {
                    u[i] = (target_uv * inv + (b.u[i] as f64) * t).round().clamp(16.0, 240.0) as u8;
                    v[i] = (target_uv * inv + (b.v[i] as f64) * t).round().clamp(16.0, 240.0) as u8;
                }
            }
        }
        "smoothleft" => {
            // Feathered horizontal wipe from right to left
            let feather = ((w as f64) * 0.08).max(4.0);
            let split = (1.0 - p) * ((w as f64) + feather) - feather * 0.5;
            let mut y_alpha = vec![0u32; w];
            for x in 0..w {
                let raw = (((x as f64) - split) / feather + 0.5).clamp(0.0, 1.0);
                let smooth = raw * raw * (3.0 - 2.0 * raw);
                y_alpha[x] = (smooth * 256.0).round() as u32;
            }
            for row in 0..h {
                let off = row * w;
                for x in 0..w {
                    let wb = y_alpha[x];
                    let wa = 256 - wb;
                    y[off + x] = (((a.y[off + x] as u32) * wa + (b.y[off + x] as u32) * wb + 128) >> 8) as u8;
                }
            }
            let mut uv_alpha = vec![0u32; cw];
            for cx in 0..cw {
                uv_alpha[cx] = y_alpha[(cx * 2).min(w - 1)];
            }
            for row in 0..ch {
                let off = row * cw;
                for cx in 0..cw {
                    let wb = uv_alpha[cx];
                    let wa = 256 - wb;
                    u[off + cx] = (((a.u[off + cx] as u32) * wa + (b.u[off + cx] as u32) * wb + 128) >> 8) as u8;
                    v[off + cx] = (((a.v[off + cx] as u32) * wa + (b.v[off + cx] as u32) * wb + 128) >> 8) as u8;
                }
            }
        }
        _ => {
            // Default "fade" (linear cross-dissolve)
            let wb = (p * 256.0).round() as u32;
            let wa = 256 - wb;
            for i in 0..y.len() {
                y[i] = (((a.y[i] as u32) * wa + (b.y[i] as u32) * wb + 128) >> 8) as u8;
            }
            for i in 0..u.len() {
                u[i] = (((a.u[i] as u32) * wa + (b.u[i] as u32) * wb + 128) >> 8) as u8;
                v[i] = (((a.v[i] as u32) * wa + (b.v[i] as u32) * wb + 128) >> 8) as u8;
            }
        }
    }

    YuvFrame {
        width: w,
        height: h,
        y,
        u,
        v,
        pts: 0,
    }
}
