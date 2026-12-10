use crate::openh264::YuvFrame;
use crate::yuv::{rgb_to_yuv420_bt709, yuv420_bt709_to_rgb};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageBuffer, Rgb};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

pub fn load_image(path: &Path) -> Result<DynamicImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    image::load_from_memory(&bytes).map_err(|e| format!("decode image {}: {e}", path.display()))
}

pub fn save_rgb_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8, out_path: &Path) -> Result<(), String> {
    let file = File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut writer = BufWriter::new(file);
    let mut enc = JpegEncoder::new_with_quality(&mut writer, quality.clamp(1, 100));
    enc.encode(rgb, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("encode jpeg {}: {e}", out_path.display()))
}

pub fn save_yuv_as_jpeg(
    frame: &YuvFrame,
    max_width: Option<usize>,
    max_height: Option<usize>,
    quality: u8,
    out_path: &Path,
) -> Result<(), String> {
    let rgb = yuv420_bt709_to_rgb(frame);
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(frame.width as u32, frame.height as u32, rgb)
            .ok_or("Invalid RGB dimensions")?;
    let (target_w, target_h) = match (max_width, max_height) {
        (Some(mw), Some(mh)) => {
            let scale = ((mw as f64) / (frame.width as f64))
                .min((mh as f64) / (frame.height as f64))
                .min(1.0);
            let w = ((((frame.width as f64) * scale).round() as u32) & !1).max(2);
            let h = ((((frame.height as f64) * scale).round() as u32) & !1).max(2);
            (w, h)
        }
        (Some(mw), None) => {
            if frame.width <= mw {
                (frame.width as u32, frame.height as u32)
            } else {
                let scale = (mw as f64) / (frame.width as f64);
                let w = (mw as u32).max(2);
                let h = ((((frame.height as f64) * scale).round() as u32) & !1).max(2);
                (w, h)
            }
        }
        _ => (frame.width as u32, frame.height as u32),
    };

    if target_w == frame.width as u32 && target_h == frame.height as u32 {
        save_rgb_jpeg(img.as_raw(), target_w, target_h, quality, out_path)
    } else {
        let resized = image::imageops::resize(&img, target_w, target_h, FilterType::Lanczos3);
        save_rgb_jpeg(resized.as_raw(), target_w, target_h, quality, out_path)
    }
}

pub fn normalize_image_file(
    in_path: &Path,
    mode: &str,
    max_edge: u32,
    grid: u32,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<(), String> {
    let img = load_image(in_path)?;
    let (iw, ih) = img.dimensions();
    if iw == 0 || ih == 0 {
        return Err("Input image has zero dimensions".into());
    }

    let final_rgb = if mode == "assets" {
        let g = grid.max(2) as f64;
        let max_e = max_edge.max(16) as f64;
        let iw_f = iw as f64;
        let ih_f = ih as f64;
        let raw_w = iw_f.min(if iw > ih { max_e } else { iw_f * max_e / ih_f.max(1.0) });
        let raw_h = ih_f.min(if ih > iw { max_e } else { ih_f * max_e / iw_f.max(1.0) });
        let tw = ((raw_w / g).round() * g).max(g) as u32;
        let th = ((raw_h / g).round() * g).max(g) as u32;
        img.resize_exact(tw, th, FilterType::Lanczos3).to_rgb8()
    } else {
        let tw = width.max(2);
        let th = height.max(2);
        aspect_fill_crop_rgb(&img, tw, th)
    };

    save_rgb_jpeg(final_rgb.as_raw(), final_rgb.width(), final_rgb.height(), 90, out_path)
}

pub fn aspect_fill_crop_rgb(img: &DynamicImage, target_w: u32, target_h: u32) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let (iw, ih) = img.dimensions();
    let scale = ((target_w as f64) / (iw as f64)).max((target_h as f64) / (ih as f64));
    let scaled_w = ((iw as f64) * scale).ceil().max(target_w as f64) as u32;
    let scaled_h = ((ih as f64) * scale).ceil().max(target_h as f64) as u32;
    let resized = img.resize_exact(scaled_w, scaled_h, FilterType::Lanczos3);
    let x = (scaled_w - target_w) / 2;
    let y = (scaled_h - target_h) / 2;
    resized.crop_imm(x, y, target_w, target_h).to_rgb8()
}

pub fn load_still_as_yuv420(path: &Path, width: usize, height: usize) -> Result<YuvFrame, String> {
    let img = load_image(path)?;
    let rgb = aspect_fill_crop_rgb(&img, width as u32, height as u32);
    Ok(rgb_to_yuv420_bt709(rgb.as_raw(), width, height))
}
