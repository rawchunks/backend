use libloading::Library;
use std::ffi::{c_char, c_int, c_long, c_longlong, c_uint, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::OnceLock;

pub const MAX_SPATIAL_LAYER_NUM: usize = 4;
pub const MAX_LAYER_NUM_OF_FRAME: usize = 128;
pub const MAX_SLICES_NUM_TMP: usize = 35;

pub const VIDEO_FORMAT_I420: c_int = 23;
pub const VIDEO_FRAME_TYPE_IDR: c_int = 1;
pub const VIDEO_FRAME_TYPE_I: c_int = 2;
pub const VIDEO_FRAME_TYPE_SKIP: c_int = 4;

pub const USAGE_CAMERA_VIDEO_REAL_TIME: c_int = 0;

pub const RC_BITRATE_MODE: c_int = 1;

pub const COMPLEXITY_MEDIUM: c_int = 1;
pub const COMPLEXITY_HIGH: c_int = 2;

pub const CONSTANT_ID: c_int = 0;
pub const SM_SINGLE_SLICE: c_int = 0;

pub const PRO_BASELINE: c_int = 66;
pub const PRO_MAIN: c_int = 77;
pub const PRO_HIGH: c_int = 100;

pub const LEVEL_4_1: c_int = 41;
pub const LEVEL_5_1: c_int = 51;

pub const VF_UNDEF: u8 = 5;
pub const CP_BT709: u8 = 1;
pub const TRC_BT709: u8 = 1;
pub const CM_BT709: u8 = 1;
pub const ASP_1X1: c_int = 1;

pub const ENCODER_OPTION_DATAFORMAT: c_int = 0;
pub const ENCODER_OPTION_TRACE_LEVEL: c_int = 25;

pub const DECODER_OPTION_TRACE_LEVEL: c_int = 9;
pub const DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER: c_int = 18;

pub const WELS_LOG_QUIET: c_int = 0;
pub const ERROR_CON_SLICE_COPY: c_int = 2;
pub const VIDEO_BITSTREAM_AVC: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SSliceArgument {
    pub ui_slice_mode: c_int,
    pub ui_slice_num: c_uint,
    pub ui_slice_mb_num: [c_uint; MAX_SLICES_NUM_TMP],
    pub ui_slice_size_constraint: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SSpatialLayerConfig {
    pub i_video_width: c_int,
    pub i_video_height: c_int,
    pub f_frame_rate: f32,
    pub i_spatial_bitrate: c_int,
    pub i_max_spatial_bitrate: c_int,
    pub ui_profile_idc: c_int,
    pub ui_level_idc: c_int,
    pub i_d_layer_qp: c_int,
    pub s_slice_argument: SSliceArgument,
    pub b_video_signal_type_present: bool,
    pub ui_video_format: u8,
    pub b_full_range: bool,
    pub b_color_description_present: bool,
    pub ui_color_primaries: u8,
    pub ui_transfer_characteristics: u8,
    pub ui_color_matrix: u8,
    pub b_aspect_ratio_present: bool,
    pub e_aspect_ratio: c_int,
    pub s_aspect_ratio_ext_width: u16,
    pub s_aspect_ratio_ext_height: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SEncParamExt {
    pub i_usage_type: c_int,
    pub i_pic_width: c_int,
    pub i_pic_height: c_int,
    pub i_target_bitrate: c_int,
    pub i_rc_mode: c_int,
    pub f_max_frame_rate: f32,
    pub i_temporal_layer_num: c_int,
    pub i_spatial_layer_num: c_int,
    pub s_spatial_layers: [SSpatialLayerConfig; MAX_SPATIAL_LAYER_NUM],
    pub i_complexity_mode: c_int,
    pub ui_intra_period: c_uint,
    pub i_num_ref_frame: c_int,
    pub e_sps_pps_id_strategy: c_int,
    pub b_prefix_nal_adding_ctrl: bool,
    pub b_enable_ssei: bool,
    pub b_simulcast_avc: bool,
    pub i_padding_flag: c_int,
    pub i_entropy_coding_mode_flag: c_int,
    pub b_enable_frame_skip: bool,
    pub i_max_bitrate: c_int,
    pub i_max_qp: c_int,
    pub i_min_qp: c_int,
    pub ui_max_nal_size: c_uint,
    pub b_enable_long_term_reference: bool,
    pub i_ltr_ref_num: c_int,
    pub i_ltr_mark_period: c_uint,
    pub i_multiple_thread_idc: u16,
    pub b_use_load_balancing: bool,
    pub i_loop_filter_disable_idc: c_int,
    pub i_loop_filter_alpha_c0_offset: c_int,
    pub i_loop_filter_beta_offset: c_int,
    pub b_enable_denoise: bool,
    pub b_enable_background_detection: bool,
    pub b_enable_adaptive_quant: bool,
    pub b_enable_frame_cropping_flag: bool,
    pub b_enable_scene_change_detect: bool,
    pub b_is_lossless_link: bool,
    pub b_fix_rc_overshoot: bool,
    pub i_idr_bitrate_ratio: c_int,
    pub b_psnr_y: bool,
    pub b_psnr_u: bool,
    pub b_psnr_v: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SVideoProperty {
    pub size: c_uint,
    pub e_video_bs_type: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SDecodingParam {
    pub p_file_name_restructed: *mut c_char,
    pub ui_cpu_load: c_uint,
    pub ui_target_dq_layer: u8,
    pub e_ec_active_idc: c_int,
    pub b_parse_only: bool,
    pub s_video_property: SVideoProperty,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SLayerBSInfo {
    pub ui_temporal_id: u8,
    pub ui_spatial_id: u8,
    pub ui_quality_id: u8,
    pub e_frame_type: c_int,
    pub ui_layer_type: u8,
    pub i_sub_seq_id: c_int,
    pub i_nal_count: c_int,
    pub p_nal_length_in_byte: *mut c_int,
    pub p_bs_buf: *mut u8,
    pub r_psnr: [f32; 3],
}

#[repr(C)]
pub struct SFrameBSInfo {
    pub i_layer_num: c_int,
    pub s_layer_info: [SLayerBSInfo; MAX_LAYER_NUM_OF_FRAME],
    pub e_frame_type: c_int,
    pub i_frame_size_in_bytes: c_int,
    pub ui_time_stamp: c_longlong,
}

#[repr(C)]
pub struct SSourcePicture {
    pub i_color_format: c_int,
    pub i_stride: [c_int; 4],
    pub p_data: [*mut u8; 4],
    pub i_pic_width: c_int,
    pub i_pic_height: c_int,
    pub ui_time_stamp: c_longlong,
    pub b_psnr_y: bool,
    pub b_psnr_u: bool,
    pub b_psnr_v: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SSysMEMBuffer {
    pub i_width: c_int,
    pub i_height: c_int,
    pub i_format: c_int,
    pub i_stride: [c_int; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SBufferInfo {
    pub i_buffer_status: c_int,
    pub ui_in_bs_time_stamp: u64,
    pub ui_out_yuv_time_stamp: u64,
    pub usr_data: SSysMEMBuffer,
    pub p_dst: [*mut u8; 3],
}

#[repr(C)]
struct ISVCEncoderVtbl {
    initialize: extern "C" fn(*mut ISVCEncoder, *const c_void) -> c_int,
    initialize_ext: extern "C" fn(*mut ISVCEncoder, *const SEncParamExt) -> c_int,
    get_default_params: extern "C" fn(*mut ISVCEncoder, *mut SEncParamExt) -> c_int,
    uninitialize: extern "C" fn(*mut ISVCEncoder) -> c_int,
    encode_frame: extern "C" fn(*mut ISVCEncoder, *const SSourcePicture, *mut SFrameBSInfo) -> c_int,
    encode_parameter_sets: extern "C" fn(*mut ISVCEncoder, *mut SFrameBSInfo) -> c_int,
    force_intra_frame: extern "C" fn(*mut ISVCEncoder, bool, c_int) -> c_int,
    set_option: extern "C" fn(*mut ISVCEncoder, c_int, *mut c_void) -> c_int,
    get_option: extern "C" fn(*mut ISVCEncoder, c_int, *mut c_void) -> c_int,
}

#[repr(C)]
struct ISVCEncoder {
    vtbl: *const ISVCEncoderVtbl,
}

#[repr(C)]
struct ISVCDecoderVtbl {
    initialize: extern "C" fn(*mut ISVCDecoder, *const SDecodingParam) -> c_long,
    uninitialize: extern "C" fn(*mut ISVCDecoder) -> c_long,
    decode_frame: extern "C" fn(
        *mut ISVCDecoder,
        *const u8,
        c_int,
        *mut *mut u8,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int,
    decode_frame_no_delay: extern "C" fn(
        *mut ISVCDecoder,
        *const u8,
        c_int,
        *mut *mut u8,
        *mut SBufferInfo,
    ) -> c_int,
    decode_frame2: extern "C" fn(
        *mut ISVCDecoder,
        *const u8,
        c_int,
        *mut *mut u8,
        *mut SBufferInfo,
    ) -> c_int,
    flush_frame: extern "C" fn(*mut ISVCDecoder, *mut *mut u8, *mut SBufferInfo) -> c_int,
    decode_parser: extern "C" fn(*mut ISVCDecoder, *const u8, c_int, *mut c_void) -> c_int,
    decode_frame_ex: extern "C" fn(
        *mut ISVCDecoder,
        *const u8,
        c_int,
        *mut u8,
        c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int,
    set_option: extern "C" fn(*mut ISVCDecoder, c_int, *mut c_void) -> c_long,
    get_option: extern "C" fn(*mut ISVCDecoder, c_int, *mut c_void) -> c_long,
}

#[repr(C)]
struct ISVCDecoder {
    vtbl: *const ISVCDecoderVtbl,
}

type FnCreateEncoder = unsafe extern "C" fn(*mut *mut ISVCEncoder) -> c_int;
type FnDestroyEncoder = unsafe extern "C" fn(*mut ISVCEncoder);
type FnCreateDecoder = unsafe extern "C" fn(*mut *mut ISVCDecoder) -> c_long;
type FnDestroyDecoder = unsafe extern "C" fn(*mut ISVCDecoder);

struct Api {
    _lib: Library,
    create_encoder: FnCreateEncoder,
    destroy_encoder: FnDestroyEncoder,
    create_decoder: FnCreateDecoder,
    destroy_decoder: FnDestroyDecoder,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "macos")]
    {
        out.push(PathBuf::from("libopenh264.dylib"));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                out.push(dir.join("libopenh264.dylib"));
            }
        }
        out.push(PathBuf::from("/usr/local/lib/libopenh264.dylib"));
        out.push(PathBuf::from("/opt/homebrew/lib/libopenh264.dylib"));
        out.push(PathBuf::from("/tmp/openh264-bin/libopenh264.dylib"));
    }
    #[cfg(not(target_os = "macos"))]
    {
        out.push(PathBuf::from("libopenh264.so.8"));
        out.push(PathBuf::from("/usr/local/lib/libopenh264.so.8"));
        out.push(PathBuf::from("/usr/lib/libopenh264.so.8"));
        out.push(PathBuf::from("libopenh264.so"));
        out.push(PathBuf::from("/usr/local/lib/libopenh264.so"));
    }
    out
}

fn load_api() -> Result<&'static Api, String> {
    let res = API.get_or_init(|| {
        let mut errs = Vec::new();
        for path in candidate_paths() {
            let lib = unsafe { Library::new(&path) };
            match lib {
                Ok(lib) => unsafe {
                    let create_encoder = *lib
                        .get::<FnCreateEncoder>(b"WelsCreateSVCEncoder\0")
                        .map_err(|e| format!("missing WelsCreateSVCEncoder: {e}"))?;
                    let destroy_encoder = *lib
                        .get::<FnDestroyEncoder>(b"WelsDestroySVCEncoder\0")
                        .map_err(|e| format!("missing WelsDestroySVCEncoder: {e}"))?;
                    let create_decoder = *lib
                        .get::<FnCreateDecoder>(b"WelsCreateDecoder\0")
                        .map_err(|e| format!("missing WelsCreateDecoder: {e}"))?;
                    let destroy_decoder = *lib
                        .get::<FnDestroyDecoder>(b"WelsDestroyDecoder\0")
                        .map_err(|e| format!("missing WelsDestroyDecoder: {e}"))?;
                    return Ok(Api {
                        _lib: lib,
                        create_encoder,
                        destroy_encoder,
                        create_decoder,
                        destroy_decoder,
                    });
                },
                Err(e) => errs.push(format!("{}: {e}", path.display())),
            }
        }
        Err(format!(
            "Unable to dlopen Cisco libopenh264 binary ({})",
            errs.join("; ")
        ))
    });
    match res {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

#[derive(Clone, Debug)]
pub struct YuvFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub pts: u64,
}

impl YuvFrame {
    pub fn black(width: usize, height: usize) -> Self {
        let cw = width / 2;
        let ch = height / 2;
        Self {
            width,
            height,
            y: vec![16u8; width * height],
            u: vec![128u8; cw * ch],
            v: vec![128u8; cw * ch],
            pts: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EncodeConfig {
    pub width: usize,
    pub height: usize,
    pub fps: f32,
    pub target_bitrate_bps: i32,
    pub max_bitrate_bps: i32,
    pub gop_frames: u32,
    pub min_qp: i32,
    pub max_qp: i32,
    pub high_complexity: bool,
}

#[derive(Clone, Debug)]
pub struct EncodedFrame {
    pub nalus: Vec<Vec<u8>>,
    pub is_keyframe: bool,
}

pub struct Encoder {
    api: &'static Api,
    ptr: *mut ISVCEncoder,
    width: usize,
    height: usize,
    fps: f32,
    frame_index: i64,
}

impl Encoder {
    pub fn new(cfg: &EncodeConfig) -> Result<Self, String> {
        if cfg.width == 0 || cfg.height == 0 || cfg.width % 2 != 0 || cfg.height % 2 != 0 {
            return Err(format!(
                "OpenH264 requires positive even dimensions, got {}x{}",
                cfg.width, cfg.height
            ));
        }
        let api = load_api()?;
        let mut raw: *mut ISVCEncoder = ptr::null_mut();
        let rc = unsafe { (api.create_encoder)(&mut raw) };
        if rc != 0 || raw.is_null() {
            return Err(format!("WelsCreateSVCEncoder failed: {rc}"));
        }

        let init_res = unsafe {
            let vtbl = &*(*raw).vtbl;
            let mut quiet = WELS_LOG_QUIET;
            (vtbl.set_option)(
                raw,
                ENCODER_OPTION_TRACE_LEVEL,
                &mut quiet as *mut c_int as *mut c_void,
            );

            let mut param: SEncParamExt = std::mem::zeroed();
            let rc_def = (vtbl.get_default_params)(raw, &mut param);
            if rc_def != 0 {
                return Err(format!("GetDefaultParams failed: {rc_def}"));
            }

            let level = if cfg.width > 1920 || cfg.height > 1080 {
                LEVEL_5_1
            } else {
                LEVEL_4_1
            };

            param.i_usage_type = USAGE_CAMERA_VIDEO_REAL_TIME;
            param.i_pic_width = cfg.width as c_int;
            param.i_pic_height = cfg.height as c_int;
            param.i_target_bitrate = cfg.target_bitrate_bps.max(100_000);
            param.i_max_bitrate = cfg.max_bitrate_bps.max(param.i_target_bitrate);
            param.i_rc_mode = RC_BITRATE_MODE;
            param.f_max_frame_rate = cfg.fps.max(1.0);
            param.i_temporal_layer_num = 1;
            param.i_spatial_layer_num = 1;
            param.i_complexity_mode = if cfg.high_complexity {
                COMPLEXITY_HIGH
            } else {
                COMPLEXITY_MEDIUM
            };
            param.ui_intra_period = cfg.gop_frames;
            param.i_num_ref_frame = 1;
            param.e_sps_pps_id_strategy = CONSTANT_ID;
            param.b_prefix_nal_adding_ctrl = false;
            param.b_enable_ssei = false;
            param.b_simulcast_avc = false;
            param.i_padding_flag = 0;
            param.i_entropy_coding_mode_flag = 1;
            param.b_enable_frame_skip = false;
            param.i_min_qp = cfg.min_qp.clamp(1, 51);
            param.i_max_qp = cfg.max_qp.clamp(param.i_min_qp, 51);
            param.ui_max_nal_size = 0;
            param.b_enable_long_term_reference = false;
            param.i_multiple_thread_idc = 1;
            param.b_use_load_balancing = false;
            param.i_loop_filter_disable_idc = 0;
            param.b_enable_denoise = false;
            param.b_enable_background_detection = false;
            param.b_enable_adaptive_quant = true;
            param.b_enable_frame_cropping_flag = true;
            param.b_enable_scene_change_detect = false;
            param.b_fix_rc_overshoot = true;

            let layer = &mut param.s_spatial_layers[0];
            layer.i_video_width = cfg.width as c_int;
            layer.i_video_height = cfg.height as c_int;
            layer.f_frame_rate = cfg.fps.max(1.0);
            layer.i_spatial_bitrate = param.i_target_bitrate;
            layer.i_max_spatial_bitrate = param.i_max_bitrate;
            layer.ui_profile_idc = PRO_HIGH;
            layer.ui_level_idc = level;
            layer.s_slice_argument.ui_slice_mode = SM_SINGLE_SLICE;
            layer.s_slice_argument.ui_slice_num = 0;
            layer.b_video_signal_type_present = true;
            layer.ui_video_format = VF_UNDEF;
            layer.b_full_range = false;
            layer.b_color_description_present = true;
            layer.ui_color_primaries = CP_BT709;
            layer.ui_transfer_characteristics = TRC_BT709;
            layer.ui_color_matrix = CM_BT709;
            layer.b_aspect_ratio_present = true;
            layer.e_aspect_ratio = ASP_1X1;

            let mut rc_init = (vtbl.initialize_ext)(raw, &param);
            if rc_init != 0 {
                // Retry with Main profile + auto level if a given resolution rejects High/4.1
                param.s_spatial_layers[0].ui_profile_idc = PRO_MAIN;
                param.s_spatial_layers[0].ui_level_idc = 0;
                rc_init = (vtbl.initialize_ext)(raw, &param);
            }
            if rc_init != 0 {
                // Retry with Baseline + CAVLC as clean OpenH264 spec fallback
                param.i_entropy_coding_mode_flag = 0;
                param.s_spatial_layers[0].ui_profile_idc = PRO_BASELINE;
                param.s_spatial_layers[0].ui_level_idc = 0;
                rc_init = (vtbl.initialize_ext)(raw, &param);
            }
            if rc_init != 0 {
                return Err(format!(
                    "OpenH264 InitializeExt failed ({rc_init}) for {}x{} @ {}fps",
                    cfg.width, cfg.height, cfg.fps
                ));
            }

            let mut fmt = VIDEO_FORMAT_I420;
            let rc_fmt = (vtbl.set_option)(
                raw,
                ENCODER_OPTION_DATAFORMAT,
                &mut fmt as *mut c_int as *mut c_void,
            );
            if rc_fmt != 0 {
                return Err(format!("OpenH264 SetOption(DATAFORMAT) failed: {rc_fmt}"));
            }
            Ok(())
        };

        if let Err(err) = init_res {
            unsafe { (api.destroy_encoder)(raw) };
            return Err(err);
        }

        Ok(Self {
            api,
            ptr: raw,
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
            frame_index: 0,
        })
    }

    pub fn encode_parameter_sets(&mut self) -> Result<Vec<Vec<u8>>, String> {
        unsafe {
            let vtbl = &*(*self.ptr).vtbl;
            let mut info: SFrameBSInfo = std::mem::zeroed();
            let rc = (vtbl.encode_parameter_sets)(self.ptr, &mut info);
            if rc != 0 {
                return Err(format!("OpenH264 EncodeParameterSets failed: {rc}"));
            }
            Ok(extract_nalus(&info))
        }
    }

    pub fn encode(&mut self, frame: &YuvFrame, force_idr: bool) -> Result<EncodedFrame, String> {
        if frame.width != self.width || frame.height != self.height {
            return Err(format!(
                "Encoder expected {}x{}, got {}x{}",
                self.width, self.height, frame.width, frame.height
            ));
        }
        unsafe {
            let vtbl = &*(*self.ptr).vtbl;
            if force_idr {
                let _ = (vtbl.force_intra_frame)(self.ptr, true, -1);
            }
            let ts_ms = ((self.frame_index as f64) * 1000.0 / (self.fps as f64)).round() as c_longlong;
            let pic = SSourcePicture {
                i_color_format: VIDEO_FORMAT_I420,
                i_stride: [
                    self.width as c_int,
                    (self.width / 2) as c_int,
                    (self.width / 2) as c_int,
                    0,
                ],
                p_data: [
                    frame.y.as_ptr() as *mut u8,
                    frame.u.as_ptr() as *mut u8,
                    frame.v.as_ptr() as *mut u8,
                    ptr::null_mut(),
                ],
                i_pic_width: self.width as c_int,
                i_pic_height: self.height as c_int,
                ui_time_stamp: ts_ms,
                b_psnr_y: false,
                b_psnr_u: false,
                b_psnr_v: false,
            };
            let mut info: SFrameBSInfo = std::mem::zeroed();
            let rc = (vtbl.encode_frame)(self.ptr, &pic, &mut info);
            if rc != 0 {
                return Err(format!("OpenH264 EncodeFrame failed: {rc}"));
            }
            self.frame_index += 1;
            if info.e_frame_type == VIDEO_FRAME_TYPE_SKIP {
                return Err("OpenH264 skipped a frame despite bEnableFrameSkip=false".into());
            }
            let nalus = extract_nalus(&info);
            let is_keyframe = info.e_frame_type == VIDEO_FRAME_TYPE_IDR
                || info.e_frame_type == VIDEO_FRAME_TYPE_I
                || nalus.iter().any(|n| !n.is_empty() && (n[0] & 0x1F) == 5);
            Ok(EncodedFrame { nalus, is_keyframe })
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let vtbl = &*(*self.ptr).vtbl;
                let _ = (vtbl.uninitialize)(self.ptr);
                (self.api.destroy_encoder)(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

unsafe fn extract_nalus(info: &SFrameBSInfo) -> Vec<Vec<u8>> {
    let mut nalus = Vec::new();
    let layer_count = (info.i_layer_num as usize).min(MAX_LAYER_NUM_OF_FRAME);
    for l in 0..layer_count {
        let layer = &info.s_layer_info[l];
        if layer.p_bs_buf.is_null() || layer.p_nal_length_in_byte.is_null() || layer.i_nal_count <= 0 {
            continue;
        }
        let nal_count = layer.i_nal_count as usize;
        let lengths = unsafe { std::slice::from_raw_parts(layer.p_nal_length_in_byte, nal_count) };
        let mut offset = 0usize;
        for &len_i32 in lengths {
            if len_i32 <= 0 {
                continue;
            }
            let len = len_i32 as usize;
            let raw = unsafe { std::slice::from_raw_parts(layer.p_bs_buf.add(offset), len) };
            offset += len;
            let stripped = strip_start_code(raw);
            if !stripped.is_empty() {
                nalus.push(stripped.to_vec());
            }
        }
    }
    nalus
}

pub fn strip_start_code(nal: &[u8]) -> &[u8] {
    if nal.len() >= 4 && nal[0] == 0 && nal[1] == 0 && nal[2] == 0 && nal[3] == 1 {
        &nal[4..]
    } else if nal.len() >= 3 && nal[0] == 0 && nal[1] == 0 && nal[2] == 1 {
        &nal[3..]
    } else {
        nal
    }
}

pub struct Decoder {
    api: &'static Api,
    ptr: *mut ISVCDecoder,
}

impl Decoder {
    pub fn new() -> Result<Self, String> {
        let api = load_api()?;
        let mut raw: *mut ISVCDecoder = ptr::null_mut();
        let rc = unsafe { (api.create_decoder)(&mut raw) };
        if rc != 0 || raw.is_null() {
            return Err(format!("WelsCreateDecoder failed: {rc}"));
        }

        let init_res = unsafe {
            let vtbl = &*(*raw).vtbl;
            let mut quiet = WELS_LOG_QUIET;
            (vtbl.set_option)(
                raw,
                DECODER_OPTION_TRACE_LEVEL,
                &mut quiet as *mut c_int as *mut c_void,
            );

            let param = SDecodingParam {
                p_file_name_restructed: ptr::null_mut(),
                ui_cpu_load: 0,
                ui_target_dq_layer: 0,
                e_ec_active_idc: ERROR_CON_SLICE_COPY,
                b_parse_only: false,
                s_video_property: SVideoProperty {
                    size: std::mem::size_of::<SVideoProperty>() as c_uint,
                    e_video_bs_type: VIDEO_BITSTREAM_AVC,
                },
            };
            let rc_init = (vtbl.initialize)(raw, &param);
            if rc_init != 0 {
                return Err(format!("OpenH264 Decoder Initialize failed: {rc_init}"));
            }
            Ok(())
        };

        if let Err(err) = init_res {
            unsafe { (api.destroy_decoder)(raw) };
            return Err(err);
        }

        Ok(Self { api, ptr: raw })
    }

    pub fn decode_annexb(&mut self, annexb: &[u8], pts: u64) -> Result<Option<YuvFrame>, String> {
        if annexb.is_empty() {
            return Ok(None);
        }
        unsafe {
            let vtbl = &*(*self.ptr).vtbl;
            let mut dst: [*mut u8; 3] = [ptr::null_mut(); 3];
            let mut info: SBufferInfo = std::mem::zeroed();
            info.ui_in_bs_time_stamp = pts;
            let _state = (vtbl.decode_frame_no_delay)(
                self.ptr,
                annexb.as_ptr(),
                annexb.len() as c_int,
                dst.as_mut_ptr(),
                &mut info,
            );
            Ok(copy_decoded_frame(&dst, &info))
        }
    }

    pub fn flush(&mut self) -> Vec<YuvFrame> {
        let mut out = Vec::new();
        unsafe {
            let vtbl = &*(*self.ptr).vtbl;
            let mut remaining: c_int = 0;
            let _ = (vtbl.get_option)(
                self.ptr,
                DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER,
                &mut remaining as *mut c_int as *mut c_void,
            );
            let max_iters = (remaining.clamp(0, 32) as usize) + 8;
            for _ in 0..max_iters {
                let mut dst: [*mut u8; 3] = [ptr::null_mut(); 3];
                let mut info: SBufferInfo = std::mem::zeroed();
                let _ = (vtbl.flush_frame)(self.ptr, dst.as_mut_ptr(), &mut info);
                if let Some(frame) = copy_decoded_frame(&dst, &info) {
                    out.push(frame);
                } else {
                    break;
                }
            }
        }
        out
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let vtbl = &*(*self.ptr).vtbl;
                let _ = (vtbl.uninitialize)(self.ptr);
                (self.api.destroy_decoder)(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

unsafe fn copy_decoded_frame(dst: &[*mut u8; 3], info: &SBufferInfo) -> Option<YuvFrame> {
    if info.i_buffer_status != 1 {
        return None;
    }
    let y_ptr = if !dst[0].is_null() { dst[0] } else { info.p_dst[0] };
    let u_ptr = if !dst[1].is_null() { dst[1] } else { info.p_dst[1] };
    let v_ptr = if !dst[2].is_null() { dst[2] } else { info.p_dst[2] };
    if y_ptr.is_null() || u_ptr.is_null() || v_ptr.is_null() {
        return None;
    }
    let width = info.usr_data.i_width as usize;
    let height = info.usr_data.i_height as usize;
    let stride_y = info.usr_data.i_stride[0] as usize;
    let stride_uv = info.usr_data.i_stride[1] as usize;
    if width == 0 || height == 0 || stride_y < width || stride_uv < width / 2 {
        return None;
    }
    let cw = width / 2;
    let ch = height / 2;

    let mut y = vec![0u8; width * height];
    unsafe {
        for row in 0..height {
            ptr::copy_nonoverlapping(y_ptr.add(row * stride_y), y.as_mut_ptr().add(row * width), width);
        }
    }
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    unsafe {
        for row in 0..ch {
            ptr::copy_nonoverlapping(u_ptr.add(row * stride_uv), u.as_mut_ptr().add(row * cw), cw);
            ptr::copy_nonoverlapping(v_ptr.add(row * stride_uv), v.as_mut_ptr().add(row * cw), cw);
        }
    }

    Some(YuvFrame {
        width,
        height,
        y,
        u,
        v,
        pts: info.ui_out_yuv_time_stamp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn openh264_v260_abi_layout_matches_c_headers() {
        assert_eq!(size_of::<SSliceArgument>(), 152);
        assert_eq!(size_of::<SSpatialLayerConfig>(), 200);
        assert_eq!(offset_of!(SSpatialLayerConfig, b_video_signal_type_present), 184);
        assert_eq!(offset_of!(SSpatialLayerConfig, b_aspect_ratio_present), 191);
        assert_eq!(offset_of!(SSpatialLayerConfig, e_aspect_ratio), 192);
        assert_eq!(offset_of!(SSpatialLayerConfig, s_aspect_ratio_ext_width), 196);
        assert_eq!(size_of::<SEncParamExt>(), 924);
        assert_eq!(offset_of!(SEncParamExt, s_spatial_layers), 32);
        assert_eq!(offset_of!(SEncParamExt, i_complexity_mode), 832);
        assert_eq!(offset_of!(SEncParamExt, i_multiple_thread_idc), 892);
        assert_eq!(offset_of!(SEncParamExt, b_use_load_balancing), 894);
        assert_eq!(offset_of!(SEncParamExt, i_loop_filter_disable_idc), 896);
        assert_eq!(offset_of!(SEncParamExt, b_psnr_v), 922);
        assert_eq!(size_of::<SDecodingParam>(), 32);
        assert_eq!(offset_of!(SDecodingParam, b_parse_only), 20);
        assert_eq!(offset_of!(SDecodingParam, s_video_property), 24);
        assert_eq!(size_of::<SLayerBSInfo>(), 56);
        assert_eq!(offset_of!(SLayerBSInfo, e_frame_type), 4);
        assert_eq!(offset_of!(SLayerBSInfo, i_sub_seq_id), 12);
        assert_eq!(offset_of!(SLayerBSInfo, p_nal_length_in_byte), 24);
        assert_eq!(offset_of!(SLayerBSInfo, p_bs_buf), 32);
        assert_eq!(offset_of!(SLayerBSInfo, r_psnr), 40);
        assert_eq!(size_of::<SFrameBSInfo>(), 7192);
        assert_eq!(offset_of!(SFrameBSInfo, e_frame_type), 7176);
        assert_eq!(offset_of!(SFrameBSInfo, ui_time_stamp), 7184);
        assert_eq!(size_of::<SSourcePicture>(), 80);
        assert_eq!(offset_of!(SSourcePicture, p_data), 24);
        assert_eq!(offset_of!(SSourcePicture, ui_time_stamp), 64);
        assert_eq!(size_of::<SBufferInfo>(), 72);
        assert_eq!(offset_of!(SBufferInfo, ui_in_bs_time_stamp), 8);
        assert_eq!(offset_of!(SBufferInfo, usr_data), 24);
        assert_eq!(offset_of!(SBufferInfo, p_dst), 48);
    }
}
