//! Validation for FSR dispatch parameters.
//!
//! All checks are run before any GPU work is recorded, so a validation
//! failure will never leave the command encoder in a partially-recorded state.

use crate::{FsrContextFlags, FsrDispatchInfo};

/// Errors that can occur during FSR dispatch validation.
#[derive(Debug, thiserror::Error)]
pub enum FsrDispatchError {
    #[error("Exposure resource provided, but AUTO_EXPOSURE flag is set")]
    ExposureWithAutoExposureFlag,

    #[error("Jitter offset [{x}, {y}] is outside the expected range [-1.0, 1.0]")]
    JitterOffsetOutOfRange { x: f32, y: f32 },

    #[error("Motion vector scale [{x}, {y}] is greater than max size [{max_width}, {max_height}]")]
    MotionVectorScaleTooLarge {
        x: f32,
        y: f32,
        max_width: u32,
        max_height: u32,
    },

    #[error("Motion vector scale contains zero value: [{x}, {y}]")]
    MotionVectorScaleZero { x: f32, y: f32 },

    #[error(
        "Render size [{width}, {height}] is greater than context max render size [{max_width}, {max_height}]"
    )]
    RenderSizeTooLarge {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
    },

    #[error("Render size contains zero dimension: [{width}, {height}]")]
    RenderSizeZero { width: u32, height: u32 },

    #[error(
        "Upscale size [{width}, {height}] is greater than context max upscale size [{max_width}, {max_height}]"
    )]
    UpscaleSizeTooLarge {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
    },

    #[error("Upscale size contains zero dimension: [{width}, {height}]")]
    UpscaleSizeZero { width: u32, height: u32 },

    #[error("Sharpness {0} is outside the expected range [0.0, 1.0]")]
    SharpnessOutOfRange(f32),

    #[error(
        "Frame time delta {0}ms is less than 1.0ms - this value should be milliseconds (~16.6ms for 60fps)"
    )]
    FrameTimeDeltaTooLow(f32),

    #[error("Pre-exposure {0} must be greater than 0.0")]
    PreExposureNotPositive(f32),

    #[error(
        "DEPTH_INVERTED flag is set, but camera near ({camera_near}) is less than camera far ({camera_far})"
    )]
    InvertedDepthNearLessThanFar { camera_near: f32, camera_far: f32 },

    #[error(
        "DEPTH_INVERTED and DEPTH_INFINITE flags are set, but camera near is {camera_near} (expected f32::MAX)"
    )]
    InvertedInfiniteDepthNearNotMax { camera_near: f32 },

    #[error(
        "DEPTH_INVERTED flag is set, but camera far ({camera_far}) is very low (< 0.075), which may cause depth separation artifacts"
    )]
    InvertedDepthFarTooLow { camera_far: f32 },

    #[error(
        "Camera near ({camera_near}) is greater than camera far ({camera_far}) in non-inverted depth context"
    )]
    NormalDepthNearGreaterThanFar { camera_near: f32, camera_far: f32 },

    #[error("DEPTH_INFINITE flag is set, but camera far is {camera_far} (expected f32::MAX)")]
    InfiniteDepthFarNotMax { camera_far: f32 },

    #[error(
        "Camera near ({camera_near}) is very low (< 0.075), which may cause depth separation artifacts"
    )]
    CameraNearTooLow { camera_near: f32 },

    #[error("Camera vertical FOV angle must be greater than 0.0, got {0}")]
    CameraFovTooLow(f32),

    #[error(
        "Camera vertical FOV angle is {0} radians, which is greater than 180 degrees (π radians)"
    )]
    CameraFovTooHigh(f32),
}

/// Validate dispatch parameters for correctness.
///
/// This performs comprehensive validation of all dispatch parameters to ensure they are
/// within expected ranges and consistent with the context configuration.
pub fn check_dispatch(
    info: &FsrDispatchInfo,
    flags: FsrContextFlags,
    max_render_size: [u32; 2],
    max_upscale_size: [u32; 2],
) -> Result<(), FsrDispatchError> {
    // Check exposure configuration
    if info.exposure.is_some() && flags.contains(FsrContextFlags::AUTO_EXPOSURE) {
        return Err(FsrDispatchError::ExposureWithAutoExposureFlag);
    }

    // Check jitter offset range
    if info.jitter_offset[0].abs() > 1.0 || info.jitter_offset[1].abs() > 1.0 {
        return Err(FsrDispatchError::JitterOffsetOutOfRange {
            x: info.jitter_offset[0],
            y: info.jitter_offset[1],
        });
    }

    // Check motion vector scale — display-res MVs are scaled against upscale size
    let mv_max_size = if flags.contains(FsrContextFlags::DISPLAY_RESOLUTION_MOTION_VECTORS) {
        max_upscale_size
    } else {
        max_render_size
    };
    if info.motion_vector_scale[0] > mv_max_size[0] as f32
        || info.motion_vector_scale[1] > mv_max_size[1] as f32
    {
        return Err(FsrDispatchError::MotionVectorScaleTooLarge {
            x: info.motion_vector_scale[0],
            y: info.motion_vector_scale[1],
            max_width: mv_max_size[0],
            max_height: mv_max_size[1],
        });
    }
    if info.motion_vector_scale[0] == 0.0 || info.motion_vector_scale[1] == 0.0 {
        return Err(FsrDispatchError::MotionVectorScaleZero {
            x: info.motion_vector_scale[0],
            y: info.motion_vector_scale[1],
        });
    }

    // Check render size
    if info.render_size[0] > max_render_size[0] || info.render_size[1] > max_render_size[1] {
        return Err(FsrDispatchError::RenderSizeTooLarge {
            width: info.render_size[0],
            height: info.render_size[1],
            max_width: max_render_size[0],
            max_height: max_render_size[1],
        });
    }
    if info.render_size[0] == 0 || info.render_size[1] == 0 {
        return Err(FsrDispatchError::RenderSizeZero {
            width: info.render_size[0],
            height: info.render_size[1],
        });
    }

    // Check upscale size
    if info.upscale_size[0] > max_upscale_size[0] || info.upscale_size[1] > max_upscale_size[1] {
        return Err(FsrDispatchError::UpscaleSizeTooLarge {
            width: info.upscale_size[0],
            height: info.upscale_size[1],
            max_width: max_upscale_size[0],
            max_height: max_upscale_size[1],
        });
    }
    if info.upscale_size[0] == 0 || info.upscale_size[1] == 0 {
        return Err(FsrDispatchError::UpscaleSizeZero {
            width: info.upscale_size[0],
            height: info.upscale_size[1],
        });
    }

    // Check sharpness range
    if info.sharpness < 0.0 || info.sharpness > 1.0 {
        return Err(FsrDispatchError::SharpnessOutOfRange(info.sharpness));
    }

    // Check frame time delta
    if info.frame_time_delta < 1.0 {
        return Err(FsrDispatchError::FrameTimeDeltaTooLow(
            info.frame_time_delta,
        ));
    }

    // Check pre-exposure
    if info.pre_exposure <= 0.0 {
        return Err(FsrDispatchError::PreExposureNotPositive(info.pre_exposure));
    }

    // Check depth configuration
    let infinite_depth = flags.contains(FsrContextFlags::DEPTH_INFINITE);
    let inverted_depth = flags.contains(FsrContextFlags::DEPTH_INVERTED);

    if inverted_depth {
        if info.camera_near < info.camera_far {
            return Err(FsrDispatchError::InvertedDepthNearLessThanFar {
                camera_near: info.camera_near,
                camera_far: info.camera_far,
            });
        }
        if infinite_depth && (info.camera_near != f32::MAX && info.camera_near != f32::INFINITY) {
            return Err(FsrDispatchError::InvertedInfiniteDepthNearNotMax {
                camera_near: info.camera_near,
            });
        }
        if info.camera_far < 0.075 {
            return Err(FsrDispatchError::InvertedDepthFarTooLow {
                camera_far: info.camera_far,
            });
        }
    } else {
        if info.camera_near > info.camera_far {
            return Err(FsrDispatchError::NormalDepthNearGreaterThanFar {
                camera_near: info.camera_near,
                camera_far: info.camera_far,
            });
        }
        if infinite_depth && (info.camera_far != f32::MAX && info.camera_far != f32::INFINITY) {
            return Err(FsrDispatchError::InfiniteDepthFarNotMax {
                camera_far: info.camera_far,
            });
        }
        if info.camera_near < 0.075 {
            return Err(FsrDispatchError::CameraNearTooLow {
                camera_near: info.camera_near,
            });
        }
    }

    // Check camera FOV
    if info.camera_fov_y <= 0.0 {
        return Err(FsrDispatchError::CameraFovTooLow(info.camera_fov_y));
    }
    if info.camera_fov_y > std::f32::consts::PI {
        return Err(FsrDispatchError::CameraFovTooHigh(info.camera_fov_y));
    }

    Ok(())
}

// --- Frame interpolation -------------------------------------------------------------------------

/// Errors from [`crate::FiContext::new`].
#[derive(Debug, thiserror::Error)]
pub enum FiContextError {
    #[error("{what} size contains zero dimension: [{width}, {height}]")]
    SizeZero { what: &'static str, width: u32, height: u32 },

    #[error(
        "The optical flow field of a [{display_width}, {display_height}] display ([{flow_width}, {flow_height}] blocks) does not fit the max render size [{max_width}, {max_height}]; frame interpolation stores both fields at render size"
    )]
    OpticalFlowLargerThanRenderSize {
        display_width: u32,
        display_height: u32,
        flow_width: u32,
        flow_height: u32,
        max_width: u32,
        max_height: u32,
    },

    #[error("Output format {0:?} is not supported (use Rgba16Float or Rgba8Unorm)")]
    UnsupportedOutputFormat(wgpu::TextureFormat),

    #[error("Backbuffer format {0:?} is not a filterable color format")]
    UnsupportedBackbufferFormat(wgpu::TextureFormat),

    #[error("The device lacks TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES, which the R8Uint/Rg8Unorm/Rg16Sint/Rg16Float storage textures need")]
    MissingAdapterSpecificFormatFeatures,

    #[error("The device has neither PASSTHROUGH_SHADERS nor MEMORY_DECORATION_COHERENT; naga needs the latter for the shaders' `coherent` resources")]
    MissingCoherentMemory,
}

/// Errors from [`crate::FiContext::prepare`] and [`crate::FiContext::dispatch`].
#[derive(Debug, thiserror::Error)]
pub enum FiDispatchError {
    #[error("Render size contains zero dimension: [{width}, {height}]")]
    RenderSizeZero { width: u32, height: u32 },

    #[error(
        "Render size [{width}, {height}] is greater than context max render size [{max_width}, {max_height}]"
    )]
    RenderSizeTooLarge {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
    },

    #[error("{what} is [{width}, {height}], smaller than the required [{min_width}, {min_height}]")]
    TextureTooSmall {
        what: &'static str,
        width: u32,
        height: u32,
        min_width: u32,
        min_height: u32,
    },

    #[error("{what} is [{width}, {height}], but the context's display size is [{display_width}, {display_height}]")]
    DisplaySizeMismatch {
        what: &'static str,
        width: u32,
        height: u32,
        display_width: u32,
        display_height: u32,
    },

    #[error("{what} has format {actual:?}, but the context expects {expected:?}")]
    FormatMismatch {
        what: &'static str,
        actual: wgpu::TextureFormat,
        expected: wgpu::TextureFormat,
    },

    #[error("{what} lacks usage {missing:?}")]
    MissingUsage {
        what: &'static str,
        missing: wgpu::TextureUsages,
    },

    #[error("Motion vector scale contains zero value: [{x}, {y}]")]
    MotionVectorScaleZero { x: f32, y: f32 },

    #[error("Jitter offset [{x}, {y}] is outside the expected range [-1.0, 1.0]")]
    JitterOffsetOutOfRange { x: f32, y: f32 },

    #[error("Camera near ({camera_near}) and far ({camera_far}) must be positive and not NaN")]
    CameraPlanesInvalid { camera_near: f32, camera_far: f32 },

    #[error("Camera FOV {0} is outside (0, PI)")]
    CameraFovOutOfRange(f32),

    #[error("Frame time delta {0} ms is negative or not finite")]
    FrameTimeDeltaInvalid(f32),

    #[error("Interpolation rect {rect:?} does not fit the display [{display_width}, {display_height}]")]
    InterpolationRectOutOfBounds {
        rect: [u32; 4],
        display_width: u32,
        display_height: u32,
    },
}

pub(crate) fn check_fi_context(info: &crate::FiContextInfo) -> Result<(), FiContextError> {
    for (what, [width, height]) in [("Max render", info.max_render_size), ("Display", info.display_size)] {
        if width == 0 || height == 0 {
            return Err(FiContextError::SizeZero { what, width, height });
        }
    }
    let [flow_width, flow_height] = crate::optical_flow::flow_vector_size(info.display_size);
    if flow_width > info.max_render_size[0] || flow_height > info.max_render_size[1] {
        return Err(FiContextError::OpticalFlowLargerThanRenderSize {
            display_width: info.display_size[0],
            display_height: info.display_size[1],
            flow_width,
            flow_height,
            max_width: info.max_render_size[0],
            max_height: info.max_render_size[1],
        });
    }
    if !matches!(
        info.output_format,
        wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba8Unorm
    ) {
        return Err(FiContextError::UnsupportedOutputFormat(info.output_format));
    }
    let filterable = matches!(
        info.backbuffer_format.sample_type(None, Some(info.device.features())),
        Some(wgpu::TextureSampleType::Float { filterable: true })
    );
    if !filterable {
        return Err(FiContextError::UnsupportedBackbufferFormat(info.backbuffer_format));
    }
    if !info
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    {
        return Err(FiContextError::MissingAdapterSpecificFormatFeatures);
    }
    if !info
        .device
        .features()
        .intersects(wgpu::Features::PASSTHROUGH_SHADERS | wgpu::Features::MEMORY_DECORATION_COHERENT)
    {
        return Err(FiContextError::MissingCoherentMemory);
    }
    Ok(())
}

fn check_render_size(render_size: [u32; 2], max_render_size: [u32; 2]) -> Result<(), FiDispatchError> {
    let [width, height] = render_size;
    if width == 0 || height == 0 {
        return Err(FiDispatchError::RenderSizeZero { width, height });
    }
    if width > max_render_size[0] || height > max_render_size[1] {
        return Err(FiDispatchError::RenderSizeTooLarge {
            width,
            height,
            max_width: max_render_size[0],
            max_height: max_render_size[1],
        });
    }
    Ok(())
}

fn check_camera(camera_near: f32, camera_far: f32, camera_fov_y: f32, frame_time_delta: f32) -> Result<(), FiDispatchError> {
    if !(camera_near > 0.0 && camera_far > 0.0) {
        return Err(FiDispatchError::CameraPlanesInvalid { camera_near, camera_far });
    }
    if !(camera_fov_y > 0.0 && camera_fov_y < std::f32::consts::PI) {
        return Err(FiDispatchError::CameraFovOutOfRange(camera_fov_y));
    }
    if !(frame_time_delta >= 0.0 && frame_time_delta.is_finite()) {
        return Err(FiDispatchError::FrameTimeDeltaInvalid(frame_time_delta));
    }
    Ok(())
}

fn check_usage(what: &'static str, texture: &wgpu::Texture, needed: wgpu::TextureUsages) -> Result<(), FiDispatchError> {
    let missing = needed - texture.usage();
    if !missing.is_empty() {
        return Err(FiDispatchError::MissingUsage { what, missing });
    }
    Ok(())
}

fn check_at_least(what: &'static str, texture: &wgpu::Texture, min: [u32; 2]) -> Result<(), FiDispatchError> {
    if texture.width() < min[0] || texture.height() < min[1] {
        return Err(FiDispatchError::TextureTooSmall {
            what,
            width: texture.width(),
            height: texture.height(),
            min_width: min[0],
            min_height: min[1],
        });
    }
    Ok(())
}

fn check_display_texture(
    what: &'static str,
    texture: &wgpu::Texture,
    display_size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Result<(), FiDispatchError> {
    if [texture.width(), texture.height()] != display_size {
        return Err(FiDispatchError::DisplaySizeMismatch {
            what,
            width: texture.width(),
            height: texture.height(),
            display_width: display_size[0],
            display_height: display_size[1],
        });
    }
    if texture.format() != format {
        return Err(FiDispatchError::FormatMismatch {
            what,
            actual: texture.format(),
            expected: format,
        });
    }
    check_usage(what, texture, usage)
}

pub(crate) fn check_fi_prepare(
    info: &crate::FiPrepareInfo,
    flags: crate::FiContextFlags,
    max_render_size: [u32; 2],
    display_size: [u32; 2],
) -> Result<(), FiDispatchError> {
    check_render_size(info.render_size, max_render_size)?;
    check_camera(info.camera_near, info.camera_far, info.camera_fov_y, info.frame_time_delta)?;
    if info.motion_vector_scale[0] == 0.0 || info.motion_vector_scale[1] == 0.0 {
        return Err(FiDispatchError::MotionVectorScaleZero {
            x: info.motion_vector_scale[0],
            y: info.motion_vector_scale[1],
        });
    }
    if info.jitter_offset[0].abs() > 1.0 || info.jitter_offset[1].abs() > 1.0 {
        return Err(FiDispatchError::JitterOffsetOutOfRange {
            x: info.jitter_offset[0],
            y: info.jitter_offset[1],
        });
    }
    check_at_least("Depth", &info.depth, info.render_size)?;
    check_usage("Depth", &info.depth, wgpu::TextureUsages::TEXTURE_BINDING)?;
    let mv_size = if flags.contains(crate::FiContextFlags::DISPLAY_RESOLUTION_MOTION_VECTORS) {
        display_size
    } else {
        info.render_size
    };
    check_at_least("Motion vectors", &info.motion_vectors, mv_size)?;
    check_usage("Motion vectors", &info.motion_vectors, wgpu::TextureUsages::TEXTURE_BINDING)?;
    Ok(())
}

pub(crate) fn check_fi_dispatch(
    info: &crate::FiDispatchInfo,
    _flags: crate::FiContextFlags,
    max_render_size: [u32; 2],
    display_size: [u32; 2],
    backbuffer_format: wgpu::TextureFormat,
    output_format: wgpu::TextureFormat,
) -> Result<(), FiDispatchError> {
    check_render_size(info.render_size, max_render_size)?;
    check_camera(info.camera_near, info.camera_far, info.camera_fov_y, info.frame_time_delta)?;
    check_display_texture(
        "Current backbuffer",
        &info.current_backbuffer,
        display_size,
        backbuffer_format,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
    )?;
    check_display_texture(
        "Output",
        &info.output,
        display_size,
        output_format,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    )?;
    if let Some(rect) = info.interpolation_rect {
        let [left, top, width, height] = rect;
        if width == 0
            || height == 0
            || left as u64 + width as u64 > display_size[0] as u64
            || top as u64 + height as u64 > display_size[1] as u64
        {
            return Err(FiDispatchError::InterpolationRectOutOfBounds {
                rect,
                display_width: display_size[0],
                display_height: display_size[1],
            });
        }
    }
    Ok(())
}
