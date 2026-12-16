//! Every frame interpolation and optical flow shader permutation must get through naga's SPIR-V
//! frontend and validator: that is the path a device without `PASSTHROUGH_SHADERS` takes. No GPU needed.

use wgpu_ffx_shaders_spv::{frameinterpolation as fi, opticalflow as of};

fn check(name: &str, spirv: &[u8]) -> Result<(), String> {
    let words: &[u32] = bytemuck::cast_slice(spirv);
    let module = naga::front::spv::parse_u8_slice(bytemuck::cast_slice(words), &naga::front::spv::Options::default())
        .map_err(|e| format!("{name}: parse: {e:?}"))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("{name}: validate: {}", e.emit_to_string("")))?;
    Ok(())
}

#[test]
fn naga_accepts_frame_interpolation_shaders() {
    let mut errors = Vec::new();
    for inverted in [fi::FrameinterpolationOptionInvertedDepth::Off, fi::FrameinterpolationOptionInvertedDepth::On] {
        for low_res in [fi::FrameinterpolationOptionLowResMotionVectors::Off, fi::FrameinterpolationOptionLowResMotionVectors::On] {
            for unorm8 in [fi::FrameinterpolationOptionOutputUnorm8::Off, fi::FrameinterpolationOptionOutputUnorm8::On] {
                let s = fi::choose_shaders(inverted, low_res, unorm8, fi::Half::Off, fi::Wave64::Off);
                for (name, spirv) in [
                    ("reconstruct_and_dilate", s.frameinterpolation_reconstruct_and_dilate),
                    ("setup", s.frameinterpolation_setup),
                    ("reconstruct_previous_depth", s.frameinterpolation_reconstruct_previous_depth),
                    ("game_motion_vector_field", s.frameinterpolation_game_motion_vector_field),
                    ("game_vector_field_inpainting_pyramid", s.frameinterpolation_compute_game_vector_field_inpainting_pyramid),
                    ("optical_flow_vector_field", s.frameinterpolation_optical_flow_vector_field),
                    ("disocclusion_mask", s.frameinterpolation_disocclusion_mask),
                    ("interpolation", s.frameinterpolation),
                    ("inpainting_pyramid", s.frameinterpolation_compute_inpainting_pyramid),
                    ("inpainting", s.frameinterpolation_inpainting),
                ] {
                    if let Err(e) = check(name, spirv) {
                        errors.push(e);
                    }
                }
            }
        }
    }
    let s = of::choose_shaders(of::Half::Off, of::Wave64::Off);
    for (name, spirv) in [
        ("prepare_luma", s.prepare_luma),
        ("luminance_pyramid", s.compute_luminance_pyramid),
        ("scd_histogram", s.generate_scd_histogram),
        ("scd_divergence", s.compute_scd_divergence),
        ("search", s.compute_optical_flow_advanced_pass_v5),
        ("filter", s.filter_optical_flow_pass_v5),
        ("scale", s.scale_optical_flow_advanced_pass_v5),
    ] {
        if let Err(e) = check(name, spirv) {
            errors.push(e);
        }
    }
    errors.dedup();
    assert!(errors.is_empty(), "{}", errors.join("\n\n"));
}

/// `NAGA_CHECK_SPV=a.spv:b.spv cargo test --test frame_interpolation_naga check_files` checks loose
/// SPIR-V files (handy while editing the GLSL).
#[test]
fn check_files() {
    let Ok(paths) = std::env::var("NAGA_CHECK_SPV") else { return };
    let mut errors = Vec::new();
    for path in paths.split(':') {
        let bytes = std::fs::read(path).unwrap();
        if let Err(e) = check(path, &bytes) {
            errors.push(e);
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n\n"));
}
