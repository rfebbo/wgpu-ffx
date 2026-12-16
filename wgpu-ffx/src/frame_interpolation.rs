// This file is part of the FidelityFX SDK.
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! FidelityFX frame interpolation (FSR 3.1), ported from `ffx_frameinterpolation.cpp` and wired to the
//! optical flow the way `ffx_fsr3.cpp` wires them.
//!
//! # Usage
//!
//! 1. Create a [`FiContext`] with [`FiContextInfo`]: pipelines and every internal resource are made
//!    here, sized for `max_render_size` and `display_size`.
//! 2. Each rendered frame, after depth and motion vectors exist, call [`FiContext::prepare`] with a
//!    [`FiPrepareInfo`]. It dilates depth and motion vectors and reconstructs the previous frame's
//!    depth (FSR 3's `ffxFrameInterpolationPrepare`). This is independent of any upscaler.
//! 3. When that frame's final image (the "backbuffer", display resolution) is ready, call
//!    [`FiContext::dispatch`] with a [`FiDispatchInfo`]. It runs the optical flow between the previous
//!    backbuffer (kept internally) and this one, then the interpolation passes, and writes the frame
//!    halfway between the previous backbuffer and this one into [`FiDispatchInfo::output`]. Present
//!    it before the current backbuffer.
//!
//! Both steps only record into the caller's `wgpu::CommandEncoder`. As in FSR 3.1, the output is a
//! copy of the current backbuffer on the first dispatch after creation or a reset, and on every
//! dispatch while the optical flow's scene change detector has flagged a cut within the last four
//! frames (a cut the caller did not declare). Otherwise it is interpolated from the second dispatch on.

use std::mem;

use bytemuck::{Pod, Zeroable};

use crate::{
    fi_pass::{FiPass, Slot, UniformSlots, mip_view, storage_buffer, texture_2d},
    optical_flow::{self, OpticalFlow},
    validation::{FiContextError, FiDispatchError},
};

bitflags::bitflags! {
    /// Creation options for a [`FiContext`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct FiContextFlags: u32 {
        /// Depth is reversed: 1 at the near plane, 0 at the far plane.
        const DEPTH_INVERTED = 1 << 0;
        /// The projection has an infinite far plane.
        const DEPTH_INFINITE = 1 << 1;
        /// The backbuffers hold HDR values. FSR 3.1 accepts this flag but neither its host code nor
        /// its shaders read it; HDR is handled through [`FiDispatchInfo::transfer_function`] and
        /// [`FiDispatchInfo::min_max_luminance`]. Kept for parity.
        const HIGH_DYNAMIC_RANGE = 1 << 2;
        /// Motion vectors are at display resolution instead of render resolution.
        const DISPLAY_RESOLUTION_MOTION_VECTORS = 1 << 3;
    }
}

/// How the backbuffer's values encode color (`FfxBackbufferTransferFunction`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum FiTransferFunction {
    /// sRGB-encoded or linear SDR values in [0, 1].
    #[default]
    Srgb = 0,
    /// HDR10: PQ-encoded Rec. 2020.
    Pq = 1,
    /// scRGB: linear Rec. 709 where 1.0 is 80 nits.
    ScRgb = 2,
}

/// Creation parameters of a [`FiContext`].
#[derive(Debug, Clone)]
pub struct FiContextInfo {
    /// The device. It must have [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`]: the
    /// passes use `R8Uint`, `Rg8Unorm`, `Rg16Sint` and `Rg16Float` storage textures.
    pub device: wgpu::Device,
    pub flags: FiContextFlags,
    /// The largest render size [`FiPrepareInfo::render_size`] will take.
    pub max_render_size: [u32; 2],
    /// The size of the backbuffers and of the interpolated output.
    pub display_size: [u32; 2],
    /// The format of [`FiDispatchInfo::current_backbuffer`] (a filterable float format).
    pub backbuffer_format: wgpu::TextureFormat,
    /// The format of [`FiDispatchInfo::output`]: [`wgpu::TextureFormat::Rgba16Float`] or
    /// [`wgpu::TextureFormat::Rgba8Unorm`] (storage textures cannot be sRGB; copy or blit from there).
    pub output_format: wgpu::TextureFormat,
}

/// Inputs of [`FiContext::prepare`] (`FfxFrameInterpolationPrepareDescription`).
#[derive(Debug, Clone)]
pub struct FiPrepareInfo {
    /// Depth of the frame at render resolution (any 32-bit float depth or `R32Float` texture).
    pub depth: wgpu::Texture,
    /// Motion vectors of the frame (render resolution, or display resolution with
    /// [`FiContextFlags::DISPLAY_RESOLUTION_MOTION_VECTORS`]). After multiplying by
    /// `motion_vector_scale` they are in pixels and point from the current frame to the previous one,
    /// as FSR expects; they must not contain the camera jitter.
    pub motion_vectors: wgpu::Texture,
    /// The size the frame was rendered at; at most [`FiContextInfo::max_render_size`].
    pub render_size: [u32; 2],
    /// The subpixel jitter applied to the projection, in pixels (0 without jitter).
    pub jitter_offset: [f32; 2],
    /// The scale from stored motion vector values to pixels (e.g. `[width, height]` for vectors in UV
    /// units, `[-width, height]`-style signs for other conventions).
    pub motion_vector_scale: [f32; 2],
    /// Milliseconds since the previous frame.
    pub frame_time_delta: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    /// Vertical field of view, radians.
    pub camera_fov_y: f32,
    /// View-space units per meter (values <= 0 mean 1).
    pub view_space_to_meters_factor: f32,
    /// Frame counter, incremented by one per frame.
    pub frame_id: u64,
}

/// Inputs of [`FiContext::dispatch`] (`FfxFrameInterpolationDispatchDescription`).
#[derive(Debug, Clone)]
pub struct FiDispatchInfo {
    /// The frame just finished, at display size, of [`FiContextInfo::backbuffer_format`], with
    /// `TEXTURE_BINDING | COPY_SRC` usage. The previous call's backbuffer is kept internally.
    pub current_backbuffer: wgpu::Texture,
    /// Receives the interpolated frame: display size, [`FiContextInfo::output_format`],
    /// `STORAGE_BINDING | TEXTURE_BINDING` usage. Its alpha channel is scratch (FSR stores the
    /// inpainting weight there).
    pub output: wgpu::Texture,
    /// The render size of the frame [`FiContext::prepare`] was last called for.
    pub render_size: [u32; 2],
    /// The camera moved discontinuously: output a copy of `current_backbuffer`, drop history.
    pub reset: bool,
    /// Milliseconds since the previous frame.
    pub frame_time_delta: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    /// Vertical field of view, radians.
    pub camera_fov_y: f32,
    /// View-space units per meter (values <= 0 mean 1).
    pub view_space_to_meters_factor: f32,
    pub transfer_function: FiTransferFunction,
    /// Minimum and maximum luminance of the display in nits (used by the HDR transfer functions).
    pub min_max_luminance: [f32; 2],
    /// The rectangle `[left, top, width, height]` to interpolate; outside it the current backbuffer is
    /// copied (letterboxing, UI bars). `None` is the whole display.
    pub interpolation_rect: Option<[u32; 4]>,
    /// Frame counter, incremented by one per dispatch. A jump or decrease resets, as in FSR 3.1.
    pub frame_id: u64,
}

/// `cbFI` in `ffx_frameinterpolation_callbacks_glsl.h` (std140).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct FiConstants {
    render_size: [i32; 2],
    display_size: [i32; 2],
    display_size_rcp: [f32; 2],
    camera_near: f32,
    camera_far: f32,
    upscaler_target_size: [i32; 2],
    mode: i32,
    reset: i32,
    device_to_view_depth: [f32; 4],
    delta_time: f32,
    hud_less_attached_factor: i32,
    distortion_field_size: [i32; 2],
    optical_flow_scale: [f32; 2],
    optical_flow_block_size: i32,
    dispatch_flags: u32,
    max_render_size: [i32; 2],
    optical_flow_half_res_mode: i32,
    num_instances: i32,
    interpolation_rect_base: [i32; 2],
    interpolation_rect_size: [i32; 2],
    debug_bar_color: [f32; 3],
    back_buffer_transfer_function: u32,
    min_max_luminance: [f32; 2],
    tan_half_fov: f32,
    _pad1: i32,
    jitter: [f32; 2],
    motion_vector_scale: [f32; 2],
}

/// `cbInpaintingPyramid`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct InpaintingPyramidConstants {
    mips: u32,
    num_work_groups: u32,
    work_group_offset: [u32; 2],
}

impl InpaintingPyramidConstants {
    /// `ffxSpdSetup` for a rectangle at the origin.
    fn new(size: [u32; 2]) -> Self {
        let groups = [size[0].div_ceil(64), size[1].div_ceil(64)];
        Self {
            mips: (size[0].max(size[1]).max(1) as f32).log2().floor().min(12.0) as u32,
            num_work_groups: groups[0] * groups[1],
            work_group_offset: [0, 0],
        }
    }

    fn groups(size: [u32; 2]) -> [u32; 3] {
        [size[0].div_ceil(64), size[1].div_ceil(64), 1]
    }
}

const SLOT_PREPARE: u64 = 0;
const SLOT_DISPATCH: u64 = 1;
const SLOT_PYRAMID_RENDER: u64 = 2;
const SLOT_PYRAMID_DISPLAY: u64 = 3;
const PYRAMID_BINDINGS: u32 = 13;

/// Debug bar colors FSR cycles through (`debugBarColorSequence`); only drawn with debug flags.
const DEBUG_BAR_COLORS: [[f32; 3]; 7] = [
    [0.0, 1.0, 1.0],
    [1.0, 0.42, 0.0],
    [0.0, 0.16, 1.0],
    [0.74, 1.0, 0.0],
    [0.68, 0.0, 1.0],
    [0.0, 1.0, 0.1],
    [1.0, 1.0, 0.48],
];

/// FSR 3.1 frame interpolation with its optical flow: see the [module docs](self).
pub struct FiContext {
    device: wgpu::Device,
    flags: FiContextFlags,
    max_render_size: [u32; 2],
    display_size: [u32; 2],
    backbuffer_format: wgpu::TextureFormat,
    output_format: wgpu::TextureFormat,

    optical_flow: OpticalFlow,
    buffer_clearer: crate::clear_buffer::BufferClearer,

    pass_reconstruct_and_dilate: FiPass,
    pass_setup: FiPass,
    pass_reconstruct_previous_depth: FiPass,
    pass_game_motion_vector_field: FiPass,
    pass_game_vector_field_inpainting_pyramid: FiPass,
    pass_optical_flow_vector_field: FiPass,
    pass_disocclusion_mask: FiPass,
    pass_interpolation: FiPass,
    pass_inpainting_pyramid: FiPass,
    pass_inpainting: FiPass,

    // Prepare outputs (the resources FSR 3 shares between its upscaler and frame generation).
    dilated_depth: wgpu::Texture,
    dilated_motion_vectors: wgpu::Texture,
    reconstructed_depth_previous_frame: wgpu::Buffer,
    // Dispatch internals.
    reconstructed_depth_interpolated_frame: wgpu::Buffer,
    game_motion_vector_field_x: wgpu::Buffer,
    game_motion_vector_field_y: wgpu::Buffer,
    optical_flow_motion_vector_field_x: wgpu::Buffer,
    optical_flow_motion_vector_field_y: wgpu::Buffer,
    counters: wgpu::Buffer,
    inpainting_pyramid: wgpu::Texture,
    disocclusion_mask: wgpu::Texture,
    previous_interpolation_source: wgpu::Texture,
    default_distortion_field: wgpu::Texture,
    sampler_linear_clamp: wgpu::Sampler,

    uniforms: UniformSlots,
    constants: FiConstants,
    dispatch_count: u64,
    previous_frame_id: u64,
    debug_bar_index: usize,
}

impl FiContext {
    /// Build the pipelines and allocate every internal resource.
    pub fn new(info: FiContextInfo) -> Result<Self, FiContextError> {
        crate::validation::check_fi_context(&info)?;
        let device = info.device;
        let flags = info.flags;

        use wgpu_ffx_shaders_spv::frameinterpolation::*;
        let shaders = choose_shaders(
            if flags.contains(FiContextFlags::DEPTH_INVERTED) {
                FrameinterpolationOptionInvertedDepth::On
            } else {
                FrameinterpolationOptionInvertedDepth::Off
            },
            if flags.contains(FiContextFlags::DISPLAY_RESOLUTION_MOTION_VECTORS) {
                FrameinterpolationOptionLowResMotionVectors::Off
            } else {
                FrameinterpolationOptionLowResMotionVectors::On
            },
            if info.output_format == wgpu::TextureFormat::Rgba8Unorm {
                FrameinterpolationOptionOutputUnorm8::On
            } else {
                FrameinterpolationOptionOutputUnorm8::Off
            },
            Half::Off,
            Wave64::Off,
        );

        let cb = Slot::Uniform(mem::size_of::<FiConstants>() as u64);
        let cb_pyramid = Slot::Uniform(mem::size_of::<InpaintingPyramidConstants>() as u64);
        let rg8 = Slot::Storage(wgpu::TextureFormat::Rg8Unorm);
        let output = Slot::Storage(info.output_format);
        let pyramid_mips = Slot::Storage(wgpu::TextureFormat::Rgba16Float);
        let (ro, rw, float, unfilterable) = (Slot::BUFFER_RO, Slot::BUFFER_RW, Slot::FLOAT, Slot::UNFILTERABLE);
        let s = Slot::Sampler;

        let pass_reconstruct_and_dilate = FiPass::new(
            &device,
            "FI ReconstructAndDilate",
            shaders.frameinterpolation_reconstruct_and_dilate,
            &[
                unfilterable,
                unfilterable,
                rw,
                Slot::Storage(wgpu::TextureFormat::Rg16Float),
                Slot::Storage(wgpu::TextureFormat::R32Float),
                cb,
            ],
        );
        let pass_setup = FiPass::new(
            &device,
            "FI Setup",
            shaders.frameinterpolation_setup,
            &[ro, rw, rw, rw, rw, rg8, rw, cb],
        );
        let pass_reconstruct_previous_depth = FiPass::new(
            &device,
            "FI ReconstructPreviousDepth",
            shaders.frameinterpolation_reconstruct_previous_depth,
            &[unfilterable, unfilterable, float, float, rw, cb, s],
        );
        let pass_game_motion_vector_field = FiPass::new(
            &device,
            "FI GameMotionVectorField",
            shaders.frameinterpolation_game_motion_vector_field,
            &[unfilterable, unfilterable, float, float, float, rw, rw, cb, s],
        );
        let mut pyramid_slots = vec![ro, ro, rw];
        pyramid_slots.extend([pyramid_mips; PYRAMID_BINDINGS as usize]);
        pyramid_slots.extend([cb, cb_pyramid]);
        let pass_game_vector_field_inpainting_pyramid = FiPass::new(
            &device,
            "FI GameVectorFieldInpaintingPyramid",
            shaders.frameinterpolation_compute_game_vector_field_inpainting_pyramid,
            &pyramid_slots,
        );
        let pass_optical_flow_vector_field = FiPass::new(
            &device,
            "FI OpticalFlowVectorField",
            shaders.frameinterpolation_optical_flow_vector_field,
            &[Slot::SINT, unfilterable, float, float, rw, rw, cb, s],
        );
        let pass_disocclusion_mask = FiPass::new(
            &device,
            "FI DisocclusionMask",
            shaders.frameinterpolation_disocclusion_mask,
            &[ro, ro, ro, unfilterable, ro, unfilterable, float, rg8, cb, s],
        );
        let pass_interpolation = FiPass::new(
            &device,
            "FI Interpolation",
            shaders.frameinterpolation,
            &[ro, ro, ro, ro, float, float, float, unfilterable, ro, output, cb, s],
        );
        let mut pyramid_slots = vec![unfilterable, rw];
        pyramid_slots.extend([pyramid_mips; PYRAMID_BINDINGS as usize]);
        pyramid_slots.extend([cb, cb_pyramid]);
        let pass_inpainting_pyramid = FiPass::new(
            &device,
            "FI InpaintingPyramid",
            shaders.frameinterpolation_compute_inpainting_pyramid,
            &pyramid_slots,
        );
        let pass_inpainting = FiPass::new(
            &device,
            "FI Inpainting",
            shaders.frameinterpolation_inpainting,
            &[ro, unfilterable, float, float, output, cb, s],
        );

        let storage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST;
        let render = info.max_render_size;
        let render_words = render[0] as u64 * render[1] as u64 * 4;
        let half_display = [(info.display_size[0] / 2).max(1), (info.display_size[1] / 2).max(1)];
        let pyramid_mip_count = half_display[0].max(half_display[1]).ilog2() + 1;

        let sampler_linear_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("FI Linear Clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let constants = FiConstants {
            display_size: [info.display_size[0] as i32, info.display_size[1] as i32],
            display_size_rcp: [1.0 / info.display_size[0] as f32, 1.0 / info.display_size[1] as f32],
            max_render_size: [render[0] as i32, render[1] as i32],
            distortion_field_size: [1, 1],
            ..Default::default()
        };

        Ok(Self {
            optical_flow: OpticalFlow::new(&device, info.display_size),
            buffer_clearer: crate::clear_buffer::BufferClearer::new(&device),
            pass_reconstruct_and_dilate,
            pass_setup,
            pass_reconstruct_previous_depth,
            pass_game_motion_vector_field,
            pass_game_vector_field_inpainting_pyramid,
            pass_optical_flow_vector_field,
            pass_disocclusion_mask,
            pass_interpolation,
            pass_inpainting_pyramid,
            pass_inpainting,
            dilated_depth: texture_2d(&device, "FI Dilated Depth", render, wgpu::TextureFormat::R32Float, 1, storage),
            dilated_motion_vectors: texture_2d(
                &device,
                "FI Dilated Motion Vectors",
                render,
                wgpu::TextureFormat::Rg16Float,
                1,
                storage,
            ),
            reconstructed_depth_previous_frame: storage_buffer(&device, "FI Reconstructed Depth Previous Frame", render_words),
            reconstructed_depth_interpolated_frame: storage_buffer(
                &device,
                "FI Reconstructed Depth Interpolated Frame",
                render_words,
            ),
            game_motion_vector_field_x: storage_buffer(&device, "FI Game Motion Vector Field X", render_words),
            game_motion_vector_field_y: storage_buffer(&device, "FI Game Motion Vector Field Y", render_words),
            optical_flow_motion_vector_field_x: storage_buffer(&device, "FI Optical Flow Motion Vector Field X", render_words),
            optical_flow_motion_vector_field_y: storage_buffer(&device, "FI Optical Flow Motion Vector Field Y", render_words),
            counters: storage_buffer(&device, "FI Counters", 2 * 4),
            inpainting_pyramid: texture_2d(
                &device,
                "FI Inpainting Pyramid",
                half_display,
                wgpu::TextureFormat::Rgba16Float,
                pyramid_mip_count,
                storage,
            ),
            disocclusion_mask: texture_2d(&device, "FI Disocclusion Mask", render, wgpu::TextureFormat::Rg8Unorm, 1, storage),
            previous_interpolation_source: texture_2d(
                &device,
                "FI Previous Interpolation Source",
                info.display_size,
                info.backbuffer_format,
                1,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            ),
            // Created zeroed: no distortion.
            default_distortion_field: texture_2d(
                &device,
                "FI Default Distortion Field",
                [1, 1],
                wgpu::TextureFormat::Rg8Unorm,
                1,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            sampler_linear_clamp,
            uniforms: UniformSlots::new(&device, "FI Constants", mem::size_of::<FiConstants>() as u64, 4),
            constants,
            dispatch_count: 0,
            previous_frame_id: 0,
            debug_bar_index: 0,
            device,
            flags,
            max_render_size: info.max_render_size,
            display_size: info.display_size,
            backbuffer_format: info.backbuffer_format,
            output_format: info.output_format,
        })
    }

    pub fn flags(&self) -> FiContextFlags {
        self.flags
    }

    pub fn display_size(&self) -> [u32; 2] {
        self.display_size
    }

    pub fn max_render_size(&self) -> [u32; 2] {
        self.max_render_size
    }

    /// Dilate depth and motion vectors and reconstruct the previous frame's depth
    /// (`ffxFrameInterpolationPrepare`). Records into `encoder`; call once per rendered frame, before
    /// that frame's [`FiContext::dispatch`].
    pub fn prepare(&mut self, encoder: &mut wgpu::CommandEncoder, info: &FiPrepareInfo) -> Result<(), FiDispatchError> {
        crate::validation::check_fi_prepare(info, self.flags, self.max_render_size, self.display_size)?;

        let c = &mut self.constants;
        c.render_size = [info.render_size[0] as i32, info.render_size[1] as i32];
        c.jitter = info.jitter_offset;
        let mv_target = if self.flags.contains(FiContextFlags::DISPLAY_RESOLUTION_MOTION_VECTORS) {
            self.display_size
        } else {
            info.render_size
        };
        c.motion_vector_scale = [
            info.motion_vector_scale[0] / mv_target[0] as f32,
            info.motion_vector_scale[1] / mv_target[1] as f32,
        ];
        self.uniforms
            .upload(&self.device, encoder, SLOT_PREPARE, &[bytemuck::bytes_of(&self.constants)]);

        self.buffer_clearer.dispatch(
            &self.device,
            &self.reconstructed_depth_previous_frame,
            encoder,
            [self.far_depth_bits(); 4],
        );

        let depth = mip_view(&info.depth, 0);
        let motion_vectors = mip_view(&info.motion_vectors, 0);
        let dilated_depth = mip_view(&self.dilated_depth, 0);
        let dilated_motion_vectors = mip_view(&self.dilated_motion_vectors, 0);
        let tv = wgpu::BindingResource::TextureView;
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FiContext::prepare"),
                timestamp_writes: None,
            })
            .forget_lifetime();
        self.pass_reconstruct_and_dilate.dispatch(
            &self.device,
            &mut pass,
            &[
                tv(&motion_vectors),
                tv(&depth),
                self.reconstructed_depth_previous_frame.as_entire_binding(),
                tv(&dilated_motion_vectors),
                tv(&dilated_depth),
                self.uniforms.binding(SLOT_PREPARE, mem::size_of::<FiConstants>() as u64),
            ],
            [info.render_size[0].div_ceil(8), info.render_size[1].div_ceil(8), 1],
        );
        Ok(())
    }

    /// Run the optical flow and the interpolation, writing the frame between the previous
    /// [`FiDispatchInfo::current_backbuffer`] and this one into [`FiDispatchInfo::output`]
    /// (`ffxFrameInterpolationDispatch`, preceded by `ffxOpticalflowContextDispatch` as in FSR 3).
    pub fn dispatch(&mut self, encoder: &mut wgpu::CommandEncoder, info: &FiDispatchInfo) -> Result<(), FiDispatchError> {
        self.dispatch_with_timestamps(encoder, info, None)
    }

    /// [`FiContext::dispatch`], writing GPU timestamps at the start and end of its compute work.
    pub fn dispatch_with_timestamps(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        info: &FiDispatchInfo,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), FiDispatchError> {
        crate::validation::check_fi_dispatch(
            info,
            self.flags,
            self.max_render_size,
            self.display_size,
            self.backbuffer_format,
            self.output_format,
        )?;

        let reset = self.dispatch_count == 0 || info.reset;
        let frame_id_decreased = info.frame_id < self.previous_frame_id;
        let frame_id_skipped = info.frame_id.wrapping_sub(self.previous_frame_id) > 1;
        let disjoint = frame_id_decreased || frame_id_skipped;
        self.previous_frame_id = info.frame_id;
        self.dispatch_count += 1;
        let reset = reset || disjoint;

        let [display_width, display_height] = self.display_size;
        let [left, top, rect_width, rect_height] =
            info.interpolation_rect.unwrap_or([0, 0, display_width, display_height]);
        let c = &mut self.constants;
        c.render_size = [info.render_size[0] as i32, info.render_size[1] as i32];
        c.display_size = [display_width as i32, display_height as i32];
        c.display_size_rcp = [1.0 / display_width as f32, 1.0 / display_height as f32];
        c.upscaler_target_size = [rect_width as i32, rect_height as i32];
        c.mode = 0;
        c.reset = reset as i32;
        c.delta_time = info.frame_time_delta;
        c.hud_less_attached_factor = 0;
        c.optical_flow_scale = [1.0 / display_width as f32, 1.0 / display_height as f32];
        c.optical_flow_block_size = optical_flow::BLOCK_SIZE as i32;
        c.dispatch_flags = 0;
        c.camera_near = info.camera_near;
        c.camera_far = info.camera_far;
        c.interpolation_rect_base = [left as i32, top as i32];
        c.interpolation_rect_size = [rect_width as i32, rect_height as i32];
        c.debug_bar_color = DEBUG_BAR_COLORS[self.debug_bar_index];
        self.debug_bar_index = (self.debug_bar_index + 1) % DEBUG_BAR_COLORS.len();
        c.back_buffer_transfer_function = info.transfer_function as u32;
        c.min_max_luminance = info.min_max_luminance;
        let aspect = info.render_size[0] as f32 / info.render_size[1] as f32;
        let camera_angle_horizontal = f32::atan(f32::tan(info.camera_fov_y / 2.0) * aspect) * 2.0;
        c.tan_half_fov = f32::tan(camera_angle_horizontal * 0.5);
        c.distortion_field_size = [1, 1];
        let meters = if info.view_space_to_meters_factor > 0.0 {
            info.view_space_to_meters_factor
        } else {
            1.0
        };
        c.device_to_view_depth = device_to_view_depth(
            self.flags,
            info.camera_near,
            info.camera_far,
            info.camera_fov_y,
            info.render_size,
            meters,
        );

        let pyramid_render = InpaintingPyramidConstants::new(info.render_size);
        let pyramid_display = InpaintingPyramidConstants::new(self.display_size);
        self.uniforms.upload(
            &self.device,
            encoder,
            SLOT_DISPATCH,
            &[
                bytemuck::bytes_of(&self.constants),
                bytemuck::bytes_of(&pyramid_render),
                bytemuck::bytes_of(&pyramid_display),
            ],
        );
        self.optical_flow.prepare(
            &self.device,
            encoder,
            reset,
            info.transfer_function as u32,
            info.min_max_luminance,
        );
        if !reset {
            self.buffer_clearer.dispatch(
                &self.device,
                &self.reconstructed_depth_interpolated_frame,
                encoder,
                [self.far_depth_bits(); 4],
            );
        }

        let device = &self.device;
        let tv = wgpu::BindingResource::TextureView;
        let buf = wgpu::Buffer::as_entire_binding;
        let cb = self.uniforms.binding(SLOT_DISPATCH, mem::size_of::<FiConstants>() as u64);
        let cb_pyramid_size = mem::size_of::<InpaintingPyramidConstants>() as u64;
        let sampler = wgpu::BindingResource::Sampler(&self.sampler_linear_clamp);

        let current = mip_view(&info.current_backbuffer, 0);
        let output = mip_view(&info.output, 0);
        let previous = mip_view(&self.previous_interpolation_source, 0);
        let dilated_depth = mip_view(&self.dilated_depth, 0);
        let dilated_motion_vectors = mip_view(&self.dilated_motion_vectors, 0);
        let disocclusion_mask = mip_view(&self.disocclusion_mask, 0);
        let distortion_field = mip_view(&self.default_distortion_field, 0);
        let flow_vector = mip_view(&self.optical_flow.flow_vector, 0);
        let pyramid = self.inpainting_pyramid.create_view(&Default::default());
        let mip_count = self.inpainting_pyramid.mip_level_count();
        // The shaders bind 13 mips; levels past the end of the chain are never written (SPD stops at
        // `mips`), so they alias the last real one.
        let pyramid_mips: Vec<_> = (0..PYRAMID_BINDINGS)
            .map(|mip| mip_view(&self.inpainting_pyramid, mip.min(mip_count - 1)))
            .collect();

        let render_groups = [info.render_size[0].div_ceil(8), info.render_size[1].div_ceil(8), 1];
        let display_groups = [display_width.div_ceil(8), display_height.div_ceil(8), 1];
        let flow_groups = [
            ((display_width as f32 / optical_flow::BLOCK_SIZE as f32) as u32 + 7) / 8,
            ((display_height as f32 / optical_flow::BLOCK_SIZE as f32) as u32 + 7) / 8,
            1,
        ];

        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FiContext::dispatch"),
                timestamp_writes,
            })
            .forget_lifetime();

        self.optical_flow.dispatch(device, &mut pass, &current);

        self.pass_setup.dispatch(
            device,
            &mut pass,
            &[
                buf(&self.optical_flow.scd_output),
                buf(&self.game_motion_vector_field_x),
                buf(&self.game_motion_vector_field_y),
                buf(&self.optical_flow_motion_vector_field_x),
                buf(&self.optical_flow_motion_vector_field_y),
                tv(&disocclusion_mask),
                buf(&self.counters),
                cb.clone(),
            ],
            render_groups,
        );

        if !reset {
            self.pass_reconstruct_previous_depth.dispatch(
                device,
                &mut pass,
                &[
                    tv(&dilated_motion_vectors),
                    tv(&dilated_depth),
                    tv(&current),
                    tv(&distortion_field),
                    buf(&self.reconstructed_depth_interpolated_frame),
                    cb.clone(),
                    sampler.clone(),
                ],
                render_groups,
            );
            self.pass_game_motion_vector_field.dispatch(
                device,
                &mut pass,
                &[
                    tv(&dilated_motion_vectors),
                    tv(&dilated_depth),
                    tv(&previous),
                    tv(&current),
                    tv(&distortion_field),
                    buf(&self.game_motion_vector_field_x),
                    buf(&self.game_motion_vector_field_y),
                    cb.clone(),
                    sampler.clone(),
                ],
                render_groups,
            );
            let mut bindings = vec![
                buf(&self.game_motion_vector_field_x),
                buf(&self.game_motion_vector_field_y),
                buf(&self.counters),
            ];
            bindings.extend(pyramid_mips.iter().map(tv));
            bindings.push(cb.clone());
            bindings.push(self.uniforms.binding(SLOT_PYRAMID_RENDER, cb_pyramid_size));
            self.pass_game_vector_field_inpainting_pyramid.dispatch(
                device,
                &mut pass,
                &bindings,
                InpaintingPyramidConstants::groups(info.render_size),
            );
            self.pass_optical_flow_vector_field.dispatch(
                device,
                &mut pass,
                &[
                    tv(&flow_vector),
                    tv(&dilated_depth),
                    tv(&previous),
                    tv(&current),
                    buf(&self.optical_flow_motion_vector_field_x),
                    buf(&self.optical_flow_motion_vector_field_y),
                    cb.clone(),
                    sampler.clone(),
                ],
                flow_groups,
            );
            self.pass_disocclusion_mask.dispatch(
                device,
                &mut pass,
                &[
                    buf(&self.game_motion_vector_field_x),
                    buf(&self.game_motion_vector_field_y),
                    buf(&self.reconstructed_depth_previous_frame),
                    tv(&dilated_depth),
                    buf(&self.reconstructed_depth_interpolated_frame),
                    tv(&pyramid),
                    tv(&distortion_field),
                    tv(&disocclusion_mask),
                    cb.clone(),
                    sampler.clone(),
                ],
                render_groups,
            );
        }

        self.pass_interpolation.dispatch(
            device,
            &mut pass,
            &[
                buf(&self.game_motion_vector_field_x),
                buf(&self.game_motion_vector_field_y),
                buf(&self.optical_flow_motion_vector_field_x),
                buf(&self.optical_flow_motion_vector_field_y),
                tv(&previous),
                tv(&current),
                tv(&disocclusion_mask),
                tv(&pyramid),
                buf(&self.counters),
                tv(&output),
                cb.clone(),
                sampler.clone(),
            ],
            display_groups,
        );

        let mut bindings = vec![tv(&output), buf(&self.counters)];
        bindings.extend(pyramid_mips.iter().map(tv));
        bindings.push(cb.clone());
        bindings.push(self.uniforms.binding(SLOT_PYRAMID_DISPLAY, cb_pyramid_size));
        self.pass_inpainting_pyramid
            .dispatch(device, &mut pass, &bindings, InpaintingPyramidConstants::groups(self.display_size));

        self.pass_inpainting.dispatch(
            device,
            &mut pass,
            &[
                buf(&self.optical_flow.scd_output),
                tv(&pyramid),
                tv(&current),
                tv(&current),
                tv(&output),
                cb,
                sampler,
            ],
            display_groups,
        );
        drop(pass);

        // The current backbuffer becomes the previous interpolation source.
        encoder.copy_texture_to_texture(
            info.current_backbuffer.as_image_copy(),
            self.previous_interpolation_source.as_image_copy(),
            wgpu::Extent3d {
                width: display_width,
                height: display_height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// The far plane as a depth value's bits: what the reconstructed depths are cleared to before
    /// their atomic min (or max, for inverted depth).
    fn far_depth_bits(&self) -> u32 {
        if self.flags.contains(FiContextFlags::DEPTH_INVERTED) {
            0.0f32.to_bits()
        } else {
            1.0f32.to_bits()
        }
    }
}

/// `setupDeviceDepthToViewSpaceDepthParams`, which unlike the upscaler's scales by the
/// view-space-to-meters factor.
fn device_to_view_depth(
    flags: FiContextFlags,
    camera_near: f32,
    camera_far: f32,
    camera_fov_y: f32,
    render_size: [u32; 2],
    view_space_to_meters: f32,
) -> [f32; 4] {
    let inverted = flags.contains(FiContextFlags::DEPTH_INVERTED);
    let infinite = flags.contains(FiContextFlags::DEPTH_INFINITE);
    let mut min = camera_near.min(camera_far);
    let mut max = camera_near.max(camera_far);
    if inverted {
        mem::swap(&mut min, &mut max);
    }
    let q = max / (min - max);
    let d = -1.0f32;
    let c = [[q, -1.0 - f32::EPSILON], [q, 0.0 + f32::EPSILON]];
    let e = [[q * min, -min - f32::EPSILON], [q * min, max]];
    let aspect = render_size[0] as f32 / render_size[1] as f32;
    let cot_half_fov_y = f32::cos(0.5 * camera_fov_y) / f32::sin(0.5 * camera_fov_y);
    let a = cot_half_fov_y / aspect;
    let b = cot_half_fov_y;
    [
        d * c[inverted as usize][infinite as usize],
        e[inverted as usize][infinite as usize] * view_space_to_meters,
        1.0 / a,
        1.0 / b,
    ]
}
