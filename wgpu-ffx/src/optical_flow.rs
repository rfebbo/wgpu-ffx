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

//! FidelityFX optical flow (FSR 3.1), ported from `ffx_opticalflow.cpp`.
//!
//! Block-matching motion estimation between the current and previous presented frame: a luma
//! pyramid of each frame, a 7-level coarse-to-fine search over 8x8 blocks, and a scene change
//! detector comparing luma histograms. Frame interpolation uses its two outputs, the block motion
//! vectors (`Rg16Sint`, `ceil(display / 8)`, in display pixels) and the scene change record (a
//! 3-word storage buffer). It is driven by [`crate::FiContext`], as FSR 3 drives it, and has no
//! public API of its own.

use std::mem;

use bytemuck::{Pod, Zeroable};

use crate::fi_pass::{FiPass, Slot, UniformSlots, mip_view, storage_buffer, texture_2d};

/// Search iterations (pyramid levels) of the advanced v5 algorithm.
pub(crate) const PYRAMID_LEVELS: usize = 7;
/// Side of the blocks the motion vectors are estimated for.
pub(crate) const BLOCK_SIZE: u32 = 8;
const HISTOGRAMS_PER_DIM: u32 = 3;
const HISTOGRAM_SHIFTS: u32 = 3;
/// Bins per histogram (8-bit luma) times the 3x3 histograms.
const SCD_HISTOGRAM_LEN: u64 = 256 * 9;

/// `cbOF` in `ffx_opticalflow_callbacks_glsl.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct OfConstants {
    input_luma_resolution: [i32; 2],
    optical_flow_pyramid_level: u32,
    optical_flow_pyramid_level_count: u32,
    frame_index: u32,
    backbuffer_transfer_function: u32,
    min_max_luminance: [f32; 2],
}

/// `cbOF_SPD`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct OfSpdConstants {
    mips: u32,
    num_work_groups: u32,
    work_group_offset: [u32; 2],
    num_work_groups_optical_flow_input_pyramid: u32,
    _pad: [u32; 3],
}

const SLOT_SPD: u64 = 1;
/// Slot of the constants for pyramid level `l` is `SLOT_LEVEL0 + l`; slot 0 holds the level-independent ones.
const SLOT_LEVEL0: u64 = 2;

pub(crate) struct OpticalFlow {
    display_size: [u32; 2],

    pass_prepare_luma: FiPass,
    pass_luma_pyramid: FiPass,
    pass_scd_histogram: FiPass,
    pass_scd_divergence: FiPass,
    pass_search: FiPass,
    pass_filter: FiPass,
    pass_scale: FiPass,

    /// Luma pyramids of two consecutive frames, `[set][level]`.
    luma: [[wgpu::Texture; PYRAMID_LEVELS]; 2],
    /// Ping-pong motion vector pyramids, `[set][level]`.
    flow: [[wgpu::Texture; PYRAMID_LEVELS]; 2],
    flow_sizes: [[u32; 2]; PYRAMID_LEVELS],
    /// The level 0 result: block motion vectors in display pixels.
    pub(crate) flow_vector: wgpu::Texture,
    scd_histogram: wgpu::Buffer,
    scd_previous_histogram: wgpu::Buffer,
    scd_temp: wgpu::Buffer,
    /// Scene change value, history bits and a workgroup counter.
    pub(crate) scd_output: wgpu::Buffer,
    /// Zeros to clear the luma pyramids with (`clear_texture` needs the `CLEAR_TEXTURE` feature).
    zeros: wgpu::Buffer,

    uniforms: UniformSlots,
    constants: OfConstants,
    first_execution: bool,
    resource_frame_index: u32,
}

/// Size of the motion vector texture for a display size.
pub(crate) fn flow_vector_size(display_size: [u32; 2]) -> [u32; 2] {
    [display_size[0].div_ceil(BLOCK_SIZE), display_size[1].div_ceil(BLOCK_SIZE)]
}

impl OpticalFlow {
    pub(crate) fn new(device: &wgpu::Device, display_size: [u32; 2]) -> Self {
        use wgpu_ffx_shaders_spv::opticalflow::{Half, Wave64, choose_shaders};
        let shaders = choose_shaders(Half::Off, Wave64::Off);
        let cb = Slot::Uniform(mem::size_of::<OfConstants>() as u64);
        let cb_spd = Slot::Uniform(mem::size_of::<OfSpdConstants>() as u64);
        let r8 = Slot::Storage(wgpu::TextureFormat::R8Uint);
        let rg16 = Slot::Storage(wgpu::TextureFormat::Rg16Sint);

        let pass_prepare_luma =
            FiPass::new(device, "OF PrepareLuma", shaders.prepare_luma, &[Slot::UNFILTERABLE, r8, cb]);
        let pass_luma_pyramid = FiPass::new(
            device,
            "OF GenerateOpticalFlowInputPyramid",
            shaders.compute_luminance_pyramid,
            &[r8, r8, r8, r8, r8, r8, r8, cb, cb_spd],
        );
        let pass_scd_histogram = FiPass::new(
            device,
            "OF GenerateSCDHistogram",
            shaders.generate_scd_histogram,
            &[Slot::UINT, Slot::BUFFER_RW, cb],
        );
        let pass_scd_divergence = FiPass::new(
            device,
            "OF ComputeSCDDivergence",
            shaders.compute_scd_divergence,
            &[Slot::BUFFER_RW, Slot::BUFFER_RW, Slot::BUFFER_RW, Slot::BUFFER_RW, cb],
        );
        let pass_search = FiPass::new(
            device,
            "OF Search",
            shaders.compute_optical_flow_advanced_pass_v5,
            &[Slot::UINT, Slot::UINT, rg16, Slot::BUFFER_RW, cb],
        );
        let pass_filter =
            FiPass::new(device, "OF Filter", shaders.filter_optical_flow_pass_v5, &[Slot::SINT, rg16, cb]);
        let pass_scale = FiPass::new(
            device,
            "OF Scale",
            shaders.scale_optical_flow_advanced_pass_v5,
            &[Slot::UINT, Slot::UINT, Slot::SINT, rg16, Slot::BUFFER_RW, cb],
        );

        let usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST;
        let luma = std::array::from_fn(|set| {
            std::array::from_fn(|level| {
                texture_2d(
                    device,
                    &format!("OF Input {} Level {level}", set + 1),
                    [display_size[0] >> level, display_size[1] >> level],
                    wgpu::TextureFormat::R8Uint,
                    1,
                    usage,
                )
            })
        });
        let mut flow_sizes = [flow_vector_size(display_size); PYRAMID_LEVELS];
        for level in 1..PYRAMID_LEVELS {
            flow_sizes[level] = [flow_sizes[level - 1][0].div_ceil(2), flow_sizes[level - 1][1].div_ceil(2)];
        }
        let flow = std::array::from_fn(|set| {
            std::array::from_fn(|level| {
                texture_2d(
                    device,
                    &format!("OF Flow {} Level {level}", set + 1),
                    flow_sizes[level],
                    wgpu::TextureFormat::Rg16Sint,
                    1,
                    usage,
                )
            })
        });
        let flow_vector = texture_2d(
            device,
            "OF Flow Vector",
            flow_sizes[0],
            wgpu::TextureFormat::Rg16Sint,
            1,
            usage,
        );

        Self {
            display_size,
            pass_prepare_luma,
            pass_luma_pyramid,
            pass_scd_histogram,
            pass_scd_divergence,
            pass_search,
            pass_filter,
            pass_scale,
            luma,
            flow,
            flow_sizes,
            flow_vector,
            scd_histogram: storage_buffer(device, "OF SCD Histogram", SCD_HISTOGRAM_LEN * 4),
            scd_previous_histogram: storage_buffer(device, "OF SCD Previous Histogram", SCD_HISTOGRAM_LEN * 4),
            scd_temp: storage_buffer(device, "OF SCD Temp", 3 * 4),
            scd_output: storage_buffer(device, "OF SCD Output", 3 * 4),
            zeros: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("OF Zeros"),
                size: display_size[0].max(1).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) as u64
                    * display_size[1].max(1) as u64,
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            uniforms: UniformSlots::new(device, "OF Constants", 32, SLOT_LEVEL0 + PYRAMID_LEVELS as u64),
            constants: OfConstants {
                input_luma_resolution: [display_size[0] as i32, display_size[1] as i32],
                ..Default::default()
            },
            first_execution: true,
            resource_frame_index: 0,
        }
    }

    /// Clears and constant uploads; must be recorded outside a compute pass, before [`Self::dispatch`].
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        reset: bool,
        transfer_function: u32,
        min_max_luminance: [f32; 2],
    ) {
        self.constants.backbuffer_transfer_function = transfer_function;
        self.constants.min_max_luminance = min_max_luminance;

        let reset = reset || self.first_execution;
        self.first_execution = false;
        if reset {
            self.constants.frame_index = 0;
            for buffer in [&self.scd_temp, &self.scd_output, &self.scd_histogram, &self.scd_previous_histogram] {
                encoder.clear_buffer(buffer, 0, None);
            }
            for texture in self.luma.iter().flatten() {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.zeros,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(texture.width().next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)),
                            rows_per_image: None,
                        },
                    },
                    texture.as_image_copy(),
                    texture.size(),
                );
            }
        } else {
            self.constants.frame_index += 1;
        }

        // ffxSpdSetup over the whole display, with the mip count forced to 4 as the SDK does (the
        // shader always generates 6 levels and only reads the work group count).
        let groups = [self.display_size[0].div_ceil(64), self.display_size[1].div_ceil(64)];
        let spd = OfSpdConstants {
            mips: 4,
            num_work_groups: groups[0] * groups[1],
            work_group_offset: [0, 0],
            num_work_groups_optical_flow_input_pyramid: groups[0] * groups[1],
            _pad: [0; 3],
        };
        let mut levels = [self.constants; PYRAMID_LEVELS];
        for (level, constants) in levels.iter_mut().enumerate() {
            constants.optical_flow_pyramid_level = level as u32;
            constants.optical_flow_pyramid_level_count = PYRAMID_LEVELS as u32;
        }
        let mut blocks: Vec<&[u8]> = vec![bytemuck::bytes_of(&self.constants), bytemuck::bytes_of(&spd)];
        blocks.extend(levels.iter().map(bytemuck::bytes_of));
        self.uniforms.upload(device, encoder, 0, &blocks);
    }

    /// Record the optical flow between the previous call's `color` and this one's into `pass`.
    pub(crate) fn dispatch(&mut self, device: &wgpu::Device, pass: &mut wgpu::ComputePass<'_>, color: &wgpu::TextureView) {
        let cb_size = mem::size_of::<OfConstants>() as u64;
        let cb = self.uniforms.binding(0, cb_size);
        let cb_spd = self.uniforms.binding(SLOT_SPD, mem::size_of::<OfSpdConstants>() as u64);
        let [width, height] = self.display_size;

        let odd = self.resource_frame_index & 1 == 1;
        let (input, previous_input) = if odd { (1, 0) } else { (0, 1) };
        let luma: Vec<Vec<wgpu::TextureView>> =
            self.luma.iter().map(|set| set.iter().map(|t| mip_view(t, 0)).collect()).collect();
        let flow: Vec<Vec<wgpu::TextureView>> =
            self.flow.iter().map(|set| set.iter().map(|t| mip_view(t, 0)).collect()).collect();
        let flow_vector = mip_view(&self.flow_vector, 0);
        let tv = wgpu::BindingResource::TextureView;
        let buf = wgpu::Buffer::as_entire_binding;

        self.pass_prepare_luma.dispatch(
            device,
            pass,
            &[tv(color), tv(&luma[input][0]), cb.clone()],
            [width.div_ceil(2).div_ceil(16), height.div_ceil(2).div_ceil(16), 1],
        );
        let mut pyramid: Vec<wgpu::BindingResource> = luma[input].iter().map(tv).collect();
        pyramid.push(cb.clone());
        pyramid.push(cb_spd);
        self.pass_luma_pyramid
            .dispatch(device, pass, &pyramid, [width.div_ceil(64), height.div_ceil(64), 1]);

        let strata_width = (width / 4) / HISTOGRAMS_PER_DIM;
        self.pass_scd_histogram.dispatch(
            device,
            pass,
            &[tv(&luma[input][0]), buf(&self.scd_histogram), cb.clone()],
            [strata_width.div_ceil(32), 16, HISTOGRAMS_PER_DIM * HISTOGRAMS_PER_DIM],
        );
        self.pass_scd_divergence.dispatch(
            device,
            pass,
            &[
                buf(&self.scd_histogram),
                buf(&self.scd_previous_histogram),
                buf(&self.scd_temp),
                buf(&self.scd_output),
                cb.clone(),
            ],
            [HISTOGRAMS_PER_DIM * HISTOGRAMS_PER_DIM, HISTOGRAM_SHIFTS, 1],
        );

        for level in (0..PYRAMID_LEVELS).rev() {
            let odd_level = level & 1 == 1;
            let (a, b) = if odd != odd_level { (1, 0) } else { (0, 1) };
            let cb_level = self.uniforms.binding(SLOT_LEVEL0 + level as u64, cb_size);

            let luma_width = (width >> level).max(1);
            let luma_height = (height >> level).max(1);
            self.pass_search.dispatch(
                device,
                pass,
                &[
                    tv(&luma[input][level]),
                    tv(&luma[previous_input][level]),
                    tv(&flow[a][level]),
                    buf(&self.scd_output),
                    cb_level.clone(),
                ],
                [(luma_width.div_ceil(4) * 16).div_ceil(64), luma_height.div_ceil(16), 1],
            );

            let filtered = if level == 0 { &flow_vector } else { &flow[b][level] };
            let [level_width, level_height] = self.flow_sizes[level];
            self.pass_filter.dispatch(
                device,
                pass,
                &[tv(&flow[a][level]), tv(filtered), cb_level.clone()],
                [level_width.div_ceil(16), level_height.div_ceil(4), 1],
            );

            if level > 0 {
                let [next_width, next_height] = self.flow_sizes[level - 1];
                self.pass_scale.dispatch(
                    device,
                    pass,
                    &[
                        tv(&luma[input][level]),
                        tv(&luma[previous_input][level]),
                        tv(&flow[b][level]),
                        tv(&flow[b][level - 1]),
                        buf(&self.scd_output),
                        cb_level,
                    ],
                    [next_width.div_ceil(4), next_height.div_ceil(4), 1],
                );
            }
        }

        self.resource_frame_index = (self.resource_frame_index + 1) % 16;
    }
}
