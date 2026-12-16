# FSR 3.1 frame interpolation on wgpu

`wgpu_ffx::frame_interpolation` ports FidelityFX frame interpolation (SDK v1.1.4: `ffx_frameinterpolation.cpp`
and `ffx_opticalflow.cpp`, wired as `ffx_fsr3.cpp` wires them) to wgpu 30. It does not depend on the upscaler:
its inputs are a render-resolution depth texture and motion vectors, plus the previous and current final frames
at display resolution, so it can follow FSR, DLSS or no upscaler at all. Pacing and presentation (the
`FrameInterpolationSwapchain`) are not part of it. The caller presents the output between two real frames.

This file lists where the port departs from AMD's code, and why.

## Device requirements

- `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`: the passes write R8Uint, Rg8Unorm, Rg16Sint and Rg16Float storage
  textures.
- `PASSTHROUGH_SHADERS` **or** `MEMORY_DECORATION_COHERENT`. Without passthrough, wgpu translates the SPIR-V
  with naga, and naga only accepts the shaders' `coherent` storage buffers (the SPD and scene-change counters,
  which are read by the last workgroup after the other workgroups' atomics) when the device has that feature.
  `MEMORY_DECORATION_COHERENT` is a native feature (Vulkan, DX12, Metal 3.2+, GLES 3.1+). `FiContext::new`
  returns `FiContextError::MissingCoherentMemory` when the device has neither feature. A game that requests only
  `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` must add one of these two.

Both shader paths are tested. On an RTX 2060 the naga path costs about 40% more GPU time than passthrough.

## wgpu limitations and their workarounds

| Reference does | wgpu / naga problem | Port does |
|---|---|---|
| `r32ui` images updated with `imageAtomicMin/Max/Add` (reconstructed previous/interpolated depth, game and optical-flow motion vector fields, SCD histogram/temp/output) | naga's SPIR-V frontend lacks `OpImageTexelPointer`, so image atomics are not possible | These are storage buffers indexed `y * MaxRenderSize.x + x` (`FfxFiBufferIndex`). Loads outside the render size return 0 and stores there are dropped, which matches an image's out-of-bounds behaviour. The SCD resources are flat `uint` buffers. |
| Optical flow search reduces SADs with wave64 intrinsics (`FFX_WAVE`, subgroup ballot/elect); SCD divergence reduces in groupshared memory without barriers (it relies on lockstep lanes) | naga does not translate those subgroup operations, and wgpu has no wave-size control | The search uses a groupshared tree reduction (`GroupSum64`/`GroupMin64` in `ffx_opticalflow_compute_optical_flow_v5.h`), which gives the same result as wave64. The SCD divergence has a barrier after every reduction step. SPD runs with `FFX_SPD_NO_WAVE_OPERATIONS`. |
| Linear-clamp sampler at binding 1000 | wgpu binding indices must be < 1000 | Every pass numbers its bindings densely, in the order the host lists them (`frame_interpolation.rs`, `optical_flow.rs`). The sampler is declared only in passes that use it. |
| Formatted storage loads (`GL_EXT_shader_image_load_formatted`); output image without a format | naga needs a format on every storage image | The extension is removed. The output is `rgba16f`, or `rgba8` with the `OUTPUT_UNORM8` permutation. `FiContextInfo::output_format` picks between `Rgba16Float` and `Rgba8Unorm`. sRGB formats cannot be storage textures, so to get an sRGB output, copy or blit from an `Rgba8Unorm` output. |
| `coherent` on a storage *image* (inpainting pyramid mip 5) | naga accepts memory decorations only on storage buffers | `coherent` is dropped from that image. Only SPD's last workgroup reads mip 5, after the counter's atomic, and it has not read those texels before, so it cannot hit a stale cache line. |
| `FFX_POSITIVE/NEGATIVE_INFINITY_FLOAT` as `asfloat(0x7f800000)` | naga rejects infinite float constants | With `FFX_GPU_NO_INFINITY_LITERALS` (set only for the FI and OF builds, so the upscaler's SPIR-V is unchanged), these defines become ±FLT_MAX, which gives the same result in the `ffx*GreaterThanZero`/`Signed` helpers. |
| SCD histogram pass compiled with `-O` | spirv-opt's loop layout for this pass trips naga ("used by a statement before it was introduced into the scope") | `perm.toml` gained an `unoptimized` list, and this one pass is compiled without `-O` (`xtask/src/compile_shaders.rs`). |
| `encoder.clear_texture` to reset the luma pyramids | needs the `CLEAR_TEXTURE` feature | The pyramids are cleared by copying from a zero buffer. |
| Optical flow confidence resource, bound as null by FSR 3 | wgpu has no null bindings | The binding is removed, and `LoadOpticalFlowConfidence` returns 0, which is what the null resource reads as. |

## Behaviour that differs from, or is not exposed in, the reference

- **Jitter cancellation is not supported.** The SDK's FI shaders test `FFX_FRAMEINTERPOLATION_OPTION_JITTERED_MOTION_VECTORS`,
  but its CMake sets `..._JITTER_MOTION_VECTORS` and `MotionVectorJitterCancellation()` is not defined anywhere.
  So the SDK never compiles that path, and this port forces it to 0. `FiPrepareInfo::jitter_offset` is still
  used as the SDK uses it (in depth reconstruction).
- **The previous backbuffer is kept internally.** After each dispatch the current backbuffer is copied into a
  context-owned texture, so the caller passes only the current frame. The backbuffer needs `TEXTURE_BINDING | COPY_SRC`.
- **The output's alpha channel is scratch**: it holds the inpainting weight, as in the SDK.
- **`HIGH_DYNAMIC_RANGE` has no effect**, as in AMD's code, where neither the host nor the shaders read it. HDR
  goes through `FiDispatchInfo::transfer_function` (sRGB / PQ / scRGB) and `min_max_luminance`.
- **The optical-flow motion vector field is stored at the maximum render size**, like the game motion vector
  field, because both are flat buffers with the same stride. Validation therefore requires
  `ceil(display / 8) <= max_render_size`, which holds for any upscale ratio up to 8x.
- **Not ported:** the debug view pass (compiled, not wired), the HUD-less input and UI composition, the
  distortion field input (a 1x1 zero field is bound), async compute and multiple queues, debug flags and tear
  lines, and the swapchain's pacing and presentation.

## Precision variants

As in the upscaler, only the full-precision (`FFX_HALF=0`) wave32 (`FFX_WAVE64=0`) permutations are built. The
remaining permutation axes are `INVERTED_DEPTH`, `LOW_RES_MOTION_VECTORS` and `OUTPUT_UNORM8`.

## Tests

`wgpu-ffx/tests/frame_interpolation.rs` runs on a real GPU. Each test skips when no suitable adapter exists, and
most run on both the naga path and the passthrough path:

- Smoke: 256x256, four frames, inside a validation error scope.
- Moving square: a 32 px square moves +16 px per frame for 18 frames, and its motion vectors match.
  - With the square nearer than the background, the interpolated square's centroid lands exactly on the
    midpoint on every frame after the first, with nothing left at the old or new position.
  - With one constant depth for everything, the square is still solid at the midpoint. But the 8 px it uncovers
    show a ~55% blend of square and background, because nothing tells the disocclusion mask which surface is in
    front. The centroid sits ~2.2 px behind the midpoint. This is the algorithm's behaviour, not a port defect:
    giving the square its own depth removes the blend.
- Camera cut with `reset`: the output is an exact copy of the new frame, and later frames never show the
  pre-cut square.
- Undeclared cut: the scene change detector catches it and the output is an exact copy.
- GPU time at 1920x1080 display / 960x540 render (printed only).

`tests/frame_interpolation_naga.rs` runs every permutation through naga's SPIR-V frontend and validator without
a GPU.
