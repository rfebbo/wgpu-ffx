//! Frame interpolation on a real GPU. Each test skips (passes with a note) when no adapter with the
//! needed features exists.
//!
//! Most run twice: once with SPIR-V translated by naga (what a device without `PASSTHROUGH_SHADERS`
//! gets, e.g. Bevy's default device) and once passed through to the driver.

use wgpu_ffx::{FiContext, FiContextFlags, FiContextInfo, FiDispatchInfo, FiPrepareInfo, FiTransferFunction};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu(passthrough: bool) -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping: no adapter");
        return None;
    };
    let needed = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    if !adapter.features().contains(needed) {
        eprintln!("skipping: adapter lacks {needed:?}");
        return None;
    }
    let mut features = needed
        | (adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::MEMORY_DECORATION_COHERENT));
    if passthrough {
        if !adapter.features().contains(wgpu::Features::PASSTHROUGH_SHADERS) {
            eprintln!("skipping: adapter lacks PASSTHROUGH_SHADERS");
            return None;
        }
        features |= wgpu::Features::PASSTHROUGH_SHADERS;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("frame interpolation test"),
        required_features: features,
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        trace: wgpu::Trace::Off,
    }))
    .expect("device");
    eprintln!("adapter: {:?}, passthrough: {passthrough}", adapter.get_info().name);
    Some(Gpu { device, queue })
}

fn texture(gpu: &Gpu, size: [u32; 2], format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn upload(gpu: &Gpu, texture: &wgpu::Texture, bytes: &[u8], bytes_per_pixel: u32) {
    gpu.queue.write_texture(
        texture.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * bytes_per_pixel),
            rows_per_image: None,
        },
        texture.size(),
    );
}

/// Read an Rgba8Unorm texture back as luminance-ish values in [0, 1] (the mean of r, g and b).
fn read_gray(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<f32> {
    let [width, height] = [texture.width(), texture.height()];
    let row = (width * 4).next_multiple_of(256);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let i = (y * row + x * 4) as usize;
            out.push((data[i] as f32 + data[i + 1] as f32 + data[i + 2] as f32) / (3.0 * 255.0));
        }
    }
    out
}

const BACKGROUND: f32 = 0.1;
const SQUARE: u32 = 32;

/// A frame of the test scene: a white `SQUARE`-sized square at `square_x`, vertically centred, on a
/// dark background, plus its depth (constant) and motion vectors (`-velocity` pixels in x inside the
/// square: FSR's vectors point from the current frame to the previous one).
struct Scene {
    color: Vec<u8>,
    motion_vectors: Vec<f32>,
    depth: Vec<f32>,
}

fn scene(size: [u32; 2], square_x: i32, velocity: f32, background: f32) -> Scene {
    scene_with_depth(size, square_x, velocity, background, 0.5)
}

/// `scene` with the square at `square_depth` (the background stays at 0.5; nearer is smaller).
fn scene_with_depth(size: [u32; 2], square_x: i32, velocity: f32, background: f32, square_depth: f32) -> Scene {
    let [width, height] = size;
    let top = (height - SQUARE) as i32 / 2;
    let mut color = Vec::with_capacity((width * height * 4) as usize);
    let mut motion_vectors = Vec::with_capacity((width * height * 2) as usize);
    let mut depth = Vec::with_capacity((width * height) as usize);
    let bg = (background * 255.0).round() as u8;
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let inside = (square_x..square_x + SQUARE as i32).contains(&x) && (top..top + SQUARE as i32).contains(&y);
            let v = if inside { 255 } else { bg };
            color.extend([v, v, v, 255]);
            motion_vectors.extend([if inside { -velocity } else { 0.0 }, 0.0]);
            depth.push(if inside { square_depth } else { 0.5 });
        }
    }
    Scene { color, motion_vectors, depth }
}

struct Harness {
    gpu: Gpu,
    context: FiContext,
    size: [u32; 2],
    backbuffer: wgpu::Texture,
    depth: wgpu::Texture,
    motion_vectors: wgpu::Texture,
    output: wgpu::Texture,
    frame_id: u64,
}

impl Harness {
    fn new(gpu: Gpu, size: [u32; 2]) -> Self {
        let context = FiContext::new(FiContextInfo {
            device: gpu.device.clone(),
            flags: FiContextFlags::empty(),
            max_render_size: size,
            display_size: size,
            backbuffer_format: wgpu::TextureFormat::Rgba8Unorm,
            output_format: wgpu::TextureFormat::Rgba8Unorm,
        })
        .expect("context");
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
        let backbuffer = texture(&gpu, size, wgpu::TextureFormat::Rgba8Unorm, sampled);
        let depth = texture(&gpu, size, wgpu::TextureFormat::R32Float, sampled);
        let motion_vectors = texture(&gpu, size, wgpu::TextureFormat::Rg32Float, sampled);
        let output = texture(
            &gpu,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            sampled | wgpu::TextureUsages::STORAGE_BINDING,
        );
        Self {
            gpu,
            context,
            size,
            backbuffer,
            depth,
            motion_vectors,
            output,
            frame_id: 0,
        }
    }

    /// Present one frame of the scene and return the interpolated frame before it.
    fn frame(&mut self, scene: &Scene, reset: bool) -> Vec<f32> {
        upload(&self.gpu, &self.backbuffer, &scene.color, 4);
        upload(&self.gpu, &self.motion_vectors, bytemuck::cast_slice(&scene.motion_vectors), 8);
        upload(&self.gpu, &self.depth, bytemuck::cast_slice(&scene.depth), 4);
        let scope = self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.context
            .prepare(
                &mut encoder,
                &FiPrepareInfo {
                    depth: self.depth.clone(),
                    motion_vectors: self.motion_vectors.clone(),
                    render_size: self.size,
                    jitter_offset: [0.0, 0.0],
                    motion_vector_scale: [1.0, 1.0],
                    frame_time_delta: 16.6,
                    camera_near: 0.1,
                    camera_far: 100.0,
                    camera_fov_y: 1.0,
                    view_space_to_meters_factor: 1.0,
                    frame_id: self.frame_id,
                },
            )
            .expect("prepare");
        self.context
            .dispatch(
                &mut encoder,
                &FiDispatchInfo {
                    current_backbuffer: self.backbuffer.clone(),
                    output: self.output.clone(),
                    render_size: self.size,
                    reset,
                    frame_time_delta: 16.6,
                    camera_near: 0.1,
                    camera_far: 100.0,
                    camera_fov_y: 1.0,
                    view_space_to_meters_factor: 1.0,
                    transfer_function: FiTransferFunction::Srgb,
                    min_max_luminance: [0.0, 1.0],
                    interpolation_rect: None,
                    frame_id: self.frame_id,
                },
            )
            .expect("dispatch");
        self.gpu.queue.submit([encoder.finish()]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("wgpu validation error: {error}");
        }
        self.frame_id += 1;
        read_gray(&self.gpu, &self.output)
    }
}

/// With `FI_DUMP=<dir>`, write `image` there as a PGM (for looking at failures).
fn dump(name: &str, image: &[f32], size: [u32; 2]) {
    let Ok(dir) = std::env::var("FI_DUMP") else { return };
    let mut bytes = format!("P5\n{} {}\n255\n", size[0], size[1]).into_bytes();
    bytes.extend(image.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
    std::fs::write(std::path::Path::new(&dir).join(format!("{name}.pgm")), bytes).unwrap();
}

/// Brightness-weighted x centroid of everything brighter than the background, and the bright mass.
fn centroid_x(image: &[f32], size: [u32; 2]) -> (f32, f32) {
    let (mut sum, mut weighted) = (0.0f64, 0.0f64);
    for y in 0..size[1] {
        for x in 0..size[0] {
            let excess = (image[(y * size[0] + x) as usize] - BACKGROUND - 0.02).max(0.0) as f64;
            sum += excess;
            weighted += excess * (x as f64 + 0.5);
        }
    }
    ((weighted / sum.max(1e-9)) as f32, sum as f32)
}

/// Mean value over columns `x0..x1` of the square's rows.
fn mean_columns(image: &[f32], size: [u32; 2], x0: i32, x1: i32) -> f32 {
    let top = (size[1] - SQUARE) / 2;
    let mut sum = 0.0;
    let mut n = 0;
    for y in top + 2..top + SQUARE - 2 {
        for x in x0.max(0)..x1.min(size[0] as i32) {
            sum += image[(y * size[0] + x as u32) as usize];
            n += 1;
        }
    }
    sum / n.max(1) as f32
}

fn smoke(passthrough: bool) {
    let Some(gpu) = gpu(passthrough) else { return };
    let size = [256, 256];
    let mut harness = Harness::new(gpu, size);
    for k in 0..4 {
        let scene = scene(size, 64 + 16 * k, 16.0, BACKGROUND);
        let out = harness.frame(&scene, false);
        assert_eq!(out.len(), 256 * 256);
    }
}

#[test]
fn fi_smoke_naga() {
    smoke(false);
}

#[test]
fn fi_smoke_passthrough() {
    smoke(true);
}

/// The square moves +16 px a frame; once the interpolation is past its startup, every interpolated
/// frame must show it at the midpoint.
///
/// With the square nearer than the background the disocclusion mask knows the 8 px it uncovers were
/// hidden in the previous frame and takes them from the current frame only. With one depth for
/// everything (`square_depth` 0.5) nothing says which surface is in front, so FSR blends the previous
/// (square) and current (background) colour there: an 8 px strip at ~55%, which moves the centroid
/// ~2.2 px back. `old_only_limit` and `centroid_limit` say how much of that the caller accepts.
fn moving_square(passthrough: bool, square_depth: f32, centroid_limit: f32, old_only_limit: f32) {
    let Some(gpu) = gpu(passthrough) else { return };
    let size = [512, 256];
    let mut harness = Harness::new(gpu, size);
    let x0 = 32;
    let mut interpolated_frames = 0;
    let mut failures = Vec::new();
    for k in 0..18 {
        let x = x0 + 16 * k;
        let out = harness.frame(&scene_with_depth(size, x, 16.0, BACKGROUND, square_depth), false);
        dump(&format!("moving_{}_{square_depth}_{k:02}", if passthrough { "pt" } else { "naga" }), &out, size);
        let (cx, mass) = centroid_x(&out, size);
        let expected = (x - 8) as f32 + SQUARE as f32 / 2.0;
        let current = x as f32 + SQUARE as f32 / 2.0;
        let old_only = mean_columns(&out, size, x - 16, x - 8);
        let new_only = mean_columns(&out, size, x + 24, x + 32);
        let middle = mean_columns(&out, size, x - 8 + 4, x + 24 - 4);
        eprintln!(
            "frame {k:2}: centroid x {cx:7.2} (midpoint {expected}, current {current}), mass {mass:7.1}, old-only {old_only:.3}, new-only {new_only:.3}, middle {middle:.3}"
        );
        if k == 0 {
            // First dispatch: a copy of the current frame.
            assert!((cx - current).abs() < 1.0, "frame 0 should be a copy");
            continue;
        }
        if (cx - current).abs() < 1.0 {
            // Still in FSR's startup (copying the current frame); only allowed early on.
            assert!(k <= 8, "frame {k} is still a copy of the current frame");
            continue;
        }
        interpolated_frames += 1;
        if (cx - expected).abs() > centroid_limit {
            failures.push(format!("frame {k}: interpolated square centroid {cx}, expected {expected}"));
        }
        if old_only >= old_only_limit {
            failures.push(format!("frame {k}: ghost at the old position ({old_only})"));
        }
        if new_only >= 0.3 {
            failures.push(format!("frame {k}: ghost at the new position ({new_only})"));
        }
        if middle <= 0.8 {
            failures.push(format!("frame {k}: the square is not solid at the midpoint ({middle})"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(interpolated_frames >= 9, "only {interpolated_frames} frames were interpolated");
}

#[test]
fn fi_moving_square_naga() {
    moving_square(false, 0.3, 2.0, 0.3);
}

#[test]
fn fi_moving_square_constant_depth_naga() {
    moving_square(false, 0.5, 2.5, 0.6);
}

#[test]
fn fi_moving_square_passthrough() {
    moving_square(true, 0.3, 2.0, 0.3);
}

#[test]
fn fi_moving_square_constant_depth_passthrough() {
    moving_square(true, 0.5, 2.5, 0.6);
}

/// A camera cut with `reset`: the output is the new frame, with nothing of the old one smeared in,
/// and the frames after it interpolate the new scene only.
fn camera_cut(passthrough: bool) {
    let Some(gpu) = gpu(passthrough) else { return };
    let size = [512, 256];
    let mut harness = Harness::new(gpu, size);
    for k in 0..12 {
        harness.frame(&scene(size, 32 + 16 * k, 16.0, BACKGROUND), false);
    }
    let before = 32 + 16 * 11;
    // The cut: the square is elsewhere, no motion vectors relate the frames.
    let after = 400;
    let cut = scene(size, after, 0.0, BACKGROUND);
    let out = harness.frame(&cut, true);
    let (cx, _) = centroid_x(&out, size);
    let stale = mean_columns(&out, size, before - 16, before + SQUARE as i32);
    let between = mean_columns(&out, size, before + SQUARE as i32, after);
    eprintln!("cut: centroid {cx:.2}, old square region {stale:.3}, between {between:.3}");
    let max_diff = out
        .iter()
        .zip(cut.color.chunks(4))
        .map(|(o, c)| (o - c[0] as f32 / 255.0).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 2.0 / 255.0, "the reset frame is not a copy of the new frame (max diff {max_diff})");
    assert!(stale < BACKGROUND + 0.05, "the old square smeared into the cut ({stale})");

    // After the cut the square moves left; nothing may appear at the pre-cut position.
    for j in 1..6 {
        let x = after - 16 * j;
        let out = harness.frame(&scene(size, x, -16.0, BACKGROUND), false);
        let (cx, _) = centroid_x(&out, size);
        let stale = mean_columns(&out, size, before - 16, before + SQUARE as i32);
        eprintln!("after cut {j}: centroid {cx:.2}, old square region {stale:.3}");
        assert!(stale < BACKGROUND + 0.05, "frame {j} after the cut shows the pre-cut square ({stale})");
        assert!(cx > (x - 8) as f32 && cx < (x + 16 + SQUARE as i32) as f32, "frame {j} after the cut: centroid {cx}");
    }
}

#[test]
fn fi_camera_cut_naga() {
    camera_cut(false);
}

#[test]
fn fi_camera_cut_passthrough() {
    camera_cut(true);
}

/// A cut without the reset flag (the game missed it): the scene change detector must catch it and
/// copy instead of blending the two scenes.
#[test]
fn fi_scene_change_detected() {
    let Some(gpu) = gpu(false) else { return };
    let size = [512, 256];
    let mut harness = Harness::new(gpu, size);
    for k in 0..12 {
        harness.frame(&scene(size, 32 + 16 * k, 16.0, BACKGROUND), false);
    }
    // A bright scene with the square elsewhere.
    let cut = scene(size, 400, 0.0, 0.8);
    let out = harness.frame(&cut, false);
    let max_diff = out
        .iter()
        .zip(cut.color.chunks(4))
        .map(|(o, c)| (o - c[0] as f32 / 255.0).abs())
        .fold(0.0f32, f32::max);
    eprintln!("undeclared cut: max difference from the new frame {max_diff:.3}");
    assert!(max_diff < 2.0 / 255.0, "the undeclared cut was blended (max diff {max_diff})");
}

/// GPU time of prepare and dispatch at 1920x1080 display / 960x540 render. Prints, asserts nothing
/// about the numbers.
#[test]
fn fi_gpu_time_1080p() {
    for passthrough in [false, true] {
        let Some(gpu) = gpu(passthrough) else { continue };
        if !gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            eprintln!("skipping: no timestamp queries");
            return;
        }
        let display = [1920, 1080];
        let render = [960, 540];
        let mut context = FiContext::new(FiContextInfo {
            device: gpu.device.clone(),
            flags: FiContextFlags::empty(),
            max_render_size: render,
            display_size: display,
            backbuffer_format: wgpu::TextureFormat::Rgba16Float,
            output_format: wgpu::TextureFormat::Rgba16Float,
        })
        .unwrap();
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
        let backbuffer = texture(&gpu, display, wgpu::TextureFormat::Rgba16Float, sampled);
        let output = texture(
            &gpu,
            display,
            wgpu::TextureFormat::Rgba16Float,
            sampled | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let depth = texture(&gpu, render, wgpu::TextureFormat::Depth32Float, sampled);
        let motion_vectors = texture(&gpu, render, wgpu::TextureFormat::Rg16Float, sampled);
        let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let period = gpu.queue.get_timestamp_period() as f64;
        let mut times = Vec::new();
        for frame in 0..40u64 {
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            context
                .prepare(
                    &mut encoder,
                    &FiPrepareInfo {
                        depth: depth.clone(),
                        motion_vectors: motion_vectors.clone(),
                        render_size: render,
                        jitter_offset: [0.0, 0.0],
                        motion_vector_scale: [1.0, 1.0],
                        frame_time_delta: 16.6,
                        camera_near: 0.1,
                        camera_far: 100.0,
                        camera_fov_y: 1.0,
                        view_space_to_meters_factor: 1.0,
                        frame_id: frame,
                    },
                )
                .unwrap();
            context
                .dispatch_with_timestamps(
                    &mut encoder,
                    &FiDispatchInfo {
                        current_backbuffer: backbuffer.clone(),
                        output: output.clone(),
                        render_size: render,
                        reset: false,
                        frame_time_delta: 16.6,
                        camera_near: 0.1,
                        camera_far: 100.0,
                        camera_fov_y: 1.0,
                        view_space_to_meters_factor: 1.0,
                        transfer_function: FiTransferFunction::Srgb,
                        min_max_luminance: [0.0, 1.0],
                        interpolation_rect: None,
                        frame_id: frame,
                    },
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                )
                .unwrap();
            encoder.resolve_query_set(&queries, 0..2, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
            gpu.queue.submit([encoder.finish()]);
            if let Some(error) = pollster::block_on(scope.pop()) {
                panic!("wgpu validation error: {error}");
            }
            readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&readback.slice(..).get_mapped_range().unwrap());
            readback.unmap();
            if frame >= 10 {
                times.push((ticks[1] - ticks[0]) as f64 * period / 1e6);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        eprintln!(
            "passthrough {passthrough}: optical flow + interpolation at 1920x1080 (render 960x540): mean {mean:.3} ms, median {:.3} ms, min {:.3} ms, max {:.3} ms",
            times[times.len() / 2],
            times[0],
            times[times.len() - 1]
        );
    }
}
