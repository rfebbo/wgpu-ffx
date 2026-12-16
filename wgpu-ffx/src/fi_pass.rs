//! A compute pass built from one of the frame interpolation or optical flow SPIR-V shaders.
//!
//! The upscaler's [`crate::pass::FsrPass`] names every resource through one enum; frame interpolation
//! and optical flow bind many views of the same textures (pyramid levels, ping-pong sets), so each pass
//! here is described by an ordered list of [`Slot`]s instead. Binding `i` of the shader is `slots[i]`:
//! the GLSL passes number their bindings densely in the same order (see the `#define ..._BIND_...`
//! blocks in `shaders/src/{frameinterpolation,opticalflow}`).

use std::{borrow::Cow, num::NonZeroU64};

/// What a binding slot holds, which decides its bind group layout entry.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Slot {
    /// A sampled (or texel-fetched) 2D texture.
    Texture(wgpu::TextureSampleType),
    /// A read-write 2D storage texture.
    Storage(wgpu::TextureFormat),
    /// A storage buffer.
    Buffer { read_only: bool },
    /// A uniform buffer of the given size, bound at an offset into a larger buffer.
    Uniform(u64),
    /// A filtering sampler.
    Sampler,
}

impl Slot {
    pub(crate) const FLOAT: Slot = Slot::Texture(wgpu::TextureSampleType::Float { filterable: true });
    pub(crate) const UNFILTERABLE: Slot = Slot::Texture(wgpu::TextureSampleType::Float { filterable: false });
    pub(crate) const UINT: Slot = Slot::Texture(wgpu::TextureSampleType::Uint);
    pub(crate) const SINT: Slot = Slot::Texture(wgpu::TextureSampleType::Sint);
    pub(crate) const BUFFER_RO: Slot = Slot::Buffer { read_only: true };
    pub(crate) const BUFFER_RW: Slot = Slot::Buffer { read_only: false };

    fn entry(self, binding: u32) -> wgpu::BindGroupLayoutEntry {
        let ty = match self {
            Slot::Texture(sample_type) => wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            Slot::Storage(format) => wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadWrite,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            Slot::Buffer { read_only } => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Slot::Uniform(size) => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(size),
            },
            Slot::Sampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        }
    }
}

/// Create a shader module from SPIR-V: passed straight to the driver when the device allows it
/// (`PASSTHROUGH_SHADERS`), otherwise translated by naga, exactly as [`crate::pass::FsrPass`] does.
pub(crate) fn shader_module(device: &wgpu::Device, label: &str, spirv: &'static [u8]) -> wgpu::ShaderModule {
    assert!(!spirv.is_empty(), "{label}: no SPIR-V was compiled for this permutation");
    if device.features().contains(wgpu::Features::PASSTHROUGH_SHADERS) {
        unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(label),
                entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                    name: Cow::Borrowed("main"),
                    workgroup_size: (0, 0, 0),
                }]),
                spirv: Some(Cow::Borrowed(bytemuck::cast_slice(spirv))),
                dxil: None,
                msl: None,
                hlsl: None,
                glsl: None,
                wgsl: None,
                metallib: None,
            })
        }
    } else {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::SpirV(Cow::Borrowed(bytemuck::cast_slice(spirv))),
        })
    }
}

pub(crate) struct FiPass {
    label: &'static str,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    slots: Vec<Slot>,
}

impl FiPass {
    pub(crate) fn new(device: &wgpu::Device, label: &'static str, spirv: &'static [u8], slots: &[Slot]) -> Self {
        let module = shader_module(device, label, spirv);
        let entries: Vec<_> = slots.iter().enumerate().map(|(i, slot)| slot.entry(i as u32)).collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            label,
            pipeline,
            bgl,
            slots: slots.to_vec(),
        }
    }

    /// Bind `resources` (one per slot, in order) and dispatch `groups` workgroups.
    pub(crate) fn dispatch(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::ComputePass<'_>,
        resources: &[wgpu::BindingResource<'_>],
        groups: [u32; 3],
    ) {
        debug_assert_eq!(resources.len(), self.slots.len(), "{}: wrong number of bindings", self.label);
        let entries: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: resource.clone(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.label),
            layout: &self.bgl,
            entries: &entries,
        });
        if groups.contains(&0) {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }
}

/// A uniform buffer holding several constant blocks, each at its own aligned offset, so one
/// `copy_buffer_to_buffer` per dispatch updates all of them (the optical flow needs a different
/// pyramid level in each of its seven search iterations).
pub(crate) struct UniformSlots {
    pub(crate) buffer: wgpu::Buffer,
    stride: u64,
    count: u64,
}

impl UniformSlots {
    pub(crate) fn new(device: &wgpu::Device, label: &str, max_block_size: u64, count: u64) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let stride = max_block_size.div_ceil(align) * align;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: stride * count,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, stride, count }
    }

    /// Lay `blocks` out at slots `first_slot..` and record the copy into `encoder`.
    pub(crate) fn upload(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        first_slot: u64,
        blocks: &[&[u8]],
    ) {
        use wgpu::util::DeviceExt as _;
        assert!(first_slot + blocks.len() as u64 <= self.count);
        let mut bytes = vec![0u8; (self.stride * blocks.len() as u64) as usize];
        for (i, block) in blocks.iter().enumerate() {
            let start = i * self.stride as usize;
            bytes[start..start + block.len()].copy_from_slice(block);
        }
        let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wgpu-ffx frame interpolation constants staging"),
            contents: &bytes,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        encoder.copy_buffer_to_buffer(&staging, 0, &self.buffer, first_slot * self.stride, bytes.len() as u64);
    }

    pub(crate) fn binding(&self, slot: u64, size: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: slot * self.stride,
            size: NonZeroU64::new(size),
        })
    }
}

pub(crate) fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn texture_2d(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    mip_level_count: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// A view of one mip level.
pub(crate) fn mip_view(texture: &wgpu::Texture, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}
