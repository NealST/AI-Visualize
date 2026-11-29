//! Instanced renderers for large point clouds and line overlays.
//!
//! Everything is drawn as camera-facing quads: 4 vertices (a triangle strip) x
//! N instances in a single draw call; the vertex shader reads its instance
//! from a storage buffer with `instance_index`. The instance buffers are also
//! writable from compute passes (the GPU graph layout writes positions in place).
//!
//! [`InstancedPipeline`] implements that once; [`PointRenderer`] (`shader.wgsl`)
//! and [`LineRenderer`] (`line.wgsl`) are thin aliases.

use std::marker::PhantomData;

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::gpu_types::{CameraUniform, GpuEdge, GpuNode, LineParams, RenderParams};

pub const POINT_SHADER: &str = include_str!("shader.wgsl");
pub const LINE_SHADER: &str = include_str!("line.wgsl");

/// Billboard point cloud (`GpuNode` instances).
pub type PointRenderer = InstancedPipeline<GpuNode, RenderParams>;
/// Screen-space anti-aliased lines (`GpuEdge` instances).
pub type LineRenderer = InstancedPipeline<GpuEdge, LineParams>;

/// A pipeline drawing `T` instances as quads, with a camera uniform
/// (binding 0), a `P` params uniform (binding 1) and the instance array
/// (binding 2, storage).
pub struct InstancedPipeline<T, P> {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    camera_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    /// Capacity of `instance_buffer`; it is only reallocated when it must grow.
    capacity: u32,
    count: u32,
    /// Largest instance count the device limits allow in one buffer / binding.
    max_instances: u32,
    /// Bumped whenever `instance_buffer` is reallocated (external bind groups must be rebuilt).
    generation: u64,
    _types: PhantomData<(T, P)>,
}

impl<T: Pod, P: Pod + Default> InstancedPipeline<T, P> {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, label: &str, shader_source: &'static str) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout_entries = [
            uniform_entry(0),
            uniform_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<T>() as u64),
                },
                count: None,
            },
        ];
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &layout_entries,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            // No depth buffer: additive blending is order-independent, so
            // 100k+ overlapping translucent instances need no sorting.
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState {
                        // Additive alpha blending: dst += src.rgb * src.a.
                        // Overlaps accumulate light, giving a translucent nebula.
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        // Keep destination alpha untouched (opaque canvas on the web).
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera uniform"),
            contents: bytemuck::bytes_of(&CameraUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params uniform"),
            contents: bytemuck::bytes_of(&P::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let limits = device.limits();
        let max_bytes = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
        let max_instances = u32::try_from(max_bytes / size_of::<T>() as u64).unwrap_or(u32::MAX);

        let capacity = 1;
        let instance_buffer = Self::create_instance_buffer(device, capacity);
        let bind_group = Self::create_bind_group(device, &bind_group_layout, &camera_buffer, &params_buffer, &instance_buffer);

        Self {
            pipeline,
            bind_group_layout,
            bind_group,
            camera_buffer,
            params_buffer,
            instance_buffer,
            capacity,
            count: 0,
            max_instances,
            generation: 0,
            _types: PhantomData,
        }
    }

    /// The instance storage buffer (usable as a compute `read_write` binding).
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.instance_buffer
    }

    /// Changes whenever [`Self::buffer`] is reallocated.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn max_instances(&self) -> u32 {
        self.max_instances
    }

    fn create_instance_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance buffer"),
            size: capacity.max(1) as u64 * size_of::<T>() as u64,
            // COPY_SRC: async readback of compute-written positions.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        params: &wgpu::Buffer,
        instances: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instanced bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instances.as_entire_binding(),
                },
            ],
        })
    }

    /// Replace all instances. `bytemuck::cast_slice` reinterprets the slice as
    /// bytes in place (zero-copy). The GPU buffer grows geometrically and is
    /// reused when large enough. Fails, leaving the current data untouched, if
    /// the device can't hold `instances`.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[T]) -> Result<(), String> {
        let count = u32::try_from(instances.len()).unwrap_or(u32::MAX);
        if count > self.max_instances {
            return Err(format!(
                "{count} instances exceed this GPU's buffer limit of {}",
                self.max_instances
            ));
        }
        if count > self.capacity {
            self.capacity = count.next_power_of_two().clamp(1024, self.max_instances.max(count));
            self.instance_buffer.destroy();
            self.instance_buffer = Self::create_instance_buffer(device, self.capacity);
            self.bind_group = Self::create_bind_group(device, &self.bind_group_layout, &self.camera_buffer, &self.params_buffer, &self.instance_buffer);
            self.generation += 1;
        }
        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));
        }
        self.count = count;
        Ok(())
    }

    pub fn update_uniforms(&self, queue: &wgpu::Queue, camera: &CameraUniform, params: &P) {
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(camera));
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..4, 0..self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_validate() {
        for source in [POINT_SHADER, LINE_SHADER] {
            let module = naga::front::wgsl::parse_str(source).expect("WGSL parse error");
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .expect("WGSL validation error");
            let entries: Vec<_> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
            assert_eq!(entries, ["vs_main", "fs_main"]);
        }
    }
}
