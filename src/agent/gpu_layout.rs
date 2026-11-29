//! GPU force layout for agent flow graphs (`layout.wgsl`).
//!
//! Node state lives in two storage buffers used ping-pong (one simulation
//! iteration reads A and writes B, the next reads B and writes A). An even
//! number of iterations runs per frame, so the current state is always in A
//! when the `bounds` and `write_*` passes copy normalized positions into the
//! render instance buffers. Per-iteration parameters (the cooling
//! temperature) come from one uniform buffer through dynamic offsets.
//!
//! The CPU only needs positions for labels and picking; it gets them through
//! a low-frequency asynchronous readback of the rendered node buffer.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::flow::{self, FlowGraph};
use crate::gpu_types::GpuNode;
use crate::renderer::{LineRenderer, PointRenderer};

pub const LAYOUT_SHADER: &str = include_str!("layout.wgsl");
const WORKGROUP: u32 = 256;
/// Max simulation iterations per frame while unsettled. Must be even (ping-pong ends in A).
pub const ITERATIONS_PER_FRAME: usize = 8;
const _: () = assert!(ITERATIONS_PER_FRAME.is_multiple_of(2));

/// Iterations per frame for `n` nodes. Repulsion is exact all-pairs (O(n^2)):
/// measured on an Apple M5, one iteration costs ~0.27 ms at 2k nodes and
/// ~1.7 ms at 10k, so larger graphs run fewer iterations per frame (always an
/// even number) to keep rendering smooth; they just settle over more frames.
pub fn iterations_for(n: u32) -> usize {
    match n {
        0..=3_000 => ITERATIONS_PER_FRAME,
        3_001..=8_000 => 4,
        _ => 2,
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct LayoutNode {
    pos: [f32; 3],
    target_x: f32,
    vel: [f32; 3],
    _pad: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct Adj {
    node: u32,
    weight: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct LayoutParams {
    node_count: u32,
    edge_count: u32,
    temperature: f32,
    ideal: f32,
    layer_pull: f32,
    depth_pull: f32,
    center_pull: f32,
    damping: f32,
    target_half_extent: f32,
    _pad: [f32; 3],
}

const _: () = assert!(size_of::<LayoutNode>() == 32);
const _: () = assert!(size_of::<LayoutParams>() == 48);

const READ_IDLE: u8 = 0;
const READ_COPIED: u8 = 1;
const READ_MAPPING: u8 = 2;
const READ_READY: u8 = 3;
const READ_FAILED: u8 = 4;

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn params_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(size_of::<LayoutParams>() as u64),
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Never-empty storage buffer (zero-sized bindings are invalid).
fn storage_buffer<T: Pod>(device: &wgpu::Device, label: &str, data: &[T], extra: wgpu::BufferUsages) -> wgpu::Buffer {
    let zero = [T::zeroed()];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(if data.is_empty() { &zero } else { data }),
        usage: wgpu::BufferUsages::STORAGE | extra,
    })
}

pub struct GpuFlowLayout {
    step_pipeline: wgpu::ComputePipeline,
    bounds_pipeline: wgpu::ComputePipeline,
    write_nodes_pipeline: wgpu::ComputePipeline,
    write_edges_pipeline: wgpu::ComputePipeline,
    out_layout: wgpu::BindGroupLayout,
    /// Ping-pong simulation state; the current state is in `state[0]` between frames.
    state: [wgpu::Buffer; 2],
    params: wgpu::Buffer,
    params_stride: u64,
    bounds: wgpu::Buffer,
    edge_ends: wgpu::Buffer,
    edge_ends_capacity: usize,
    edge_count: u32,
    step_groups: [wgpu::BindGroup; 2],
    bounds_group: wgpu::BindGroup,
    /// Write-out bind group + the render-buffer generations it was built for.
    out_group: Option<(wgpu::BindGroup, (u64, u64, usize))>,
    node_count: u32,
    temperature: f32,
    staging: Option<wgpu::Buffer>,
    read_state: Arc<AtomicU8>,
}

impl GpuFlowLayout {
    pub fn new(device: &wgpu::Device, graph: &FlowGraph) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flow layout"),
            source: wgpu::ShaderSource::Wgsl(LAYOUT_SHADER.into()),
        });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let step_layout = layout(
            "layout step",
            &[params_entry(), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true), storage_entry(4, true)],
        );
        let bounds_layout = layout("layout bounds", &[params_entry(), storage_entry(5, true), storage_entry(6, false)]);
        let out_layout = layout(
            "layout write",
            &[params_entry(), storage_entry(5, true), storage_entry(7, true), storage_entry(8, false), storage_entry(9, true), storage_entry(10, false)],
        );
        let pipeline = |bgl: &wgpu::BindGroupLayout, entry_point: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let target_x = graph.target_x();
        let nodes: Vec<LayoutNode> = graph
            .seeds
            .iter()
            .zip(&target_x)
            .map(|(&pos, &target_x)| LayoutNode {
                pos,
                target_x,
                ..Default::default()
            })
            .collect();
        let (offsets, entries) = graph.adjacency();
        let adj: Vec<Adj> = entries.iter().map(|&(node, weight)| Adj { node, weight }).collect();

        let state = [
            storage_buffer(device, "layout state A", &nodes, wgpu::BufferUsages::COPY_SRC),
            storage_buffer(device, "layout state B", &nodes, wgpu::BufferUsages::empty()),
        ];
        let offsets = storage_buffer(device, "layout adjacency offsets", &offsets, wgpu::BufferUsages::empty());
        let adj = storage_buffer(device, "layout adjacency", &adj, wgpu::BufferUsages::empty());
        let bounds = storage_buffer(device, "layout bounds", &[[0.0f32; 4]; 2], wgpu::BufferUsages::empty());
        let edge_ends = storage_buffer(device, "layout edge ends", &[[0u32; 2]], wgpu::BufferUsages::COPY_DST);

        let alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let params_stride = (size_of::<LayoutParams>() as u64).div_ceil(alignment) * alignment;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layout params"),
            size: params_stride * (ITERATIONS_PER_FRAME as u64 + 1),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_binding = || {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params,
                offset: 0,
                size: wgpu::BufferSize::new(size_of::<LayoutParams>() as u64),
            })
        };
        let step_group = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layout step"),
                layout: &step_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding() },
                    entry(1, src),
                    entry(2, dst),
                    entry(3, &offsets),
                    entry(4, &adj),
                ],
            })
        };
        let step_groups = [step_group(&state[0], &state[1]), step_group(&state[1], &state[0])];
        let bounds_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layout bounds"),
            layout: &bounds_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: params_binding() }, entry(5, &state[0]), entry(6, &bounds)],
        });

        Self {
            step_pipeline: pipeline(&step_layout, "step"),
            bounds_pipeline: pipeline(&bounds_layout, "bounds"),
            write_nodes_pipeline: pipeline(&out_layout, "write_nodes"),
            write_edges_pipeline: pipeline(&out_layout, "write_edges"),
            out_layout,
            state,
            params,
            params_stride,
            bounds,
            edge_ends,
            edge_ends_capacity: 1,
            edge_count: 0,
            step_groups,
            bounds_group,
            out_group: None,
            node_count: nodes.len() as u32,
            temperature: flow::START_TEMPERATURE,
            staging: None,
            read_state: Arc::new(AtomicU8::new(READ_IDLE)),
        }
    }

    pub fn is_settled(&self) -> bool {
        self.temperature <= flow::MIN_TEMPERATURE
    }

    /// Restart the simulation from the current positions.
    pub fn reheat(&mut self) {
        self.temperature = flow::START_TEMPERATURE;
    }

    /// `(from, to)` node indices of the rendered edges, in render-buffer order.
    pub fn set_edge_ends(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, ends: &[[u32; 2]]) {
        if ends.len() > self.edge_ends_capacity {
            self.edge_ends_capacity = ends.len().next_power_of_two();
            self.edge_ends = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("layout edge ends"),
                size: (self.edge_ends_capacity * size_of::<[u32; 2]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.out_group = None;
        }
        if !ends.is_empty() {
            queue.write_buffer(&self.edge_ends, 0, bytemuck::cast_slice(ends));
        }
        self.edge_count = ends.len() as u32;
    }

    fn params(&self, temperature: f32) -> LayoutParams {
        LayoutParams {
            node_count: self.node_count,
            edge_count: self.edge_count,
            temperature,
            ideal: flow::IDEAL_DISTANCE,
            layer_pull: flow::LAYER_PULL,
            depth_pull: flow::DEPTH_PULL,
            center_pull: flow::CENTER_PULL,
            damping: flow::DAMPING,
            target_half_extent: flow::TARGET_HALF_EXTENT,
            _pad: [0.0; 3],
        }
    }

    /// Encode this frame's simulation iterations (if still moving) and the
    /// write-out of normalized positions into the render instance buffers.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        nodes: &PointRenderer,
        edges: &LineRenderer,
    ) {
        if self.node_count == 0 {
            return;
        }
        let iterations = if self.is_settled() { 0 } else { iterations_for(self.node_count) };
        let mut slots = vec![0u8; self.params_stride as usize * (ITERATIONS_PER_FRAME + 1)];
        let mut write_slot = |slot: usize, p: LayoutParams| {
            let at = slot * self.params_stride as usize;
            slots[at..at + size_of::<LayoutParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        };
        for k in 0..iterations {
            write_slot(k, self.params(self.temperature));
            self.temperature *= flow::COOLING;
        }
        let out_slot = ITERATIONS_PER_FRAME;
        write_slot(out_slot, self.params(self.temperature));
        queue.write_buffer(&self.params, 0, &slots);

        let key = (nodes.generation(), edges.generation(), self.edge_ends_capacity);
        if self.out_group.as_ref().is_none_or(|(_, k)| *k != key) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layout write"),
                layout: &self.out_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.params,
                            offset: 0,
                            size: wgpu::BufferSize::new(size_of::<LayoutParams>() as u64),
                        }),
                    },
                    entry(5, &self.state[0]),
                    entry(7, &self.bounds),
                    entry(8, nodes.buffer()),
                    entry(9, &self.edge_ends),
                    entry(10, edges.buffer()),
                ],
            });
            self.out_group = Some((group, key));
        }

        let groups = |count: u32| count.div_ceil(WORKGROUP);
        let offset = |slot: usize| (slot as u64 * self.params_stride) as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flow layout"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.step_pipeline);
        for k in 0..iterations {
            pass.set_bind_group(0, &self.step_groups[k % 2], &[offset(k)]);
            pass.dispatch_workgroups(groups(self.node_count), 1, 1);
        }
        pass.set_pipeline(&self.bounds_pipeline);
        pass.set_bind_group(0, &self.bounds_group, &[offset(out_slot)]);
        pass.dispatch_workgroups(1, 1, 1);
        let out_group = &self.out_group.as_ref().expect("built above").0;
        pass.set_pipeline(&self.write_nodes_pipeline);
        pass.set_bind_group(0, out_group, &[offset(out_slot)]);
        pass.dispatch_workgroups(groups(self.node_count.min(nodes.count())), 1, 1);
        let edge_count = self.edge_count.min(edges.count());
        if edge_count > 0 {
            pass.set_pipeline(&self.write_edges_pipeline);
            pass.set_bind_group(0, out_group, &[offset(out_slot)]);
            pass.dispatch_workgroups(groups(edge_count), 1, 1);
        }
    }

    /// Copy the rendered node positions for CPU use (labels / picking), if no
    /// readback is in flight. Call [`Self::after_submit`] after submitting `encoder`.
    pub fn request_readback(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, nodes: &PointRenderer) -> bool {
        if self.read_state.load(Ordering::Acquire) != READ_IDLE || nodes.count() == 0 {
            return false;
        }
        let size = nodes.count() as u64 * size_of::<GpuNode>() as u64;
        if self.staging.as_ref().is_none_or(|s| s.size() < size) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("layout readback"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let staging = self.staging.as_ref().expect("created above");
        encoder.copy_buffer_to_buffer(nodes.buffer(), 0, staging, 0, size);
        self.read_state.store(READ_COPIED, Ordering::Release);
        true
    }

    /// Start mapping a readback copied by the just-submitted commands.
    pub fn after_submit(&mut self) {
        if self.read_state.load(Ordering::Acquire) != READ_COPIED {
            return;
        }
        let Some(staging) = &self.staging else { return };
        self.read_state.store(READ_MAPPING, Ordering::Release);
        let state = self.read_state.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            state.store(if result.is_ok() { READ_READY } else { READ_FAILED }, Ordering::Release);
        });
    }

    /// Positions from a completed readback (render space), if one is ready.
    /// Native backends need `device.poll` to deliver map callbacks; the
    /// browser delivers them from its event loop.
    pub fn take_positions(&mut self, device: &wgpu::Device, count: usize) -> Option<Vec<[f32; 3]>> {
        let _ = device.poll(wgpu::PollType::Poll);
        match self.read_state.load(Ordering::Acquire) {
            READ_READY => {
                let staging = self.staging.as_ref()?;
                let bytes = count * size_of::<GpuNode>();
                let positions = staging.get_mapped_range(..bytes as u64).ok().map(|view| {
                    bytemuck::pod_collect_to_vec::<u8, GpuNode>(&view).into_iter().map(|n| n.position).collect()
                });
                staging.unmap();
                self.read_state.store(READ_IDLE, Ordering::Release);
                positions
            }
            READ_FAILED => {
                self.read_state.store(READ_IDLE, Ordering::Release);
                None
            }
            _ => None,
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::agent::flow::{END_FAILED, END_OK, FlowStyle, START, TARGET_HALF_EXTENT, normalize};
    use crate::gpu_types::GpuEdge;
    use crate::renderer::{LINE_SHADER, POINT_SHADER};

    #[test]
    fn layout_shader_validates() {
        let module = naga::front::wgsl::parse_str(LAYOUT_SHADER).expect("WGSL parse error");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("WGSL validation error");
        let entries: Vec<_> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(entries, ["step", "bounds", "write_nodes", "write_edges"]);
    }

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = limits.max_storage_buffers_per_shader_stage.max(6);
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits.using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .ok()
    }

    fn read_buffer<T: Pod>(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, count: usize) -> Vec<T> {
        let size = (count * size_of::<T>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll failed");
        let out = bytemuck::pod_collect_to_vec(&staging.get_mapped_range(..).expect("mapped"));
        staging.unmap();
        out
    }

    /// Runs the real compute pipeline. Skips when no GPU adapter is available (CI).
    #[test]
    fn gpu_layout_converges_into_layers_and_feeds_render_buffers() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let traces = crate::agent::simulate::simulate(120, 5);
        let graph = FlowGraph::build(&traces);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut points = PointRenderer::new(&device, format, "test nodes", POINT_SHADER);
        let mut lines = LineRenderer::new(&device, format, "test edges", LINE_SHADER);
        let (nodes, edges, ends) = graph.geometry(FlowStyle::default(), &normalize(&graph.seeds));
        points.upload(&device, &queue, &nodes).unwrap();
        lines.upload(&device, &queue, &edges).unwrap();

        let mut layout = GpuFlowLayout::new(&device, &graph);
        layout.set_edge_ends(&device, &queue, &ends);
        let mut frames = 0;
        while !layout.is_settled() {
            let mut encoder = device.create_command_encoder(&Default::default());
            layout.encode(&device, &queue, &mut encoder, &points, &lines);
            queue.submit([encoder.finish()]);
            frames += 1;
            assert!(frames < 200, "layout must settle");
        }
        // One more frame through the async readback path used by the app.
        let mut encoder = device.create_command_encoder(&Default::default());
        layout.encode(&device, &queue, &mut encoder, &points, &lines);
        assert!(layout.request_readback(&device, &mut encoder, &points));
        queue.submit([encoder.finish()]);
        layout.after_submit();
        let mut positions = None;
        for _ in 0..100 {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            positions = layout.take_positions(&device, nodes.len());
            if positions.is_some() {
                break;
            }
        }
        let positions = positions.expect("readback delivered");

        assert_eq!(positions.len(), graph.nodes.len());
        assert!(positions.iter().flatten().all(|v| v.is_finite() && v.abs() <= TARGET_HALF_EXTENT + 1e-2));
        let x = |n: usize| positions[n][0];
        let end_x = x(END_OK).max(x(END_FAILED));
        assert!((3..graph.nodes.len()).all(|n| x(START) < x(n) && x(n) < end_x), "layers must read left to right");
        // The layout moved the nodes away from their seeds.
        assert_ne!(positions, normalize(&graph.seeds));

        // Edge endpoints were rewritten on the GPU to match the nodes.
        let rendered: Vec<GpuEdge> = read_buffer(&device, &queue, lines.buffer(), edges.len());
        for (e, [from, to]) in rendered.iter().zip(&ends) {
            assert_eq!((e.end, e.start), (positions[*from as usize], positions[*to as usize]));
        }
    }

    /// `cargo test --release --lib bench_gpu_layout -- --ignored --nocapture`
    #[test]
    #[ignore = "GPU benchmark"]
    fn bench_gpu_layout() {
        use crate::agent::flow::{FlowEdge, FlowNode};
        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        for n in [2_000usize, 10_000, 50_000] {
            let mut rng = crate::dataset::Rng::new(n as u64);
            let nodes: Vec<FlowNode> = (0..n).map(|i| FlowNode { name: format!("n{i}"), layer: (i % 25) as u32, ..Default::default() }).collect();
            let edges: Vec<FlowEdge> = (0..n * 2)
                .map(|_| FlowEdge { from: (rng.next_u64() % n as u64) as usize, to: (rng.next_u64() % n as u64) as usize, count: 1 + (rng.next_u64() % 50) as u32, failed_runs: 0 })
                .collect();
            let seeds = (0..n).map(|_| [rng.gaussian() * 50.0, rng.gaussian() * 50.0, rng.gaussian() * 10.0]).collect();
            let graph = FlowGraph { nodes, edges, paths: Vec::new(), seeds };
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let mut points = PointRenderer::new(&device, format, "bench nodes", POINT_SHADER);
            let mut lines = LineRenderer::new(&device, format, "bench edges", LINE_SHADER);
            let (gn, ge, ends) = graph.geometry(FlowStyle::default(), &normalize(&graph.seeds));
            points.upload(&device, &queue, &gn).unwrap();
            lines.upload(&device, &queue, &ge).unwrap();
            let mut layout = GpuFlowLayout::new(&device, &graph);
            layout.set_edge_ends(&device, &queue, &ends);
            let frame = |layout: &mut GpuFlowLayout| {
                let mut encoder = device.create_command_encoder(&Default::default());
                layout.encode(&device, &queue, &mut encoder, &points, &lines);
                queue.submit([encoder.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            };
            frame(&mut layout); // warm-up (pipeline creation, first dispatch)
            let frames = 10;
            let t0 = std::time::Instant::now();
            for _ in 0..frames {
                frame(&mut layout);
            }
            let iterations = iterations_for(n as u32);
            let frame_ms = t0.elapsed().as_secs_f64() * 1e3 / frames as f64;
            println!(
                "{n:>6} nodes, {:>6} edges: {:.3} ms / iteration, {iterations} per frame = {frame_ms:.2} ms / frame",
                graph.edges.len(),
                frame_ms / iterations as f64
            );
        }
    }
}
