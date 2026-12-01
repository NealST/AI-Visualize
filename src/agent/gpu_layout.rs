//! GPU force layout for agent flow graphs (`layout.wgsl`).
//!
//! Repulsion is exact all-pairs (tiled n-body) for graphs up to
//! [`EXACT_LIMIT`] nodes and a Barnes-Hut-style grid-pyramid approximation
//! above that, which costs O(n) per iteration instead of O(n^2).
//!
//! Node state lives in two storage buffers used ping-pong (one simulation
//! iteration reads the current buffer and writes the other); the `bounds` and
//! `write_*` passes then copy normalized positions from whichever buffer is
//! current into the render instance buffers. Per-iteration parameters (the cooling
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
/// Max simulation iterations per frame while unsettled.
pub const ITERATIONS_PER_FRAME: usize = 8;
/// Above this many nodes repulsion uses the grid pyramid instead of exact all-pairs.
pub const EXACT_LIMIT: u32 = 4_096;
/// Max pyramid levels (fine grid 64 -> 32 -> 16 -> 8 -> 4).
const MAX_LEVELS: usize = 8;
/// Coarsest pyramid level resolution.
const TOP_GRID: u32 = 4;
/// Cells per prefix-scan block (`SCAN_BLOCK` in layout.wgsl).
const SCAN_BLOCK: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepulsionMode {
    /// All pairs, tiled through workgroup memory.
    Exact,
    /// Barnes-Hut-style grid pyramid with `grid_size`^3 fine cells.
    Grid { grid_size: u32 },
}

impl RepulsionMode {
    /// Fastest accurate choice per size (see `bench_gpu_layout`): finer grids
    /// for bigger graphs keep near-field cells small.
    pub fn for_nodes(n: u32) -> Self {
        if n <= EXACT_LIMIT {
            Self::Exact
        } else if n <= 12_000 {
            Self::Grid { grid_size: 32 }
        } else if n <= 60_000 {
            Self::Grid { grid_size: 64 }
        } else {
            Self::Grid { grid_size: 128 }
        }
    }

    fn grid_size(self) -> u32 {
        match self {
            Self::Exact => TOP_GRID,
            Self::Grid { grid_size } => grid_size,
        }
    }
}

/// Iterations per frame, chosen so one frame's layout work stays within
/// ~4-8 ms on an Apple M5 (see `bench_gpu_layout`) up to 60k nodes; bigger
/// graphs run one iteration per frame and simply settle over more frames.
pub fn iterations_for(n: u32) -> usize {
    if n <= 3_000 {
        ITERATIONS_PER_FRAME
    } else if n <= 30_000 {
        4
    } else if n <= 60_000 {
        2
    } else {
        1
    }
}

/// Pyramid level sizes (cells per axis), fine to coarse, and their offsets in `levels`.
fn pyramid(grid_size: u32) -> (Vec<u32>, Vec<u32>, u64) {
    let mut sizes = Vec::new();
    let mut size = grid_size;
    while size >= TOP_GRID && sizes.len() < MAX_LEVELS {
        sizes.push(size);
        size /= 2;
    }
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut total = 0u64;
    for &s in &sizes {
        offsets.push(total as u32);
        total += (s as u64).pow(3);
    }
    (sizes, offsets, total)
}

/// Simulation constants (overridable in tests to isolate forces).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Physics {
    pub layer_pull: f32,
    pub depth_pull: f32,
    pub center_pull: f32,
    pub damping: f32,
}

impl Default for Physics {
    fn default() -> Self {
        Self {
            layer_pull: flow::LAYER_PULL,
            depth_pull: flow::DEPTH_PULL,
            center_pull: flow::CENTER_PULL,
            damping: flow::DAMPING,
        }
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
    grid_size: u32,
    level_count: u32,
    coarsen_level: u32,
    level_offsets: [u32; 8],
}

const _: () = assert!(size_of::<LayoutNode>() == 32);
const _: () = assert!(size_of::<LayoutParams>() == 80);

// Uniform slots (dynamic offsets): one per iteration, one per pyramid level
// build, one for bounds / write-out.
const COARSEN_SLOT: usize = ITERATIONS_PER_FRAME;
const OUT_SLOT: usize = COARSEN_SLOT + MAX_LEVELS;
const PARAM_SLOTS: usize = OUT_SLOT + 1;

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

/// Compute pipelines of the grid-pyramid build, in dispatch order.
struct GridPipelines {
    clear: wgpu::ComputePipeline,
    bin: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_totals: wgpu::ComputePipeline,
    scan_apply: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    level0: wgpu::ComputePipeline,
    coarsen: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
}

pub struct GpuFlowLayout {
    step_pipeline: wgpu::ComputePipeline,
    grid: GridPipelines,
    mode: RepulsionMode,
    level_sizes: Vec<u32>,
    level_offsets: Vec<u32>,
    /// Grid build bind groups reading state A / state B.
    build_groups: [wgpu::BindGroup; 2],
    pub(crate) physics: Physics,
    /// Test hook: fixed iterations per frame (must be even).
    pub(crate) iterations_override: Option<usize>,
    bounds_pipeline: wgpu::ComputePipeline,
    write_nodes_pipeline: wgpu::ComputePipeline,
    write_edges_pipeline: wgpu::ComputePipeline,
    out_layout: wgpu::BindGroupLayout,
    /// Ping-pong simulation state.
    state: [wgpu::Buffer; 2],
    /// Index of the buffer holding the current state.
    current: usize,
    params: wgpu::Buffer,
    params_stride: u64,
    bounds: wgpu::Buffer,
    edge_ends: wgpu::Buffer,
    edge_ends_capacity: usize,
    edge_count: u32,
    step_groups: [wgpu::BindGroup; 2],
    /// Bounds pass reading state A / state B.
    bounds_groups: [wgpu::BindGroup; 2],
    /// Write-out bind group + the render-buffer generations it was built for.
    out_groups: Option<([wgpu::BindGroup; 2], (u64, u64, usize))>,
    node_count: u32,
    temperature: f32,
    staging: Option<wgpu::Buffer>,
    read_state: Arc<AtomicU8>,
}

impl GpuFlowLayout {
    pub fn new(device: &wgpu::Device, graph: &FlowGraph) -> Self {
        Self::with_mode(device, graph, RepulsionMode::for_nodes(graph.nodes.len() as u32))
    }

    pub fn with_mode(device: &wgpu::Device, graph: &FlowGraph, mode: RepulsionMode) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flow layout"),
            source: wgpu::ShaderSource::Wgsl(LAYOUT_SHADER.into()),
        });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let step_layout = layout(
            "layout step",
            &[
                params_entry(),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(7, true),
                storage_entry(11, true),
                storage_entry(12, true),
            ],
        );
        let build_layout = layout(
            "layout grid build",
            &[params_entry(), storage_entry(5, true), storage_entry(7, true), storage_entry(13, false), storage_entry(14, false), storage_entry(15, false)],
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
            storage_buffer(device, "layout state B", &nodes, wgpu::BufferUsages::COPY_SRC),
        ];
        let offsets = storage_buffer(device, "layout adjacency offsets", &offsets, wgpu::BufferUsages::empty());
        let adj = storage_buffer(device, "layout adjacency", &adj, wgpu::BufferUsages::empty());
        let bounds = storage_buffer(device, "layout bounds", &[[0.0f32; 4]; 2], wgpu::BufferUsages::empty());
        let edge_ends = storage_buffer(device, "layout edge ends", &[[0u32; 2]], wgpu::BufferUsages::COPY_DST);

        // Grid pyramid buffers (minimal when the exact kernel is used).
        let (level_sizes, level_offsets, level_cells) = pyramid(mode.grid_size());
        let cells = (mode.grid_size() as u64).pow(3);
        let zeroed = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let atomics = zeroed("layout grid atomics", (5 * cells + cells.div_ceil(SCAN_BLOCK as u64)) * 4);
        let index_data = zeroed("layout grid index", (cells + 1 + 2 * nodes.len() as u64) * 4);
        let levels = zeroed("layout grid levels", level_cells * 16);

        let alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let params_stride = (size_of::<LayoutParams>() as u64).div_ceil(alignment) * alignment;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layout params"),
            size: params_stride * PARAM_SLOTS as u64,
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
                    entry(7, &bounds),
                    entry(11, &index_data),
                    entry(12, &levels),
                ],
            })
        };
        let step_groups = [step_group(&state[0], &state[1]), step_group(&state[1], &state[0])];
        let build_group = |current: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layout grid build"),
                layout: &build_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding() },
                    entry(5, current),
                    entry(7, &bounds),
                    entry(13, &atomics),
                    entry(14, &index_data),
                    entry(15, &levels),
                ],
            })
        };
        let build_groups = [build_group(&state[0]), build_group(&state[1])];
        let bounds_group = |current: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layout bounds"),
                layout: &bounds_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: params_binding() }, entry(5, current), entry(6, &bounds)],
            })
        };
        let bounds_groups = [bounds_group(&state[0]), bounds_group(&state[1])];

        Self {
            step_pipeline: pipeline(&step_layout, "step"),
            grid: GridPipelines {
                clear: pipeline(&build_layout, "grid_clear"),
                bin: pipeline(&build_layout, "grid_bin"),
                scan_blocks: pipeline(&build_layout, "grid_scan_blocks"),
                scan_totals: pipeline(&build_layout, "grid_scan_totals"),
                scan_apply: pipeline(&build_layout, "grid_scan_apply"),
                scatter: pipeline(&build_layout, "grid_scatter"),
                level0: pipeline(&build_layout, "grid_level0"),
                coarsen: pipeline(&build_layout, "grid_coarsen"),
                step: pipeline(&step_layout, "step_grid"),
            },
            mode,
            level_sizes,
            level_offsets,
            build_groups,
            physics: Physics::default(),
            iterations_override: None,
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
            bounds_groups,
            out_groups: None,
            current: 0,
            node_count: nodes.len() as u32,
            temperature: flow::START_TEMPERATURE,
            staging: None,
            read_state: Arc::new(AtomicU8::new(READ_IDLE)),
        }
    }

    pub fn mode(&self) -> RepulsionMode {
        self.mode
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
            self.out_groups = None;
        }
        if !ends.is_empty() {
            queue.write_buffer(&self.edge_ends, 0, bytemuck::cast_slice(ends));
        }
        self.edge_count = ends.len() as u32;
    }

    fn params(&self, temperature: f32, coarsen_level: u32) -> LayoutParams {
        let mut level_offsets = [0u32; 8];
        level_offsets[..self.level_offsets.len()].copy_from_slice(&self.level_offsets);
        LayoutParams {
            node_count: self.node_count,
            edge_count: self.edge_count,
            temperature,
            ideal: flow::IDEAL_DISTANCE,
            layer_pull: self.physics.layer_pull,
            depth_pull: self.physics.depth_pull,
            center_pull: self.physics.center_pull,
            damping: self.physics.damping,
            target_half_extent: flow::TARGET_HALF_EXTENT,
            grid_size: self.mode.grid_size(),
            level_count: self.level_sizes.len() as u32,
            coarsen_level,
            level_offsets,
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
        let iterations = if self.is_settled() {
            0
        } else {
            self.iterations_override.unwrap_or_else(|| iterations_for(self.node_count))
        };
        debug_assert!(iterations <= ITERATIONS_PER_FRAME);
        let mut slots = vec![0u8; self.params_stride as usize * PARAM_SLOTS];
        let mut write_slot = |slot: usize, p: LayoutParams| {
            let at = slot * self.params_stride as usize;
            slots[at..at + size_of::<LayoutParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        };
        let out_slot = OUT_SLOT;
        let start_temperature = self.temperature;
        for k in 0..iterations {
            write_slot(k, self.params(self.temperature, 0));
            self.temperature *= flow::COOLING;
        }
        for l in 1..self.level_sizes.len() {
            write_slot(COARSEN_SLOT + l, self.params(start_temperature, l as u32));
        }
        write_slot(out_slot, self.params(self.temperature, 0));
        queue.write_buffer(&self.params, 0, &slots);

        let key = (nodes.generation(), edges.generation(), self.edge_ends_capacity);
        if self.out_groups.as_ref().is_none_or(|(_, k)| *k != key) {
            let group = |current: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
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
                        entry(5, current),
                        entry(7, &self.bounds),
                        entry(8, nodes.buffer()),
                        entry(9, &self.edge_ends),
                        entry(10, edges.buffer()),
                    ],
                })
            };
            self.out_groups = Some(([group(&self.state[0]), group(&self.state[1])], key));
        }

        let groups = |count: u32| count.div_ceil(WORKGROUP);
        let offset = |slot: usize| (slot as u64 * self.params_stride) as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flow layout"),
            timestamp_writes: None,
        });
        let grid = matches!(self.mode, RepulsionMode::Grid { .. });
        if grid && iterations > 0 {
            // The grid cube comes from the bounds of the frame's starting state.
            pass.set_pipeline(&self.bounds_pipeline);
            pass.set_bind_group(0, &self.bounds_groups[self.current], &[offset(out_slot)]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let cells = self.mode.grid_size().pow(3);
        for k in 0..iterations {
            if grid {
                let build = &self.build_groups[self.current];
                let mut run = |pipeline: &wgpu::ComputePipeline, slot: usize, threads: u32| {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, build, &[offset(slot)]);
                    pass.dispatch_workgroups(groups(threads), 1, 1);
                };
                run(&self.grid.clear, out_slot, 5 * cells);
                run(&self.grid.bin, out_slot, self.node_count);
                run(&self.grid.scan_blocks, out_slot, cells.div_ceil(SCAN_BLOCK) * WORKGROUP);
                run(&self.grid.scan_totals, out_slot, 1);
                run(&self.grid.scan_apply, out_slot, cells);
                run(&self.grid.scatter, out_slot, self.node_count);
                run(&self.grid.level0, out_slot, cells);
                for (l, size) in self.level_sizes.iter().enumerate().skip(1) {
                    run(&self.grid.coarsen, COARSEN_SLOT + l, size.pow(3));
                }
                pass.set_pipeline(&self.grid.step);
            } else {
                pass.set_pipeline(&self.step_pipeline);
            }
            pass.set_bind_group(0, &self.step_groups[self.current], &[offset(k)]);
            pass.dispatch_workgroups(groups(self.node_count), 1, 1);
            self.current ^= 1;
        }
        pass.set_pipeline(&self.bounds_pipeline);
        pass.set_bind_group(0, &self.bounds_groups[self.current], &[offset(out_slot)]);
        pass.dispatch_workgroups(1, 1, 1);
        let out_group = &self.out_groups.as_ref().expect("built above").0[self.current];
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
    fn layout_shader_validates_and_pyramid_is_consistent() {
        assert_eq!(pyramid(64).0, [64, 32, 16, 8, 4]);
        assert_eq!(pyramid(32), (vec![32, 16, 8, 4], vec![0, 32_768, 36_864, 37_376], 37_440));
        assert_eq!(RepulsionMode::for_nodes(100), RepulsionMode::Exact);
        assert_eq!(RepulsionMode::for_nodes(200_000), RepulsionMode::Grid { grid_size: 128 });
        assert!((0..300_000).step_by(997).all(|n| (1..=ITERATIONS_PER_FRAME).contains(&iterations_for(n))));

        let module = naga::front::wgsl::parse_str(LAYOUT_SHADER).expect("WGSL parse error");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("WGSL validation error");
        let entries: Vec<_> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            entries,
            [
                "step", "bounds", "write_nodes", "write_edges", "grid_clear", "grid_bin", "grid_scan_blocks", "grid_scan_totals",
                "grid_scan_apply", "grid_scatter", "grid_level0", "grid_coarsen", "step_grid"
            ]
        );
    }

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        // Same storage-buffer limit the app requests (layout passes bind up to 7).
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = adapter.limits().max_storage_buffers_per_shader_stage;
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

    /// Runs the real compute pipeline in both repulsion modes. Skips when no
    /// GPU adapter is available (CI).
    #[test]
    fn gpu_layout_converges_into_layers_and_feeds_render_buffers() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        for mode in [RepulsionMode::Exact, RepulsionMode::Grid { grid_size: 32 }] {
            converges(&device, &queue, mode);
        }
    }

    fn converges(device: &wgpu::Device, queue: &wgpu::Queue, mode: RepulsionMode) {
        let (device, queue) = (device.clone(), queue.clone());
        let traces = crate::agent::simulate::simulate(120, 5);
        let graph = FlowGraph::build(&traces);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut points = PointRenderer::new(&device, format, "test nodes", POINT_SHADER);
        let mut lines = LineRenderer::new(&device, format, "test edges", LINE_SHADER);
        let (nodes, edges, ends) = graph.geometry(FlowStyle::default(), &normalize(&graph.seeds));
        points.upload(&device, &queue, &nodes).unwrap();
        lines.upload(&device, &queue, &edges).unwrap();

        let mut layout = GpuFlowLayout::with_mode(&device, &graph, mode);
        assert_eq!(layout.mode(), mode);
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
        assert!((3..graph.nodes.len()).all(|n| x(START) < x(n) && x(n) < end_x), "{mode:?}: layers must read left to right");
        // The layout moved the nodes away from their seeds.
        assert_ne!(positions, normalize(&graph.seeds));

        // Edge endpoints were rewritten on the GPU to match the nodes.
        let rendered: Vec<GpuEdge> = read_buffer(&device, &queue, lines.buffer(), edges.len());
        for (e, [from, to]) in rendered.iter().zip(&ends) {
            assert_eq!((e.end, e.start), (positions[*from as usize], positions[*to as usize]));
        }
    }

    /// Graph without edges: only repulsion acts once the pulls are zeroed.
    fn point_cloud(n: usize, seed: u64, clustered: bool) -> FlowGraph {
        use crate::agent::flow::FlowNode;
        let mut rng = crate::dataset::Rng::new(seed);
        // Dense clusters plus a uniform background: both near- and far-field matter.
        let centers: Vec<[f32; 3]> = (0..12).map(|_| [rng.gaussian() * 120.0, rng.gaussian() * 120.0, rng.gaussian() * 40.0]).collect();
        let seeds = (0..n)
            .map(|i| {
                if !clustered || i % 4 == 0 {
                    [rng.gaussian() * 200.0, rng.gaussian() * 200.0, rng.gaussian() * 60.0]
                } else {
                    let c = centers[i % centers.len()];
                    [c[0] + rng.gaussian() * 12.0, c[1] + rng.gaussian() * 12.0, c[2] + rng.gaussian() * 6.0]
                }
            })
            .collect();
        let nodes = (0..n).map(|i| FlowNode { name: format!("n{i}"), ..Default::default() }).collect();
        FlowGraph { nodes, edges: Vec::new(), paths: Vec::new(), seeds }
    }

    /// Displacement from the seeds after one iteration of pure repulsion
    /// (no damping or speed cap, so displacement = 0.02 x force).
    fn repulsion_displacement(device: &wgpu::Device, queue: &wgpu::Queue, graph: &FlowGraph, mode: RepulsionMode) -> Vec<[f32; 3]> {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let points = PointRenderer::new(device, format, "acc nodes", POINT_SHADER);
        let lines = LineRenderer::new(device, format, "acc edges", LINE_SHADER);
        let mut layout = GpuFlowLayout::with_mode(device, graph, mode);
        layout.physics = Physics { layer_pull: 0.0, depth_pull: 0.0, center_pull: 0.0, damping: 0.0 };
        layout.temperature = 1e9; // no displacement cap
        layout.iterations_override = Some(1);
        let mut encoder = device.create_command_encoder(&Default::default());
        layout.encode(device, queue, &mut encoder, &points, &lines);
        queue.submit([encoder.finish()]);
        assert_eq!(layout.current, 1);
        let state: Vec<LayoutNode> = read_buffer(device, queue, &layout.state[layout.current], graph.nodes.len());
        state.iter().zip(&graph.seeds).map(|(s, p)| std::array::from_fn(|a| s.pos[a] - p[a])).collect()
    }

    /// The grid pyramid must track exact all-pairs repulsion closely.
    #[test]
    fn grid_repulsion_matches_exact() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU adapter available; skipping");
            return;
        };
        let len = |v: &[f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // Grid sizes as chosen by `RepulsionMode::for_nodes` must be accurate on
        // layout-like (uniform) clouds; 64^3 and up also on extreme clusters
        // (dense blobs far tighter than a layout ever leaves them).
        for (clustered, grid_size) in [(false, 32), (false, 64), (false, 128), (true, 64), (true, 128)] {
        let graph = point_cloud(20_000, 9, clustered);
        let exact = repulsion_displacement(&device, &queue, &graph, RepulsionMode::Exact);
            let approx = repulsion_displacement(&device, &queue, &graph, RepulsionMode::Grid { grid_size });
            let mut errors: Vec<f32> = exact
                .iter()
                .zip(&approx)
                .map(|(e, a)| len(&std::array::from_fn(|k| a[k] - e[k])) / len(e).max(1e-6))
                .collect();
            errors.sort_by(f32::total_cmp);
            let q = |p: f64| errors[((errors.len() - 1) as f64 * p) as usize];
            println!("clustered {clustered} grid {grid_size}: relative error p50 {:.4}  p90 {:.4}  p99 {:.4}", q(0.5), q(0.9), q(0.99));
            assert!(q(0.5) < 0.02 && q(0.9) < 0.03 && q(0.99) < 0.06, "clustered {clustered} grid {grid_size}");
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
        for n in [5_000usize, 20_000, 50_000, 100_000, 200_000] {
            let mut rng = crate::dataset::Rng::new(n as u64);
            let nodes: Vec<FlowNode> = (0..n).map(|i| FlowNode { name: format!("n{i}"), layer: (i % 25) as u32, ..Default::default() }).collect();
            let edges: Vec<FlowEdge> = (0..n * 2)
                .map(|_| FlowEdge { from: (rng.next_u64() % n as u64) as usize, to: (rng.next_u64() % n as u64) as usize, count: 1 + (rng.next_u64() % 50) as u32, failed_runs: 0 })
                .collect();
            // Layout-like density: neighbors roughly IDEAL_DISTANCE apart.
            let spread = flow::IDEAL_DISTANCE * 0.5 * (n as f32).sqrt();
            let seeds = (0..n).map(|_| [rng.gaussian() * spread, rng.gaussian() * spread, rng.gaussian() * spread * 0.3]).collect();
            let graph = FlowGraph { nodes, edges, paths: Vec::new(), seeds };
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let mut points = PointRenderer::new(&device, format, "bench nodes", POINT_SHADER);
            let mut lines = LineRenderer::new(&device, format, "bench edges", LINE_SHADER);
            let (gn, ge, ends) = graph.geometry(FlowStyle::default(), &normalize(&graph.seeds));
            points.upload(&device, &queue, &gn).unwrap();
            lines.upload(&device, &queue, &ge).unwrap();
            let mut modes = vec![RepulsionMode::Grid { grid_size: 32 }, RepulsionMode::Grid { grid_size: 64 }, RepulsionMode::Grid { grid_size: 128 }];
            if n <= 50_000 {
                modes.insert(0, RepulsionMode::Exact);
            }
            for mode in modes {
                let mut layout = GpuFlowLayout::with_mode(&device, &graph, mode);
                layout.set_edge_ends(&device, &queue, &ends);
                layout.iterations_override = Some(2);
                let frame = |layout: &mut GpuFlowLayout| {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    layout.encode(&device, &queue, &mut encoder, &points, &lines);
                    queue.submit([encoder.finish()]);
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                };
                frame(&mut layout); // warm-up
                let frames = 10;
                let t0 = std::time::Instant::now();
                for _ in 0..frames {
                    frame(&mut layout);
                }
                let per_iteration = t0.elapsed().as_secs_f64() * 1e3 / (frames * 2) as f64;
                println!("{n:>7} nodes {:>7} edges  {mode:<28?} {per_iteration:>8.3} ms / iteration", graph.edges.len());
            }
        }
    }
}
