//! GPU-facing data layouts shared by the CPU and `shader.wgsl`.
//!
//! Every struct here is `#[repr(C)]` + `Pod`, so a `&[T]` can be handed to
//! `queue.write_buffer` through `bytemuck::cast_slice` with zero copies or
//! conversions. Field order is chosen so that each `vec3<f32>` is immediately
//! followed by a scalar, packing every struct into whole 16-byte rows. This keeps
//! the Rust layout byte-identical to WGSL's std140 (uniform) and std430
//! (storage) rules without any hidden padding.

use bytemuck::{Pod, Zeroable};

/// `GpuNode::flags` bit: node is highlighted / selected.
pub const FLAG_SELECTED: u32 = 1;
/// `GpuNode::flags` bit: anomalous node (agent dead-loop, runaway token usage, ...).
pub const FLAG_ANOMALY: u32 = 2;
/// `GpuNode::flags` bit: a RAG query (drawn as a ring instead of a glow point).
pub const FLAG_QUERY: u32 = 4;
/// `LineParams::focus` value meaning "no query focused".
pub const NO_FOCUS: u32 = u32::MAX;

/// One renderable point: a RAG embedding or an Agent topology node.
///
/// 48 bytes = three 16-byte rows; matches `struct Node` in `shader.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuNode {
    /// World-space position (12 bytes).
    pub position: [f32; 3],
    /// Billboard radius in world units (4 bytes -> row 0 = 16 bytes).
    pub size: f32,
    /// Linear RGBA color (16 bytes -> row 1).
    pub color: [f32; 4],
    /// Simulation velocity, reserved for a future compute-shader layout pass (12 bytes).
    pub velocity: [f32; 3],
    /// State bitmask: 0 = normal, [`FLAG_SELECTED`], [`FLAG_ANOMALY`] (4 bytes -> row 2).
    pub flags: u32,
}

/// Per-frame camera data (`@group(0) @binding(0)`), 80 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CameraUniform {
    /// Column-major view-projection matrix (64 bytes).
    pub view_proj: [[f32; 4]; 4],
    /// Eye position in world space (12 bytes).
    pub camera_pos: [f32; 3],
    /// Seconds since start, drives shader animations (4 bytes).
    pub time: f32,
}

/// Per-frame point tuning (`@group(0) @binding(1)` of the point pipeline), 32 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RenderParams {
    /// Projection matrix diagonal `(P[0][0], P[1][1])`, used to expand billboards in clip space.
    pub proj_scale: [f32; 2],
    /// Global multiplier applied to every node's `size`.
    pub point_scale: f32,
    /// 0 = show everything, 1 = only highlight `FLAG_ANOMALY` nodes.
    pub filter_mode: u32,
    /// Brightness multiplier for normal nodes (dims the cloud under an overlay).
    pub intensity: f32,
    pub _pad: [f32; 3],
}

/// One line segment, e.g. RAG query -> retrieved chunk. 64 bytes = four rows;
/// matches `struct Edge` in `line.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuEdge {
    /// Start point (the query), world space.
    pub start: [f32; 3],
    /// Line width in pixels.
    pub width: f32,
    /// End point (the retrieved chunk), world space.
    pub end: [f32; 3],
    /// Normalized relevance score in `0..=1` (used for filtering).
    pub score: f32,
    pub color: [f32; 4],
    /// Index of the query this edge belongs to (for focus highlighting).
    pub query: u32,
    pub flags: u32,
    pub _pad: [u32; 2],
}

/// Per-frame line tuning (`@group(0) @binding(1)` of the line pipeline), 32 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LineParams {
    /// Viewport size in physical pixels.
    pub viewport: [f32; 2],
    /// Multiplier for every edge's `width`.
    pub width_scale: f32,
    /// Query whose edges stay bright; others fade. [`NO_FOCUS`] = none.
    pub focus: u32,
    /// Edges with `score` below this are hidden.
    pub min_score: f32,
    /// Speed of the flowing pulses (0 = static).
    pub flow_speed: f32,
    pub _pad: [f32; 2],
}

// Compile-time guards: if a field is added or reordered the build breaks
// instead of silently corrupting GPU memory.
const _: () = assert!(size_of::<GpuNode>() == 48);
const _: () = assert!(size_of::<GpuNode>().is_multiple_of(16));
const _: () = assert!(size_of::<CameraUniform>() == 80);
const _: () = assert!(size_of::<RenderParams>() == 32);
const _: () = assert!(size_of::<GpuEdge>() == 64);
const _: () = assert!(size_of::<LineParams>() == 32);

impl GpuNode {
    pub fn is_anomaly(&self) -> bool {
        self.flags & FLAG_ANOMALY != 0
    }
}
