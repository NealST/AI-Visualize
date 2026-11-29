// VectorLens GPU graph layout (compute).
//
// Layered 3D force-directed layout:
//   step        one simulation iteration, src -> dst (ping-pong buffers).
//               Repulsion is all-pairs, tiled through workgroup memory
//               (classic n-body), so it scales to tens of thousands of nodes.
//               Attraction gathers over a CSR adjacency list (no atomics).
//   bounds      single-workgroup reduction -> center + scale of the layout.
//   write_nodes / write_edges
//               write normalized positions straight into the render
//               pipelines' instance buffers (GpuNode / GpuEdge), so nothing
//               round-trips through the CPU.

struct Params {
    node_count: u32,
    edge_count: u32,
    temperature: f32,
    ideal: f32,
    layer_pull: f32,
    depth_pull: f32,
    center_pull: f32,
    damping: f32,
    target_half_extent: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct LayoutNode {
    pos: vec3<f32>,
    target_x: f32,
    vel: vec3<f32>,
    _pad: f32,
};

struct Adj {
    node: u32,
    weight: f32,
};

// Must match `GpuNode` / `GpuEdge` (src/gpu_types.rs).
struct RenderNode {
    position: vec3<f32>,
    size: f32,
    color: vec4<f32>,
    velocity: vec3<f32>,
    flags: u32,
};

struct RenderEdge {
    start: vec3<f32>,
    width: f32,
    end: vec3<f32>,
    score: f32,
    color: vec4<f32>,
    query: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
// step
@group(0) @binding(1) var<storage, read> src: array<LayoutNode>;
@group(0) @binding(2) var<storage, read_write> dst: array<LayoutNode>;
@group(0) @binding(3) var<storage, read> adj_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> adj: array<Adj>;
// bounds / write
@group(0) @binding(5) var<storage, read> state: array<LayoutNode>;
@group(0) @binding(6) var<storage, read_write> bounds_out: array<vec4<f32>, 2>;
@group(0) @binding(7) var<storage, read> bounds_in: array<vec4<f32>, 2>;
@group(0) @binding(8) var<storage, read_write> render_nodes: array<RenderNode>;
@group(0) @binding(9) var<storage, read> edge_ends: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> render_edges: array<RenderEdge>;

const TILE: u32 = 256u;
var<workgroup> tile: array<vec3<f32>, 256>;

@compute @workgroup_size(256)
fn step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = params.node_count;
    let i = gid.x;
    let in_range = i < n;
    var p = vec3<f32>(0.0);
    if (in_range) {
        p = src[i].pos;
    }

    // Repulsion: k^2 / d, all pairs, one tile of positions in shared memory at a time.
    let k2 = params.ideal * params.ideal;
    var force = vec3<f32>(0.0);
    let tiles = (n + TILE - 1u) / TILE;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let j = t * TILE + lid.x;
        if (j < n) {
            tile[lid.x] = src[j].pos;
        }
        workgroupBarrier();
        if (in_range) {
            let count = min(TILE, n - t * TILE);
            for (var k = 0u; k < count; k = k + 1u) {
                if (t * TILE + k != i) {
                    let d = p - tile[k];
                    force = force + d * (k2 / max(dot(d, d), 0.25));
                }
            }
        }
        workgroupBarrier();
    }
    if (!in_range) {
        return;
    }

    // Springs along (weighted) transitions.
    for (var e = adj_offsets[i]; e < adj_offsets[i + 1u]; e = e + 1u) {
        let a = adj[e];
        let d = src[a.node].pos - p;
        force = force + d * (length(d) / params.ideal) * a.weight;
    }

    // Layer pull on x, gentle centering on y, flattening on z.
    let node = src[i];
    force = force + vec3<f32>(
        (node.target_x - p.x) * params.layer_pull * params.ideal,
        -p.y * params.center_pull,
        -p.z * params.depth_pull,
    );

    // Damped, temperature-capped displacement.
    var v = node.vel * params.damping + force * 0.02;
    let speed = length(v);
    if (speed > params.temperature) {
        v = v * (params.temperature / speed);
    }
    dst[i] = LayoutNode(p + v, node.target_x, v, 0.0);
}

var<workgroup> lo: array<vec3<f32>, 256>;
var<workgroup> hi: array<vec3<f32>, 256>;

@compute @workgroup_size(256)
fn bounds(@builtin(local_invocation_id) lid: vec3<u32>) {
    var mn = vec3<f32>(3.0e38);
    var mx = vec3<f32>(-3.0e38);
    for (var i = lid.x; i < params.node_count; i = i + TILE) {
        let p = state[i].pos;
        mn = min(mn, p);
        mx = max(mx, p);
    }
    lo[lid.x] = mn;
    hi[lid.x] = mx;
    workgroupBarrier();
    for (var stride = TILE / 2u; stride > 0u; stride = stride / 2u) {
        if (lid.x < stride) {
            lo[lid.x] = min(lo[lid.x], lo[lid.x + stride]);
            hi[lid.x] = max(hi[lid.x], hi[lid.x + stride]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let center = (lo[0] + hi[0]) * 0.5;
        let half = (hi[0] - lo[0]) * 0.5;
        let scale = params.target_half_extent / max(max(max(half.x, half.y), half.z), 1.0e-3);
        bounds_out[0] = vec4<f32>(center, scale);
        bounds_out[1] = vec4<f32>(0.0);
    }
}

fn render_position(i: u32) -> vec3<f32> {
    let b = bounds_in[0];
    return (state[i].pos - b.xyz) * b.w;
}

@compute @workgroup_size(256)
fn write_nodes(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.node_count) {
        render_nodes[gid.x].position = render_position(gid.x);
    }
}

@compute @workgroup_size(256)
fn write_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.edge_count) {
        let ends = edge_ends[gid.x];
        // Pulses travel from `end` to `start`: the source node sits at `end`.
        render_edges[gid.x].start = render_position(ends.y);
        render_edges[gid.x].end = render_position(ends.x);
    }
}
