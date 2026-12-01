// VectorLens GPU graph layout (compute).
//
// Layered 3D force-directed layout:
//   step        one simulation iteration, src -> dst (ping-pong buffers), with
//               exact all-pairs repulsion tiled through workgroup memory
//               (classic n-body). Used for small graphs.
//   grid_* + step_grid
//               the same iteration with Barnes-Hut-style approximate
//               repulsion on a regular grid pyramid, O(n) per iteration:
//               nodes are binned into a fine grid (counts + fixed-point
//               centers of mass via atomics), counting-sorted into per-cell
//               lists, and summarized level by level. Each node then sums
//               the 27 neighboring fine cells exactly and, per level, the
//               cells of its parent's neighborhood that are not its own
//               neighbors (the FMM interaction list) as point masses.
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
    // Fine grid resolution (cells per axis, power of two) and pyramid depth.
    grid_size: u32,
    level_count: u32,
    // Level built by `grid_coarsen`.
    coarsen_level: u32,
    // Start of each pyramid level in `levels`.
    level_offsets: array<vec4<u32>, 2>,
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
// grid (approximate repulsion). With C = grid_size^3 and n = node_count:
//   atomics:    counts [0, C) | scatter cursors [C, 2C) | fixed-point position sums [2C, 5C) | scan block totals
//   index_data: cell starts [0, C] | node ids sorted by cell [C+1, C+1+n) | node cells [C+1+n, C+1+2n)
//   levels:     per pyramid cell (center of mass, count)
@group(0) @binding(11) var<storage, read> index_data: array<u32>;
@group(0) @binding(12) var<storage, read> levels: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> atomics: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> index_rw: array<u32>;
@group(0) @binding(15) var<storage, read_write> levels_rw: array<vec4<f32>>;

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
                    force = force + repulse(p - tile[k], k2);
                }
            }
        }
        workgroupBarrier();
    }
    if (!in_range) {
        return;
    }
    integrate(i, p, force);
}

fn repulse(d: vec3<f32>, k2: f32) -> vec3<f32> {
    return d * (k2 / max(dot(d, d), 0.25));
}

/// Springs, layer / centering pulls and the damped, temperature-capped move.
fn integrate(i: u32, p: vec3<f32>, repulsion: vec3<f32>) {
    var force = repulsion;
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
        let half_max = max(max(half.x, half.y), half.z);
        let scale = params.target_half_extent / max(half_max, 1.0e-3);
        bounds_out[0] = vec4<f32>(center, scale);
        // Grid cube for approximate repulsion (margin: nodes move during a frame).
        let grid_half = half_max * 1.1 + 1.0;
        bounds_out[1] = vec4<f32>(center - vec3<f32>(grid_half), 2.0 * grid_half);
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

// ---------------------------------------------------------------------------
// Approximate repulsion: grid pyramid
// ---------------------------------------------------------------------------

/// Fixed-point scale for atomic position sums (positions normalized to the grid cube).
const FIXED: f32 = 16384.0;
/// Neighboring cells with more nodes than this are summarized as point masses
/// (only in pathological crowding: layouts spread nodes ~IDEAL apart).
const NEAR_EXACT_CAP: u32 = 1024u;

fn cell_total() -> u32 {
    let g = params.grid_size;
    return g * g * g;
}

fn level_offset(l: u32) -> u32 {
    return params.level_offsets[l / 4u][l % 4u];
}

fn grid_cell(p: vec3<f32>) -> vec3<i32> {
    let g = bounds_in[1];
    let size = f32(params.grid_size);
    let rel = (p - g.xyz) / g.w * size;
    return vec3<i32>(clamp(floor(rel), vec3<f32>(0.0), vec3<f32>(size - 1.0)));
}

fn cell_index(c: vec3<i32>, size: i32) -> u32 {
    return u32((c.z * size + c.y) * size + c.x);
}

fn inside(c: vec3<i32>, size: i32) -> bool {
    return all(c >= vec3<i32>(0)) && all(c < vec3<i32>(size));
}

fn chebyshev(a: vec3<i32>, b: vec3<i32>) -> i32 {
    let d = abs(a - b);
    return max(d.x, max(d.y, d.z));
}

@compute @workgroup_size(256)
fn grid_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 5u * cell_total()) {
        atomicStore(&atomics[gid.x], 0u);
    }
}

@compute @workgroup_size(256)
fn grid_bin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.node_count) {
        return;
    }
    let total = cell_total();
    let p = state[i].pos;
    let c = cell_index(grid_cell(p), i32(params.grid_size));
    index_rw[total + 1u + params.node_count + i] = c;
    atomicAdd(&atomics[c], 1u);
    let g = bounds_in[1];
    let q = vec3<u32>(clamp((p - g.xyz) / g.w, vec3<f32>(0.0), vec3<f32>(1.0)) * FIXED);
    let base = 2u * total + 3u * c;
    atomicAdd(&atomics[base], q.x);
    atomicAdd(&atomics[base + 1u], q.y);
    atomicAdd(&atomics[base + 2u], q.z);
}

var<workgroup> partial: array<u32, 256>;

/// Cells per scan block (256 threads x 8 cells).
const SCAN_BLOCK: u32 = 2048u;

fn block_count() -> u32 {
    return (cell_total() + SCAN_BLOCK - 1u) / SCAN_BLOCK;
}

/// Exclusive scan of `partial` (Hillis-Steele); returns this thread's prefix.
fn workgroup_exclusive_scan(lid: u32, value: u32) -> u32 {
    partial[lid] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < TILE; offset = offset * 2u) {
        var v = 0u;
        if (lid >= offset) {
            v = partial[lid - offset];
        }
        workgroupBarrier();
        partial[lid] = partial[lid] + v;
        workgroupBarrier();
    }
    return partial[lid] - value;
}

// Parallel exclusive prefix sum of the cell counts (cell starts + scatter
// cursors) in three passes: per-block scan, scan of block totals, apply.
// Block totals live after the fixed-point sums: atomics[5C + block].

@compute @workgroup_size(256)
fn grid_scan_blocks(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let total = cell_total();
    let begin = min(wid.x * SCAN_BLOCK + lid.x * 8u, total);
    let end = min(begin + 8u, total);
    var sum = 0u;
    for (var c = begin; c < end; c = c + 1u) {
        sum = sum + atomicLoad(&atomics[c]);
    }
    var running = workgroup_exclusive_scan(lid.x, sum);
    for (var c = begin; c < end; c = c + 1u) {
        index_rw[c] = running; // relative to the block for now
        running = running + atomicLoad(&atomics[c]);
    }
    if (lid.x == TILE - 1u) {
        atomicStore(&atomics[5u * total + wid.x], partial[TILE - 1u]);
    }
}

@compute @workgroup_size(256)
fn grid_scan_totals(@builtin(local_invocation_id) lid: vec3<u32>) {
    let total = cell_total();
    let blocks = block_count();
    let chunk = (blocks + TILE - 1u) / TILE;
    let begin = min(lid.x * chunk, blocks);
    let end = min(begin + chunk, blocks);
    var sum = 0u;
    for (var b = begin; b < end; b = b + 1u) {
        sum = sum + atomicLoad(&atomics[5u * total + b]);
    }
    var running = workgroup_exclusive_scan(lid.x, sum);
    for (var b = begin; b < end; b = b + 1u) {
        let block_sum = atomicLoad(&atomics[5u * total + b]);
        atomicStore(&atomics[5u * total + b], running);
        running = running + block_sum;
    }
    if (lid.x == TILE - 1u) {
        index_rw[total] = partial[TILE - 1u];
    }
}

@compute @workgroup_size(256)
fn grid_scan_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = cell_total();
    let c = gid.x;
    if (c >= total) {
        return;
    }
    let start = index_rw[c] + atomicLoad(&atomics[5u * total + c / SCAN_BLOCK]);
    index_rw[c] = start;
    atomicStore(&atomics[total + c], start);
}

@compute @workgroup_size(256)
fn grid_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.node_count) {
        return;
    }
    let total = cell_total();
    let c = index_rw[total + 1u + params.node_count + i];
    let slot = atomicAdd(&atomics[total + c], 1u);
    index_rw[total + 1u + slot] = i;
}

/// Fine level: center of mass + count per cell.
@compute @workgroup_size(256)
fn grid_level0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = cell_total();
    let c = gid.x;
    if (c >= total) {
        return;
    }
    let count = atomicLoad(&atomics[c]);
    var com = vec3<f32>(0.0);
    if (count > 0u) {
        let base = 2u * total + 3u * c;
        let sum = vec3<f32>(f32(atomicLoad(&atomics[base])), f32(atomicLoad(&atomics[base + 1u])), f32(atomicLoad(&atomics[base + 2u])));
        let g = bounds_in[1];
        com = g.xyz + sum / (f32(count) * FIXED) * g.w;
    }
    levels_rw[c] = vec4<f32>(com, f32(count));
}

/// Coarser level `coarsen_level` from its 8 children per cell.
@compute @workgroup_size(256)
fn grid_coarsen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = params.coarsen_level;
    let size = params.grid_size >> l;
    if (gid.x >= size * size * size) {
        return;
    }
    let c = vec3<i32>(vec3<u32>(gid.x % size, (gid.x / size) % size, gid.x / (size * size)));
    let child_size = i32(size * 2u);
    let child_offset = level_offset(l - 1u);
    var mass = 0.0;
    var weighted = vec3<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let child = c * 2 + vec3<i32>(vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u));
        let m = levels_rw[child_offset + cell_index(child, child_size)];
        mass = mass + m.w;
        weighted = weighted + m.xyz * m.w;
    }
    var com = vec3<f32>(0.0);
    if (mass > 0.0) {
        com = weighted / mass;
    }
    levels_rw[level_offset(l) + gid.x] = vec4<f32>(com, mass);
}

fn cell_mass(offset: u32, c: vec3<i32>, size: i32, p: vec3<f32>, k2: f32) -> vec3<f32> {
    let m = levels[offset + cell_index(c, size)];
    if (m.w > 0.0) {
        return repulse(p - m.xyz, k2) * m.w;
    }
    return vec3<f32>(0.0);
}

/// One iteration with grid-pyramid repulsion (see the header).
@compute @workgroup_size(256)
fn step_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.node_count) {
        return;
    }
    let total = cell_total();
    let fine = i32(params.grid_size);
    let p = src[i].pos;
    let k2 = params.ideal * params.ideal;
    var force = vec3<f32>(0.0);
    let c0 = grid_cell(p);

    // Near field: the 27 neighboring fine cells, node by node (or as a point
    // mass when crowded; the own cell's mass then excludes this node).
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let c = c0 + vec3<i32>(dx, dy, dz);
                if (!inside(c, fine)) {
                    continue;
                }
                let idx = cell_index(c, fine);
                let begin = index_data[idx];
                let end = index_data[idx + 1u];
                if (end - begin <= NEAR_EXACT_CAP) {
                    for (var s = begin; s < end; s = s + 1u) {
                        let j = index_data[total + 1u + s];
                        if (j != i) {
                            force = force + repulse(p - src[j].pos, k2);
                        }
                    }
                } else {
                    let m = levels[idx];
                    var mass = m.w;
                    var com = m.xyz;
                    if (all(c == c0)) {
                        com = (com * mass - p) / max(mass - 1.0, 1.0);
                        mass = mass - 1.0;
                    }
                    force = force + repulse(p - com, k2) * mass;
                }
            }
        }
    }

    // Far field, level by level (interaction lists).
    var c = c0;
    for (var l = 0u; l < params.level_count; l = l + 1u) {
        let size = fine >> l;
        let offset = level_offset(l);
        if (l + 1u < params.level_count) {
            let parent = c / 2;
            for (var pz = -1; pz <= 1; pz = pz + 1) {
                for (var py = -1; py <= 1; py = py + 1) {
                    for (var px = -1; px <= 1; px = px + 1) {
                        let q = parent + vec3<i32>(px, py, pz);
                        if (!inside(q, size / 2)) {
                            continue;
                        }
                        for (var k = 0u; k < 8u; k = k + 1u) {
                            let cc = q * 2 + vec3<i32>(vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u));
                            if (chebyshev(cc, c) > 1) {
                                force = force + cell_mass(offset, cc, size, p, k2);
                            }
                        }
                    }
                }
            }
        } else {
            // Coarsest level: every remaining non-adjacent cell.
            for (var z = 0; z < size; z = z + 1) {
                for (var y = 0; y < size; y = y + 1) {
                    for (var x = 0; x < size; x = x + 1) {
                        let cc = vec3<i32>(x, y, z);
                        if (chebyshev(cc, c) > 1) {
                            force = force + cell_mass(offset, cc, size, p, k2);
                        }
                    }
                }
            }
        }
        c = c / 2;
    }
    integrate(i, p, force);
}
