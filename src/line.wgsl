// VectorLens line shader: screen-space anti-aliased segments with flowing
// pulses, e.g. RAG query -> retrieved chunk.
//
// Each edge is a quad (4 vertices, triangle strip) expanded perpendicular to
// the segment in pixel space, so lines keep a constant on-screen width.
// `vs_main` reads `edges[instance_index]` from a storage buffer.

struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
};

struct LineParams {
    viewport: vec2<f32>,
    width_scale: f32,
    focus: u32,
    min_score: f32,
    flow_speed: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> params: LineParams;

const NO_FOCUS: u32 = 0xffffffffu;

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    // 0 at the query end, 1 at the chunk end.
    @location(1) along: f32,
    // Signed pixel distance from the center line.
    @location(2) across: f32,
    @location(3) half_px: f32,
};

fn hidden() -> LineOut {
    var out: LineOut;
    // All four vertices collapse outside the clip volume: nothing is rasterized.
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.along = 0.0;
    out.across = 0.0;
    out.half_px = 1.0;
    return out;
}

fn build_line(start: vec3<f32>, width: f32, end: vec3<f32>, score: f32, color: vec4<f32>, query: u32, vertex_index: u32) -> LineOut {
    if (score < params.min_score) {
        return hidden();
    }
    let c0 = camera.view_proj * vec4<f32>(start, 1.0);
    let c1 = camera.view_proj * vec4<f32>(end, 1.0);
    // Skip segments crossing behind the camera instead of clipping them.
    if (c0.w <= 1e-4 || c1.w <= 1e-4) {
        return hidden();
    }

    let t = f32(vertex_index & 1u);
    let side = f32((vertex_index >> 1u) & 1u) * 2.0 - 1.0;

    let half_viewport = params.viewport * 0.5;
    let s0 = c0.xy / c0.w * half_viewport;
    let s1 = c1.xy / c1.w * half_viewport;
    let delta = s1 - s0;
    let len = length(delta);
    var dir = vec2<f32>(1.0, 0.0);
    if (len > 1e-4) {
        dir = delta / len;
    }
    let normal = vec2<f32>(-dir.y, dir.x);

    // +1 px margin for the anti-aliased edge.
    let half_px = width * params.width_scale * 0.5 + 1.0;
    let c = mix(c0, c1, t);
    let offset = normal * side * half_px / half_viewport * c.w;

    var rgba = color;
    if (params.focus != NO_FOCUS && query != params.focus) {
        rgba = vec4<f32>(rgba.rgb, rgba.a * 0.07);
    }

    var out: LineOut;
    out.clip = vec4<f32>(c.xy + offset, c.z, c.w);
    out.color = rgba;
    out.along = t;
    out.across = side * half_px;
    out.half_px = half_px;
    return out;
}

struct Edge {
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

@group(0) @binding(2) var<storage, read> edges: array<Edge>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> LineOut {
    let e = edges[instance_index];
    return build_line(e.start, e.width, e.end, e.score, e.color, e.query, vertex_index);
}

@fragment
fn fs_main(in: LineOut) -> @location(0) vec4<f32> {
    // Soft 1.5 px anti-aliased edges.
    let edge = 1.0 - smoothstep(in.half_px - 1.5, in.half_px, abs(in.across));
    // Pulses travel from the chunk (along = 1) towards the query (along = 0):
    // retrieved context flowing into the query.
    var pulse = 0.0;
    if (params.flow_speed > 0.0) {
        pulse = pow(fract(in.along * 3.0 + camera.time * params.flow_speed), 8.0);
    }
    let alpha = in.color.a * edge * (0.55 + 0.9 * pulse);
    return vec4<f32>(in.color.rgb * (1.0 + 0.8 * pulse), alpha);
}
