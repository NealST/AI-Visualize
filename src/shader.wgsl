// VectorLens point-cloud shader.
//
// Each node is drawn as a camera-facing billboard quad (4 vertices, triangle
// strip) via instanced rendering; `vs_main` reads `nodes[instance_index]`
// from a storage buffer.

struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
};

struct Params {
    proj_scale: vec2<f32>,
    point_scale: f32,
    filter_mode: u32,
    intensity: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> params: Params;

const FLAG_SELECTED: u32 = 1u;
const FLAG_ANOMALY: u32 = 2u;
const FLAG_QUERY: u32 = 4u;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) flags: u32,
};

fn build_vertex(position: vec3<f32>, size: f32, color: vec4<f32>, flags: u32, vertex_index: u32) -> VsOut {
    // Triangle-strip corners: (0,0) (1,0) (0,1) (1,1).
    let uv = vec2<f32>(f32(vertex_index & 1u), f32((vertex_index >> 1u) & 1u));
    let corner = uv * 2.0 - 1.0;

    let is_anomaly = (flags & FLAG_ANOMALY) != 0u;
    let is_query = (flags & FLAG_QUERY) != 0u;
    var radius = size * params.point_scale;
    var rgba = color;

    if (is_query) {
        // RAG query marker: steady, never filtered or dimmed.
        let breathe = 0.5 + 0.5 * sin(camera.time * 2.0);
        radius = radius * (1.0 + 0.12 * breathe);
    } else if (is_anomaly) {
        // Heartbeat pulse; the phase is hashed from position so nodes don't blink in sync.
        let phase = fract(sin(dot(position, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.547) * 6.2831;
        let pulse = 0.5 + 0.5 * sin(camera.time * 4.0 + phase);
        radius = radius * (1.0 + 0.35 * pulse);
        rgba = vec4<f32>(rgba.rgb * (1.0 + 0.6 * pulse), rgba.a);
    } else if (params.filter_mode == 1u) {
        // "Anomalies only": fade normal nodes into a faint backdrop.
        rgba = vec4<f32>(rgba.rgb * 0.35, rgba.a * 0.06);
        radius = radius * 0.7;
    }
    // Dim the background cloud (e.g. under a retrieval overlay); anomalies keep half their glow.
    if (!is_query && (flags & FLAG_SELECTED) == 0u) {
        let dim = select(params.intensity, mix(1.0, params.intensity, 0.5), is_anomaly);
        rgba = vec4<f32>(rgba.rgb, rgba.a * dim);
    }
    if ((flags & FLAG_SELECTED) != 0u) {
        rgba = vec4<f32>(mix(rgba.rgb, vec3<f32>(1.0), 0.6), 1.0);
        radius = radius * 1.5;
    }

    // Expand the quad in clip space (pre-divide), which is equivalent to a
    // view-aligned billboard of `radius` world units and needs no view matrix.
    var clip = camera.view_proj * vec4<f32>(position, 1.0);
    clip = vec4<f32>(clip.xy + corner * radius * params.proj_scale, clip.zw);

    var out: VsOut;
    out.clip = clip;
    out.uv = uv;
    out.color = rgba;
    out.flags = flags;
    return out;
}

struct Node {
    position: vec3<f32>,
    size: f32,
    color: vec4<f32>,
    velocity: vec3<f32>,
    flags: u32,
};

@group(0) @binding(2) var<storage, read> nodes: array<Node>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VsOut {
    let node = nodes[instance_index];
    return build_vertex(node.position, node.size, node.color, node.flags, vertex_index);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Normalized distance from the quad center: 0 at center, 1 at the inscribed circle.
    let dist = length(in.uv - vec2<f32>(0.5)) * 2.0;
    if (dist > 1.0) {
        discard;
    }

    if ((in.flags & FLAG_QUERY) != 0u) {
        // Ring + small core distinguishes queries from data points.
        let ring = 1.0 - smoothstep(0.06, 0.16, abs(dist - 0.72));
        let core = 1.0 - smoothstep(0.0, 0.22, dist);
        let halo = (1.0 - smoothstep(0.3, 1.0, dist)) * 0.25;
        let q = max(max(ring, core), halo);
        return vec4<f32>(in.color.rgb * (0.8 + 0.6 * ring) + vec3<f32>(0.3 * core), in.color.a * q);
    }

    // Bright anti-aliased core + soft halo = glow point.
    let core = 1.0 - smoothstep(0.0, 0.35, dist);
    let halo = 1.0 - smoothstep(0.15, 1.0, dist);
    let intensity = core * 0.85 + halo * halo * 0.5;

    // Hot white center for that "star" look.
    let rgb = in.color.rgb * (0.55 + 0.9 * core) + vec3<f32>(0.35 * core * core);
    return vec4<f32>(rgb, in.color.a * intensity);
}
