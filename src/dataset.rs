//! Built-in synthetic dataset: simulated AI embedding vectors (already projected
//! to 3D) grouped into Gaussian clusters, with a sprinkling of anomaly nodes.

use crate::gpu_types::{FLAG_ANOMALY, GpuNode};

pub const DEFAULT_NODE_COUNT: u32 = 100_000;
pub const MIN_NODE_COUNT: u32 = 10_000;
pub const MAX_NODE_COUNT: u32 = 500_000;
/// Fraction of nodes flagged as anomalies (agent dead-loops / token blow-ups).
pub const ANOMALY_RATIO: f64 = 0.005;

pub const NORMAL_SIZE: f32 = 0.22;
pub const ANOMALY_SIZE: f32 = 0.85;
pub const ANOMALY_COLOR: [f32; 4] = [1.0, 0.06, 0.08, 0.95];
/// Alpha of normal nodes; low so dense regions accumulate into a glow.
pub const NODE_ALPHA: f32 = 0.55;

/// Cyberpunk palette shared by synthetic clusters and file-loaded categories.
pub const PALETTE: [[f32; 3]; 8] = [
    [0.00, 0.95, 1.00], // neon cyan
    [1.00, 0.10, 0.85], // hot magenta
    [0.55, 0.25, 1.00], // electric violet
    [0.55, 1.00, 0.15], // acid lime
    [1.00, 0.62, 0.05], // amber
    [0.10, 0.45, 1.00], // azure
    [0.15, 1.00, 0.70], // mint
    [1.00, 0.85, 0.20], // gold
];

struct Cluster {
    center: [f32; 3],
    sigma: [f32; 3],
    color: [f32; 3],
}

/// Eight neon clusters. Anisotropic sigmas make them read as distinct "topics".
const CLUSTERS: [Cluster; 8] = [
    Cluster { center: [0.0, 0.0, 0.0], sigma: [9.0, 9.0, 9.0], color: PALETTE[0] },
    Cluster { center: [42.0, 12.0, -18.0], sigma: [7.0, 11.0, 6.0], color: PALETTE[1] },
    Cluster { center: [-38.0, -8.0, 26.0], sigma: [12.0, 6.0, 8.0], color: PALETTE[2] },
    Cluster { center: [12.0, 36.0, 34.0], sigma: [6.0, 8.0, 10.0], color: PALETTE[3] },
    Cluster { center: [-20.0, 30.0, -40.0], sigma: [10.0, 7.0, 7.0], color: PALETTE[4] },
    Cluster { center: [30.0, -34.0, 28.0], sigma: [8.0, 8.0, 12.0], color: PALETTE[5] },
    Cluster { center: [-46.0, -30.0, -22.0], sigma: [7.0, 10.0, 7.0], color: PALETTE[6] },
    Cluster { center: [52.0, -6.0, 46.0], sigma: [6.0, 6.0, 6.0], color: PALETTE[7] },
];

/// Small, fast, deterministic PRNG (SplitMix64). Avoids pulling an RNG crate
/// and needs no OS entropy, so it behaves identically on native and wasm.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    /// Standard normal sample via Box-Muller.
    pub fn gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// Generate `count` nodes. The same `seed` always yields the same dataset.
pub fn generate(count: u32, seed: u64) -> Vec<GpuNode> {
    let mut rng = Rng::new(seed);
    let anomaly_threshold = ANOMALY_RATIO as f32;

    (0..count)
        .map(|_| {
            let cluster = &CLUSTERS[(rng.next_u64() % CLUSTERS.len() as u64) as usize];
            let position = [
                cluster.center[0] + rng.gaussian() * cluster.sigma[0],
                cluster.center[1] + rng.gaussian() * cluster.sigma[1],
                cluster.center[2] + rng.gaussian() * cluster.sigma[2],
            ];
            // Tiny drift so a future compute pass has something to integrate.
            let velocity = [rng.gaussian() * 0.05, rng.gaussian() * 0.05, rng.gaussian() * 0.05];

            if rng.next_f32() < anomaly_threshold {
                GpuNode {
                    position,
                    size: ANOMALY_SIZE,
                    color: ANOMALY_COLOR,
                    velocity,
                    flags: FLAG_ANOMALY,
                }
            } else {
                // Per-point brightness jitter adds depth to the nebula.
                let shade = 0.75 + 0.25 * rng.next_f32();
                GpuNode {
                    position,
                    size: NORMAL_SIZE * (0.7 + 0.6 * rng.next_f32()),
                    color: [
                        cluster.color[0] * shade,
                        cluster.color[1] * shade,
                        cluster.color[2] * shade,
                        NODE_ALPHA,
                    ],
                    velocity,
                    flags: 0,
                }
            }
        })
        .collect()
}

pub fn count_anomalies(nodes: &[GpuNode]) -> usize {
    nodes.iter().filter(|n| n.is_anomaly()).count()
}

/// Maps raw input coordinates into the normalized render space:
/// `render = (raw - center) * scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoordTransform {
    pub center: [f32; 3],
    pub scale: f32,
}

impl Default for CoordTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl CoordTransform {
    pub const IDENTITY: Self = Self {
        center: [0.0; 3],
        scale: 1.0,
    };

    pub fn apply(&self, raw: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|a| (raw[a] - self.center[a]) * self.scale)
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.center[0], self.center[1], self.center[2], self.scale]
    }

    pub fn from_slice(v: &[f32]) -> Option<Self> {
        match *v {
            [x, y, z, scale] => Some(Self { center: [x, y, z], scale }),
            _ => None,
        }
    }
}

/// A chunk identifier as written in logs or ID columns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ChunkKey {
    Int(i64),
    Str(String),
}

impl std::fmt::Display for ChunkKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Str(s) => f.write_str(s),
        }
    }
}

/// Per-node chunk IDs, aligned with the node array. Strings are stored in one
/// contiguous buffer (no per-ID allocation) so millions of IDs stay compact
/// and serialize as a single transferable byte buffer.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum ChunkIds {
    /// No ID column: a node's ID is its row index.
    #[default]
    RowIndex,
    Int(Vec<i64>),
    Str { bytes: Vec<u8>, offsets: Vec<u32> },
}

impl ChunkIds {
    pub fn new_str() -> Self {
        Self::Str {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }

    pub fn push_str(&mut self, id: &str) {
        if let Self::Str { bytes, offsets } = self {
            bytes.extend_from_slice(id.as_bytes());
            offsets.push(bytes.len() as u32);
        }
    }

    fn str_at<'a>(bytes: &'a [u8], offsets: &[u32], i: usize) -> &'a str {
        std::str::from_utf8(&bytes[offsets[i] as usize..offsets[i + 1] as usize]).unwrap_or("")
    }

    /// Display form of node `i`'s ID.
    pub fn key_at(&self, i: usize) -> ChunkKey {
        match self {
            Self::RowIndex => ChunkKey::Int(i as i64),
            Self::Int(v) => ChunkKey::Int(v[i]),
            Self::Str { bytes, offsets } => ChunkKey::Str(Self::str_at(bytes, offsets, i).to_owned()),
        }
    }

    /// Resolve `wanted` keys to node indices with a single linear scan (no
    /// full index is built, so memory stays O(wanted)). Integer and string
    /// keys are matched across types (`42` matches `"42"`).
    pub fn resolve(&self, wanted: impl IntoIterator<Item = ChunkKey>, node_count: usize) -> std::collections::HashMap<ChunkKey, u32> {
        use std::collections::HashMap;
        let mut found = HashMap::new();
        match self {
            Self::RowIndex => {
                for key in wanted {
                    let index = match &key {
                        ChunkKey::Int(v) => Some(*v),
                        ChunkKey::Str(s) => s.trim().parse().ok(),
                    };
                    if let Some(i) = index.filter(|&i| i >= 0 && (i as usize) < node_count) {
                        found.insert(key, i as u32);
                    }
                }
            }
            Self::Int(ids) => {
                let mut want: HashMap<i64, Vec<ChunkKey>> = HashMap::new();
                for key in wanted {
                    let id = match &key {
                        ChunkKey::Int(v) => Some(*v),
                        ChunkKey::Str(s) => s.trim().parse().ok(),
                    };
                    if let Some(id) = id {
                        want.entry(id).or_default().push(key);
                    }
                }
                for (i, id) in ids.iter().enumerate() {
                    if let Some(keys) = want.remove(id) {
                        found.extend(keys.into_iter().map(|k| (k, i as u32)));
                    }
                }
            }
            Self::Str { bytes, offsets } => {
                let mut want: HashMap<String, Vec<ChunkKey>> = HashMap::new();
                for key in wanted {
                    want.entry(key.to_string()).or_default().push(key);
                }
                for i in 0..offsets.len().saturating_sub(1) {
                    if let Some(keys) = want.remove(Self::str_at(bytes, offsets, i)) {
                        found.extend(keys.into_iter().map(|k| (k, i as u32)));
                    }
                }
            }
        }
        found
    }

    /// Compact binary form for moving IDs between a Web Worker and the page.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::RowIndex => vec![0],
            Self::Int(v) => {
                let mut out = Vec::with_capacity(1 + v.len() * 8);
                out.push(1);
                v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
                out
            }
            Self::Str { bytes, offsets } => {
                let mut out = Vec::with_capacity(1 + 8 + offsets.len() * 4 + bytes.len());
                out.push(2);
                out.extend_from_slice(&(offsets.len() as u64).to_le_bytes());
                offsets.iter().for_each(|o| out.extend_from_slice(&o.to_le_bytes()));
                out.extend_from_slice(bytes);
                out
            }
        }
    }

    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        let (&tag, rest) = data.split_first()?;
        match tag {
            0 => Some(Self::RowIndex),
            1 => (rest.len() % 8 == 0).then(|| {
                Self::Int(rest.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
            }),
            2 => {
                let n = u64::from_le_bytes(rest.get(..8)?.try_into().ok()?) as usize;
                let offsets_bytes = rest.get(8..8 + n.checked_mul(4)?)?;
                let offsets: Vec<u32> = offsets_bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                let bytes = rest[8 + n * 4..].to_vec();
                (offsets.last().copied() == Some(bytes.len() as u32)).then_some(Self::Str { bytes, offsets })
            }
            _ => None,
        }
    }
}

/// A dataset ready to render, plus what's needed to link logs to it.
#[derive(Debug, Clone, Default)]
pub struct LoadedData {
    pub nodes: Vec<GpuNode>,
    pub ids: ChunkIds,
    pub transform: CoordTransform,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_requested_count_deterministically() {
        let a = generate(20_000, 7);
        let b = generate(20_000, 7);
        assert_eq!(a.len(), 20_000);
        assert_eq!(a, b);
        assert_ne!(a, generate(20_000, 8));
    }

    #[test]
    fn chunk_ids_resolve_across_types_and_roundtrip() {
        let mut s = ChunkIds::new_str();
        for id in ["a", "b", "42"] {
            s.push_str(id);
        }
        let found = s.resolve([ChunkKey::Str("b".into()), ChunkKey::Int(42), ChunkKey::Str("zz".into())], 3);
        assert_eq!(found.get(&ChunkKey::Str("b".into())), Some(&1));
        assert_eq!(found.get(&ChunkKey::Int(42)), Some(&2));
        assert_eq!(found.len(), 2);

        let ints = ChunkIds::Int(vec![100, 7, 9]);
        assert_eq!(ints.resolve([ChunkKey::Str("7".into())], 3).values().copied().collect::<Vec<_>>(), [1]);
        assert_eq!(ChunkIds::RowIndex.resolve([ChunkKey::Int(5), ChunkKey::Int(1)], 3).len(), 1);

        for ids in [s, ints, ChunkIds::RowIndex] {
            assert_eq!(ChunkIds::from_bytes(&ids.to_bytes()), Some(ids));
        }
        assert_eq!(ChunkIds::from_bytes(&[2, 1]), None);
    }

    #[test]
    fn anomaly_ratio_is_about_half_a_percent() {
        let nodes = generate(DEFAULT_NODE_COUNT, 42);
        let ratio = count_anomalies(&nodes) as f64 / nodes.len() as f64;
        assert!((0.004..0.006).contains(&ratio), "ratio = {ratio}");
        for n in nodes.iter().filter(|n| n.is_anomaly()) {
            assert_eq!(n.flags, FLAG_ANOMALY);
            assert!(n.size > NORMAL_SIZE * 1.3);
        }
    }
}
