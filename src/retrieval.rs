//! RAG retrieval-log visualization.
//!
//! A retrieval log records, per user query, which chunks the retriever
//! returned and with what scores. This module parses such logs, links each hit
//! to a point of the loaded chunk dataset (via [`ChunkIds`]), places every query
//! in the same 3D space and builds the GPU overlay: query rings, glowing
//! query -> chunk edges and highlighted retrieved chunks.
//!
//! # Log format (JSON array, `{"queries": [...]}` or JSONL, one record per query)
//!
//! ```json
//! {"query_id": "q-001", "query": "How do I rotate API keys?", "timestamp": "2026-11-29T10:00:00Z",
//!  "retrieved": [{"chunk_id": "doc42#3", "score": 0.83, "rank": 1}, {"chunk_id": 1187, "score": 0.71}],
//!  "latency_ms": 132, "answer": "...", "error": null, "x": 1.5, "y": -2.0, "z": 0.3}
//! ```
//!
//! Common alternative names are accepted (`question`/`input`, `results`/`contexts`/
//! `documents`/`hits`, `id`/`doc_id`/`metadata.chunk_id`, `similarity`/`relevance_score`).
//! Hits may also be plain ID strings/numbers. `x/y/z` (optional) are in the same
//! raw units as the chunk file; without them a query sits at the score-weighted
//! centroid of its retrieved chunks.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, bail};
use glam::Mat4;
use serde_json::{Map, Value};

use crate::dataset::{ChunkKey, CoordTransform, LoadedData, Rng};
use crate::gpu_types::{FLAG_QUERY, GpuEdge, GpuNode};

const QUERY_SIZE: f32 = 0.75;
/// Alpha multiplier for overlay points not related to the focused query.
const UNFOCUSED_ALPHA: f32 = 0.18;
const COLOR_OK: [f32; 4] = [1.0, 0.82, 0.35, 0.95];
const COLOR_WEAK: [f32; 4] = [1.0, 0.42, 0.08, 0.95];
const COLOR_ERROR: [f32; 4] = [1.0, 0.08, 0.15, 1.0];
const EDGE_LOW: [f32; 3] = [0.35, 0.22, 1.0];
const EDGE_HIGH: [f32; 3] = [0.35, 1.0, 1.0];
/// Fraction of queries flagged weak by the automatic threshold.
const AUTO_WEAK_QUANTILE: f64 = 0.10;

/// One retriever hit as logged.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub key: ChunkKey,
    pub score: Option<f32>,
    pub rank: u32,
}

/// One logged retrieval (a user query and its results).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RetrievalRecord {
    pub id: String,
    pub query: String,
    pub timestamp: Option<String>,
    pub hits: Vec<Hit>,
    /// Projected query position in raw dataset units, if logged.
    pub coords: Option<[f32; 3]>,
    pub latency_ms: Option<f64>,
    pub answer: Option<String>,
    pub error: Option<String>,
}

impl RetrievalRecord {
    pub fn top_score(&self) -> Option<f32> {
        self.hits.iter().filter_map(|h| h.score).reduce(f32::max)
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

const QUERY_ID_KEYS: &[&str] = &["query_id", "id", "trace_id", "request_id"];
const QUERY_TEXT_KEYS: &[&str] = &["query", "question", "input", "query_text", "prompt"];
const TIMESTAMP_KEYS: &[&str] = &["timestamp", "time", "ts", "created_at"];
const HITS_KEYS: &[&str] = &["retrieved", "results", "contexts", "documents", "hits", "chunks", "retrieved_chunks"];
const HIT_ID_KEYS: &[&str] = &["chunk_id", "id", "doc_id", "node_id", "document_id"];
const HIT_SCORE_KEYS: &[&str] = &["score", "similarity", "relevance_score", "relevance"];
const LATENCY_KEYS: &[&str] = &["latency_ms", "latency", "duration_ms"];
const ANSWER_KEYS: &[&str] = &["answer", "response", "output"];
const CONTAINER_KEYS: &[&str] = &["queries", "records", "logs", "data", "retrievals"];

fn get<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| obj.get(*k)).filter(|v| !v.is_null())
}

/// Text from a string, or from `{"text": ...}` / `{"content": ...}`.
fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => get(o, &["text", "content", "query"]).and_then(text_of),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

fn key_of(value: &Value) -> Option<ChunkKey> {
    match value {
        Value::Number(n) => Some(n.as_i64().map_or_else(|| ChunkKey::Str(n.to_string()), ChunkKey::Int)),
        Value::String(s) if !s.is_empty() => Some(ChunkKey::Str(s.clone())),
        _ => None,
    }
}

fn parse_hit(value: &Value, position: usize) -> Option<Hit> {
    let rank_default = position as u32 + 1;
    match value {
        Value::Object(o) => {
            let key = get(o, HIT_ID_KEYS)
                .or_else(|| o.get("metadata").and_then(Value::as_object).and_then(|m| get(m, HIT_ID_KEYS)))
                .and_then(key_of)?;
            Some(Hit {
                key,
                score: get(o, HIT_SCORE_KEYS).and_then(Value::as_f64).map(|s| s as f32),
                rank: get(o, &["rank"]).and_then(Value::as_u64).map_or(rank_default, |r| r as u32),
            })
        }
        other => key_of(other).map(|key| Hit {
            key,
            score: None,
            rank: rank_default,
        }),
    }
}

fn parse_error(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Bool(true) => Some("error".into()),
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Object(o) => Some(get(o, &["message", "msg", "type"]).and_then(text_of).unwrap_or_else(|| Value::Object(o.clone()).to_string())),
        _ => None,
    }
}

fn parse_record(obj: &Map<String, Value>, index: usize) -> RetrievalRecord {
    let hits = get(obj, HITS_KEYS)
        .and_then(Value::as_array)
        .map(|a| a.iter().enumerate().filter_map(|(i, v)| parse_hit(v, i)).collect())
        .unwrap_or_default();
    let coord = |k: &str| obj.get(k).and_then(Value::as_f64).map(|v| v as f32);
    let coords = match (coord("x"), coord("y"), coord("z")) {
        (Some(x), Some(y), z) => Some([x, y, z.unwrap_or(0.0)]),
        _ => None,
    };
    RetrievalRecord {
        id: get(obj, QUERY_ID_KEYS).and_then(text_of).unwrap_or_else(|| format!("#{}", index + 1)),
        query: get(obj, QUERY_TEXT_KEYS).and_then(text_of).unwrap_or_default(),
        timestamp: get(obj, TIMESTAMP_KEYS).and_then(text_of),
        hits,
        coords,
        latency_ms: get(obj, LATENCY_KEYS).and_then(Value::as_f64),
        answer: get(obj, ANSWER_KEYS).and_then(text_of),
        error: parse_error(obj.get("error")),
    }
}

fn records_from_value(value: &Value) -> Option<Vec<&Map<String, Value>>> {
    match value {
        Value::Array(items) => Some(items.iter().filter_map(Value::as_object).collect()),
        Value::Object(o) => match get(o, CONTAINER_KEYS).and_then(Value::as_array) {
            Some(items) => Some(items.iter().filter_map(Value::as_object).collect()),
            None => get(o, HITS_KEYS).is_some().then(|| vec![o]),
        },
        _ => None,
    }
}

/// Parse a JSON / JSONL retrieval log.
pub fn parse_log(bytes: &[u8]) -> Result<Vec<RetrievalRecord>> {
    let objects: Vec<Map<String, Value>> = match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => match records_from_value(&value) {
            Some(records) => records.into_iter().cloned().collect(),
            None => bail!("JSON does not contain retrieval records"),
        },
        // Not a single JSON document: try JSON Lines.
        Err(_) => {
            let text = std::str::from_utf8(bytes)?;
            let mut objects = Vec::new();
            for (line_no, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                match serde_json::from_str::<Value>(line) {
                    Ok(Value::Object(o)) => objects.push(o),
                    Ok(_) => bail!("JSONL line {}: expected an object", line_no + 1),
                    Err(e) => bail!("JSONL line {}: {e}", line_no + 1),
                }
            }
            objects
        }
    };
    let records: Vec<_> = objects.iter().enumerate().map(|(i, o)| parse_record(o, i)).collect();
    if !records.iter().any(|r| !r.hits.is_empty()) {
        bail!("no record contains retrieved chunks (expected a `retrieved` / `results` / `contexts` list)");
    }
    Ok(records)
}

// ---------------------------------------------------------------------------
// Overlay
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryStatus {
    Ok,
    /// Top-1 score under the weak threshold, or no results at all.
    Weak,
    Error,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatchedHit {
    pub node: u32,
    pub score: Option<f32>,
    pub rank: u32,
}

/// A placed query, as shown in the overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryView {
    /// Index into the record list.
    pub record: usize,
    pub position: [f32; 3],
    pub top_score: Option<f32>,
    pub matched: Vec<MatchedHit>,
    pub unmatched: usize,
    pub status: QueryStatus,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RetrievalStats {
    pub records: usize,
    /// Records that could not be placed (no coordinates and no matched hit).
    pub unplaced: usize,
    pub hits: usize,
    pub unmatched_hits: usize,
    pub errors: usize,
    pub weak: usize,
    pub score_range: Option<(f32, f32)>,
    pub mean_top_score: Option<f32>,
    pub weak_threshold: Option<f32>,
}

/// GPU-ready overlay for a retrieval log on a dataset.
#[derive(Debug, Clone, Default)]
pub struct RetrievalOverlay {
    pub queries: Vec<QueryView>,
    pub edges: Vec<GpuEdge>,
    /// Query rings (one per entry of `queries`, same order) followed by
    /// highlighted copies of retrieved chunks (see `hit_nodes`).
    pub points: Vec<GpuNode>,
    /// Dataset node index of each highlighted-chunk point (after the rings).
    pub hit_nodes: Vec<u32>,
    pub stats: RetrievalStats,
}

impl RetrievalOverlay {
    /// Overlay points styled for `focus`: the focused ring grows and its hits
    /// stay bright while everything else fades. `None` returns `points` as is.
    pub fn styled_points(&self, focus: Option<usize>) -> Vec<GpuNode> {
        let Some(q) = focus.and_then(|f| self.queries.get(f).map(|q| (f, q))) else {
            return self.points.clone();
        };
        let (focus, query) = q;
        let focused_hits: HashSet<u32> = query.matched.iter().map(|m| m.node).collect();
        let rings = self.queries.len();
        self.points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut p = *p;
                let related = if i < rings { i == focus } else { focused_hits.contains(&self.hit_nodes[i - rings]) };
                if i == focus {
                    p.size *= 1.8;
                } else if !related {
                    p.color[3] *= UNFOCUSED_ALPHA;
                }
                p
            })
            .collect()
    }
}

fn quantile(mut values: Vec<f32>, q: f64) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let k = ((values.len() - 1) as f64 * q) as usize;
    Some(*values.select_nth_unstable_by(k, f32::total_cmp).1)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// Link `records` to `data` and build the overlay. `weak_threshold`: top-1
/// score below which a query counts as weak; `None` = automatic (10th percentile).
pub fn build_overlay(records: &[RetrievalRecord], data: &LoadedData, weak_threshold: Option<f32>) -> RetrievalOverlay {
    let wanted: HashSet<ChunkKey> = records.iter().flat_map(|r| r.hits.iter().map(|h| h.key.clone())).collect();
    let resolved = data.ids.resolve(wanted, data.nodes.len());

    let scores: Vec<f32> = records.iter().flat_map(|r| r.hits.iter().filter_map(|h| h.score)).collect();
    let score_range = scores
        .iter()
        .fold(None, |acc: Option<(f32, f32)>, &s| Some(acc.map_or((s, s), |(lo, hi)| (lo.min(s), hi.max(s)))));
    let normalize = |score: Option<f32>| match (score, score_range) {
        (Some(s), Some((lo, hi))) if hi - lo > f32::EPSILON => (s - lo) / (hi - lo),
        _ => 1.0,
    };

    let top_scores: Vec<f32> = records.iter().filter_map(RetrievalRecord::top_score).collect();
    let threshold = weak_threshold.or_else(|| (top_scores.len() >= 10).then(|| quantile(top_scores.clone(), AUTO_WEAK_QUANTILE)).flatten());

    let mut overlay = RetrievalOverlay::default();
    let stats = &mut overlay.stats;
    stats.records = records.len();
    stats.score_range = score_range;
    stats.weak_threshold = threshold;
    stats.mean_top_score = (!top_scores.is_empty()).then(|| top_scores.iter().sum::<f32>() / top_scores.len() as f32);

    let mut hit_counts: HashMap<u32, u32> = HashMap::new();
    for (record_index, record) in records.iter().enumerate() {
        let matched: Vec<MatchedHit> = record
            .hits
            .iter()
            .filter_map(|h| {
                resolved.get(&h.key).map(|&node| MatchedHit {
                    node,
                    score: h.score,
                    rank: h.rank,
                })
            })
            .collect();
        stats.hits += record.hits.len();
        stats.unmatched_hits += record.hits.len() - matched.len();

        let position = match record.coords {
            Some(raw) => data.transform.apply(raw),
            None if !matched.is_empty() => {
                // Score-weighted centroid; the small floor keeps low scores contributing.
                let mut sum = [0.0f32; 3];
                let mut total = 0.0;
                for h in &matched {
                    let w = normalize(h.score) + 0.05;
                    let p = data.nodes[h.node as usize].position;
                    (0..3).for_each(|a| sum[a] += p[a] * w);
                    total += w;
                }
                sum.map(|v| v / total)
            }
            None => {
                stats.unplaced += 1;
                continue;
            }
        };

        let top_score = record.top_score();
        let status = if record.error.is_some() {
            stats.errors += 1;
            QueryStatus::Error
        } else if record.hits.is_empty() || matches!((top_score, threshold), (Some(s), Some(t)) if s < t) {
            stats.weak += 1;
            QueryStatus::Weak
        } else {
            QueryStatus::Ok
        };

        let query_index = overlay.queries.len() as u32;
        for h in &matched {
            let s = normalize(h.score);
            let rgb = lerp3(EDGE_LOW, EDGE_HIGH, s);
            overlay.edges.push(GpuEdge {
                start: position,
                width: if h.rank <= 1 { 3.0 } else { 1.6 },
                end: data.nodes[h.node as usize].position,
                score: s,
                color: [rgb[0], rgb[1], rgb[2], 0.3 + 0.6 * s],
                query: query_index,
                ..Default::default()
            });
            *hit_counts.entry(h.node).or_default() += 1;
        }

        overlay.points.push(GpuNode {
            position,
            size: QUERY_SIZE,
            color: match status {
                QueryStatus::Ok => COLOR_OK,
                QueryStatus::Weak => COLOR_WEAK,
                QueryStatus::Error => COLOR_ERROR,
            },
            velocity: [0.0; 3],
            flags: FLAG_QUERY,
        });
        overlay.queries.push(QueryView {
            record: record_index,
            position,
            top_score,
            unmatched: record.hits.len() - matched.len(),
            matched,
            status,
        });
    }

    // Retrieved chunks pop out of the dimmed cloud in their own (brightened)
    // color; chunks retrieved by many queries grow.
    let mut hot: Vec<_> = hit_counts.into_iter().collect();
    hot.sort_unstable();
    for (node, count) in hot {
        let mut n = data.nodes[node as usize];
        if !n.is_anomaly() {
            n.color = [n.color[0] * 1.3, n.color[1] * 1.3, n.color[2] * 1.3, 0.9];
        }
        n.size = n.size.max(0.25) * (1.0 + 0.12 * count.min(6) as f32);
        overlay.points.push(n);
        overlay.hit_nodes.push(node);
    }
    overlay
}

/// Index of the query nearest to `cursor` (physical pixels, origin top-left)
/// within `radius_px` on screen.
pub fn pick_query(queries: &[QueryView], view_proj: Mat4, viewport: [f32; 2], cursor: [f32; 2], radius_px: f32) -> Option<usize> {
    crate::camera::pick_nearest(queries.iter().map(|q| q.position), view_proj, viewport, cursor, radius_px)
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

const TOPICS: &[&str] = &[
    "API key rotation", "vector index rebuild", "billing exports", "SSO login", "rate limits", "webhook retries",
    "data retention", "GPU quotas", "prompt caching", "audit logs", "model fine-tuning", "embedding drift",
];
const TEMPLATES: &[&str] = &[
    "How do I configure {}?", "Why does {} fail intermittently?", "What are the limits for {}?",
    "Best practices for {} in production", "Troubleshooting {} errors", "Is there an API for {}?",
];

/// Generate a plausible retrieval log against `data`: most queries land near
/// a cluster and retrieve close chunks with high scores, ~12 % land in empty
/// space (weak retrieval), ~3 % fail. Hits are exact k-nearest neighbours
/// (strided sampling above 200k nodes keeps this fast).
pub fn simulate(data: &LoadedData, count: usize, k: usize, seed: u64) -> Vec<RetrievalRecord> {
    let nodes = &data.nodes;
    if nodes.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut rng = Rng::new(seed);
    let stride = nodes.len().div_ceil(200_000);
    let (lo, hi) = nodes.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), n| {
        (std::array::from_fn(|a| lo[a].min(n.position[a])), std::array::from_fn(|a| hi[a].max(n.position[a])))
    });
    let extent = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max).max(1e-3);
    // Distance at which similarity has decayed by 1/e above its floor.
    let score_scale = extent * 0.06;
    let inverse = |p: [f32; 3]| -> [f32; 3] {
        let CoordTransform { center, scale } = data.transform;
        std::array::from_fn(|a| p[a] / scale + center[a])
    };

    (0..count)
        .map(|i| {
            let roll = rng.next_f32();
            let position: [f32; 3] = if roll < 0.12 {
                std::array::from_fn(|a| lo[a] + rng.next_f32() * (hi[a] - lo[a]))
            } else {
                let anchor = nodes[(rng.next_u64() % nodes.len() as u64) as usize].position;
                std::array::from_fn(|a| anchor[a] + rng.gaussian() * extent * 0.01)
            };

            // k nearest neighbours (sorted ascending by distance).
            let mut best: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
            for idx in (0..nodes.len()).step_by(stride) {
                let p = nodes[idx].position;
                let d2 = (0..3).map(|a| (p[a] - position[a]).powi(2)).sum::<f32>();
                if best.len() < k || d2 < best[k - 1].0 {
                    let at = best.partition_point(|&(d, _)| d < d2);
                    best.insert(at, (d2, idx));
                    best.truncate(k);
                }
            }

            let failed = roll > 0.97;
            let hits = if failed {
                Vec::new()
            } else {
                // Cosine-like similarity: ~0.92 next to the query, ~0.3 far away,
                // a small per-rank decay and noise; non-increasing by rank like
                // a real retriever's output.
                let mut previous = 1.0f32;
                best.iter()
                    .enumerate()
                    .map(|(r, &(d2, idx))| {
                        let similarity = 0.3 + 0.62 * (-d2.sqrt() / score_scale).exp();
                        let raw = similarity - 0.012 * r as f32 + 0.01 * (rng.next_f32() - 0.5);
                        previous = raw.min(previous);
                        Hit {
                            key: data.ids.key_at(idx),
                            score: Some(previous),
                            rank: r as u32 + 1,
                        }
                    })
                    .collect()
            };
            let topic = TOPICS[(rng.next_u64() % TOPICS.len() as u64) as usize];
            let template = TEMPLATES[(rng.next_u64() % TEMPLATES.len() as u64) as usize];
            RetrievalRecord {
                id: format!("sim-{:04}", i + 1),
                query: template.replace("{}", topic),
                timestamp: Some(format!("+{:.1} s", i as f32 * 1.5)),
                hits,
                coords: Some(inverse(position)),
                latency_ms: Some(if failed { 3000.0 } else { 40.0 + 400.0 * f64::from(rng.next_f32()).powi(3) }),
                answer: None,
                error: failed.then(|| "vector store timeout after 3000 ms".to_owned()),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::ChunkIds;

    fn data() -> LoadedData {
        let mut ids = ChunkIds::new_str();
        let nodes = (0..4)
            .map(|i| {
                ids.push_str(&format!("c{i}"));
                GpuNode {
                    position: [i as f32 * 10.0, 0.0, 0.0],
                    size: 0.2,
                    ..Default::default()
                }
            })
            .collect();
        LoadedData {
            nodes,
            ids,
            transform: CoordTransform { center: [100.0, 0.0, 0.0], scale: 2.0 },
        }
    }

    #[test]
    fn parses_jsonl_json_and_aliases() {
        let jsonl = br#"{"query_id":"a","question":"q1","results":[{"metadata":{"chunk_id":"c1"},"similarity":0.9},{"id":"c2","score":0.5,"rank":2}]}

{"id":7,"input":{"text":"q2"},"contexts":["c3", 2],"error":"boom","latency":12}"#;
        let records = parse_log(jsonl).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].id, "a");
        assert_eq!(records[0].query, "q1");
        assert_eq!(records[0].hits[0], Hit { key: ChunkKey::Str("c1".into()), score: Some(0.9), rank: 1 });
        assert_eq!(records[0].top_score(), Some(0.9));
        assert_eq!(records[1].id, "7");
        assert_eq!(records[1].query, "q2");
        assert_eq!(records[1].hits[1], Hit { key: ChunkKey::Int(2), score: None, rank: 2 });
        assert_eq!(records[1].error.as_deref(), Some("boom"));
        assert_eq!(records[1].latency_ms, Some(12.0));

        let wrapped = br#"{"queries":[{"query":"x","retrieved":[{"chunk_id":1}],"x":1,"y":2}]}"#;
        assert_eq!(parse_log(wrapped).unwrap()[0].coords, Some([1.0, 2.0, 0.0]));
        assert!(parse_log(br#"[{"query":"no hits"}]"#).is_err());
        assert!(parse_log(br#"{"nodes":[{"id":"a"}]}"#).is_err());
        assert!(parse_log(b"{\"query\":1}\nnot json").unwrap_err().to_string().contains("line 2"));
    }

    #[test]
    fn builds_overlay_with_placement_status_and_edges() {
        let records = parse_log(
            br#"[
            {"query":"centroid","retrieved":[{"chunk_id":"c1","score":0.9},{"chunk_id":"c3","score":0.9},{"chunk_id":"missing","score":0.1}]},
            {"query":"coords","x":110,"y":1,"z":0,"retrieved":[{"chunk_id":"c0","score":0.2}]},
            {"query":"failed","retrieved":[{"chunk_id":"c2","score":0.8}],"error":"timeout"},
            {"query":"unplaced","retrieved":[{"chunk_id":"nope"}]}
        ]"#,
        )
        .unwrap();
        let overlay = build_overlay(&records, &data(), Some(0.5));

        let s = &overlay.stats;
        assert_eq!((s.records, s.unplaced, s.hits, s.unmatched_hits, s.errors, s.weak), (4, 1, 6, 2, 1, 1));
        assert_eq!(s.score_range, Some((0.1, 0.9)));

        let q = &overlay.queries;
        assert_eq!(q.len(), 3);
        // Equal scores -> midpoint of c1 (x=10) and c3 (x=30).
        assert_eq!(q[0].position, [20.0, 0.0, 0.0]);
        assert_eq!((q[0].status, q[0].unmatched), (QueryStatus::Ok, 1));
        // Logged coords go through the dataset transform: (110 - 100) * 2.
        assert_eq!(q[1].position, [20.0, 2.0, 0.0]);
        assert_eq!(q[1].status, QueryStatus::Weak);
        assert_eq!(q[2].status, QueryStatus::Error);

        assert_eq!(overlay.edges.len(), 4);
        assert!(overlay.edges.iter().all(|e| (0.0..=1.0).contains(&e.score)));
        assert_eq!(overlay.edges[2].query, 1);
        // 3 query rings + 4 distinct retrieved chunks.
        assert_eq!(overlay.points.len(), 7);
        assert_eq!(overlay.points.iter().filter(|p| p.flags == FLAG_QUERY).count(), 3);

        // Focusing query 1 (hit: c0 = node 0) grows its ring, keeps c0 bright, fades the rest.
        let styled = overlay.styled_points(Some(1));
        assert!(styled[1].size > overlay.points[1].size);
        assert!(styled[0].color[3] < overlay.points[0].color[3]);
        let c0 = 3 + overlay.hit_nodes.iter().position(|&n| n == 0).unwrap();
        let c1 = 3 + overlay.hit_nodes.iter().position(|&n| n == 1).unwrap();
        assert_eq!(styled[c0], overlay.points[c0]);
        assert!(styled[c1].color[3] < overlay.points[c1].color[3]);
        assert_eq!(overlay.styled_points(None), overlay.points);
    }

    #[test]
    fn picks_nearest_query_on_screen() {
        let records = parse_log(br#"[{"query":"a","retrieved":["c0"]},{"query":"b","retrieved":["c3"]}]"#).unwrap();
        let overlay = build_overlay(&records, &data(), None);
        // Orthographic-like identity mapping: world x in [-1,1] -> screen.
        let vp = Mat4::from_scale(glam::Vec3::new(1.0 / 40.0, 1.0, 1.0));
        let viewport = [400.0, 400.0];
        // c3 at x=30 -> ndc 0.75 -> px 350.
        assert_eq!(pick_query(&overlay.queries, vp, viewport, [348.0, 200.0], 10.0), Some(1));
        assert_eq!(pick_query(&overlay.queries, vp, viewport, [100.0, 50.0], 10.0), None);
    }

    #[test]
    fn simulated_log_links_back_to_the_dataset() {
        let nodes = crate::dataset::generate(20_000, 3);
        let data = LoadedData { nodes, ids: ChunkIds::RowIndex, transform: CoordTransform::IDENTITY };
        let records = simulate(&data, 100, 6, 9);
        assert_eq!(records.len(), 100);
        let overlay = build_overlay(&records, &data, None);
        assert_eq!(overlay.stats.unmatched_hits, 0);
        assert_eq!(overlay.stats.unplaced, 0);
        assert!(overlay.stats.errors > 0 && overlay.stats.weak > 0);
        // Hits come back nearest-first: rank 1 has the best score.
        let r = records.iter().find(|r| r.hits.len() == 6).unwrap();
        assert!(r.hits.windows(2).all(|w| w[0].rank < w[1].rank && w[0].score >= w[1].score));
        assert_eq!(r.top_score(), r.hits[0].score);
    }
}
