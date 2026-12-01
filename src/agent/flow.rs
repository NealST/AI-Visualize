//! Aggregated behavior-flow graph over many agent runs (process mining).
//!
//! Nodes are step types (`kind:name`, e.g. `tool:web_search`) plus synthetic
//! START / END (ok) / END (failed); edges are observed transitions "step A
//! was followed by step B", weighted by how many times that happened across
//! all runs. Loops, failure-heavy paths and outlier runs become visible at a
//! glance, and any single run can be highlighted as a path through the graph.
//!
//! Layout is a layered 3D force simulation on the GPU (see
//! [`super::gpu_layout`]); this module provides its inputs (seed positions,
//! layer targets, weighted adjacency) and the styling. Nodes are pulled
//! towards an x-coordinate given by their hop distance from START, so the
//! flow reads left to right.

use std::collections::{HashMap, HashSet, VecDeque};

use super::model::{FindingKind, SpanKind, Trace, TraceStatus};
use crate::dataset::Rng;
use crate::gpu_types::{FLAG_ANOMALY, GpuEdge, GpuNode};

pub const START: usize = 0;
pub const END_OK: usize = 1;
pub const END_FAILED: usize = 2;

/// Rendered graph is scaled to this half-extent (same scale as point clouds).
pub const TARGET_HALF_EXTENT: f32 = 60.0;
// Force-layout parameters (used by the GPU simulation).
pub const IDEAL_DISTANCE: f32 = 10.0;
pub const LAYER_SPACING: f32 = 16.0;
pub const LAYER_PULL: f32 = 0.08;
/// Pull towards the z = 0 plane: mostly flat (readable head-on), a little depth.
pub const DEPTH_PULL: f32 = 0.25;
pub const CENTER_PULL: f32 = 0.02;
pub const DAMPING: f32 = 0.5;
pub const START_TEMPERATURE: f32 = 6.0;
pub const COOLING: f32 = 0.985;
pub const MIN_TEMPERATURE: f32 = 0.05;
const FADED: f32 = 0.12;
/// Max labelled nodes (most visited first).
const MAX_LABELS: usize = 40;

const EDGE_OK: [f32; 3] = [0.3, 0.85, 1.0];
const EDGE_FAIL: [f32; 3] = [1.0, 0.2, 0.25];

pub fn kind_color(kind: SpanKind) -> [f32; 3] {
    match kind {
        SpanKind::Llm => [0.62, 0.38, 1.0],
        SpanKind::Tool => [0.0, 0.9, 1.0],
        SpanKind::Retrieval => [0.55, 1.0, 0.2],
        SpanKind::Agent => [1.0, 0.65, 0.1],
        SpanKind::Memory => [0.2, 0.5, 1.0],
        SpanKind::Human => [0.2, 1.0, 0.7],
        SpanKind::Other => [0.6, 0.6, 0.65],
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct FlowNode {
    /// `None` for START / END nodes.
    pub kind: Option<SpanKind>,
    pub name: String,
    pub visits: u32,
    /// Runs that visited this step.
    pub runs: u32,
    pub errors: u32,
    /// Visits that were part of a detected loop.
    pub loop_visits: u32,
    /// Times this step directly followed itself.
    pub self_repeats: u32,
    pub tokens: u64,
    pub cost: f64,
    pub total_ms: f64,
    /// Hop distance from START.
    pub layer: u32,
}

impl FlowNode {
    pub fn label(&self) -> String {
        match self.kind {
            Some(kind) => format!("{}:{}", kind.label(), self.name),
            None => self.name.clone(),
        }
    }

    pub fn error_rate(&self) -> f32 {
        if self.visits == 0 { 0.0 } else { self.errors as f32 / self.visits as f32 }
    }

    pub fn mean_ms(&self) -> f64 {
        if self.visits == 0 { 0.0 } else { self.total_ms / self.visits as f64 }
    }

    /// Problem step: frequently failing or part of loops.
    pub fn is_hotspot(&self) -> bool {
        (self.errors >= 2 && self.error_rate() >= 0.2) || self.loop_visits > 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowEdge {
    pub from: usize,
    pub to: usize,
    pub count: u32,
    /// Occurrences inside runs that ultimately failed.
    pub failed_runs: u32,
}

/// What to emphasize when rendering.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlowStyle<'a> {
    pub focus: Option<usize>,
    /// Node path of a selected run.
    pub path: Option<&'a [usize]>,
    /// Hide edges seen fewer times than this.
    pub min_count: u32,
}

#[derive(Debug, Clone)]
pub struct FlowGraph {
    pub nodes: Vec<FlowNode>,
    pub edges: Vec<FlowEdge>,
    /// Node path of each run (START ... END), parallel to the trace list.
    pub paths: Vec<Vec<usize>>,
    /// Initial layout positions (layout units, not normalized).
    pub seeds: Vec<[f32; 3]>,
}

impl FlowGraph {
    pub fn build(traces: &[Trace]) -> Self {
        let terminal = |name: &str| FlowNode {
            name: name.into(),
            ..Default::default()
        };
        let mut nodes = vec![terminal("START"), terminal("END ok"), terminal("END failed")];
        let mut index: HashMap<(SpanKind, String), usize> = HashMap::new();
        let mut edge_index: HashMap<(usize, usize), usize> = HashMap::new();
        let mut edges: Vec<FlowEdge> = Vec::new();
        let mut paths = Vec::with_capacity(traces.len());

        for trace in traces {
            let failed = trace.status == TraceStatus::Failed;
            let looped: HashSet<usize> = trace
                .findings
                .iter()
                .filter(|f| f.kind == FindingKind::Loop)
                .flat_map(|f| f.spans.iter().copied())
                .collect();
            let mut path = vec![START];
            let mut seen = HashSet::new();
            for (i, span) in trace.actions() {
                let key = (span.kind, span.name.clone());
                let node = *index.entry(key).or_insert_with(|| {
                    nodes.push(FlowNode {
                        kind: Some(span.kind),
                        name: span.name.clone(),
                        ..Default::default()
                    });
                    nodes.len() - 1
                });
                let n = &mut nodes[node];
                n.visits += 1;
                n.errors += u32::from(span.error.is_some());
                n.loop_visits += u32::from(looped.contains(&i));
                n.tokens += span.tokens();
                n.cost += span.cost.unwrap_or(0.0);
                n.total_ms += span.duration_ms();
                if seen.insert(node) {
                    n.runs += 1;
                }
                path.push(node);
            }
            path.push(if failed { END_FAILED } else { END_OK });
            nodes[START].visits += 1;
            nodes[START].runs += 1;
            let end = *path.last().unwrap();
            nodes[end].visits += 1;
            nodes[end].runs += 1;

            for pair in path.windows(2) {
                let (from, to) = (pair[0], pair[1]);
                if from == to {
                    nodes[from].self_repeats += 1;
                    continue;
                }
                let e = *edge_index.entry((from, to)).or_insert_with(|| {
                    edges.push(FlowEdge {
                        from,
                        to,
                        count: 0,
                        failed_runs: 0,
                    });
                    edges.len() - 1
                });
                edges[e].count += 1;
                edges[e].failed_runs += u32::from(failed);
            }
            paths.push(path);
        }

        // Layers: BFS hop distance from START; END nodes one past the deepest step.
        let mut adjacency = vec![Vec::new(); nodes.len()];
        for e in &edges {
            adjacency[e.from].push(e.to);
        }
        let mut layer = vec![u32::MAX; nodes.len()];
        layer[START] = 0;
        let mut queue = VecDeque::from([START]);
        while let Some(n) = queue.pop_front() {
            for &m in &adjacency[n] {
                if layer[m] == u32::MAX {
                    layer[m] = layer[n] + 1;
                    queue.push_back(m);
                }
            }
        }
        let deepest = (3..nodes.len()).map(|n| layer[n]).filter(|&l| l != u32::MAX).max().unwrap_or(0);
        for (n, node) in nodes.iter_mut().enumerate() {
            node.layer = match n {
                END_OK | END_FAILED => deepest + 1,
                _ if layer[n] == u32::MAX => deepest,
                _ => layer[n],
            };
        }

        // Seed positions on their layer with deterministic jitter.
        let mid = (deepest + 1) as f32 * 0.5;
        let mut rng = Rng::new(0xF10E);
        // Spread each layer so its nodes start roughly IDEAL_DISTANCE apart:
        // huge graphs then neither start crushed together (slow, inaccurate
        // grid repulsion) nor need hundreds of iterations to unfold.
        let mut per_layer: HashMap<u32, u32> = HashMap::new();
        for node in &nodes {
            *per_layer.entry(node.layer).or_default() += 1;
        }
        let seeds = nodes
            .iter()
            .enumerate()
            .map(|(n, node)| {
                let x = (node.layer as f32 - mid) * LAYER_SPACING;
                let spread = (IDEAL_DISTANCE * 0.5 * (per_layer[&node.layer] as f32).sqrt()).max(10.0);
                match n {
                    START => [x, 0.0, 0.0],
                    END_OK => [x, 6.0, 0.0],
                    END_FAILED => [x, -6.0, 0.0],
                    _ => [x, rng.gaussian() * spread, rng.gaussian() * spread * 0.3],
                }
            })
            .collect();
        Self { nodes, edges, paths, seeds }
    }

    /// x-coordinate each node is pulled towards (its layer).
    pub fn target_x(&self) -> Vec<f32> {
        let mid = self.nodes.iter().map(|n| n.layer).max().unwrap_or(0) as f32 * 0.5;
        self.nodes.iter().map(|n| (n.layer as f32 - mid) * LAYER_SPACING).collect()
    }

    /// Undirected weighted adjacency in CSR form: neighbors of node `i` are
    /// `entries[offsets[i]..offsets[i + 1]]` as `(neighbor, spring weight)`.
    /// Frequent transitions pull harder.
    pub fn adjacency(&self) -> (Vec<u32>, Vec<(u32, f32)>) {
        let max_count = self.edges.iter().map(|e| e.count).max().unwrap_or(1) as f32;
        let mut lists: Vec<Vec<(u32, f32)>> = vec![Vec::new(); self.nodes.len()];
        for e in &self.edges {
            let weight = 0.4 + 0.6 * (e.count as f32).ln_1p() / max_count.ln_1p();
            lists[e.from].push((e.to as u32, weight));
            lists[e.to].push((e.from as u32, weight));
        }
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        let mut entries = Vec::new();
        offsets.push(0);
        for list in lists {
            entries.extend(list);
            offsets.push(entries.len() as u32);
        }
        (offsets, entries)
    }

    fn neighbors(&self, node: usize) -> HashSet<usize> {
        self.edges
            .iter()
            .filter_map(|e| match (e.from == node, e.to == node) {
                (true, _) => Some(e.to),
                (_, true) => Some(e.from),
                _ => None,
            })
            .chain([node])
            .collect()
    }

    /// GPU points and edges with focus / path emphasis, at `positions`
    /// (render space). Also returns each edge's `(from, to)` node indices so
    /// the GPU layout can keep the edge endpoints in sync with the nodes.
    pub fn geometry(&self, style: FlowStyle<'_>, positions: &[[f32; 3]]) -> (Vec<GpuNode>, Vec<GpuEdge>, Vec<[u32; 2]>) {
        let path_nodes: Option<HashSet<usize>> = style.path.map(|p| p.iter().copied().collect());
        let path_edges: Option<HashSet<(usize, usize)>> = style.path.map(|p| p.windows(2).map(|w| (w[0], w[1])).collect());
        let focus_nodes = style.focus.map(|f| self.neighbors(f));
        let lit_node = |n: usize| path_nodes.as_ref().is_none_or(|s| s.contains(&n)) && focus_nodes.as_ref().is_none_or(|s| s.contains(&n));

        let points = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let rgb = match (i, node.kind) {
                    (START, _) => [0.9, 0.95, 1.0],
                    (END_OK, _) => [0.3, 1.0, 0.55],
                    (END_FAILED, _) => [1.0, 0.15, 0.2],
                    (_, Some(kind)) => kind_color(kind),
                    _ => [0.6, 0.6, 0.65],
                };
                let mut size = if node.kind.is_none() { 1.8 } else { 0.8 + 0.45 * (node.visits as f32).ln_1p() };
                if style.focus == Some(i) {
                    size *= 1.4;
                }
                GpuNode {
                    position: positions[i],
                    size,
                    color: [rgb[0], rgb[1], rgb[2], if lit_node(i) { 0.95 } else { 0.95 * FADED }],
                    velocity: [0.0; 3],
                    flags: if node.is_hotspot() { FLAG_ANOMALY } else { 0 },
                }
            })
            .collect();

        let max_count = (self.edges.iter().map(|e| e.count).max().unwrap_or(1) as f32).ln_1p();
        let shown: Vec<&FlowEdge> = self.edges.iter().filter(|e| e.count >= style.min_count.max(1)).collect();
        let ends = shown.iter().map(|e| [e.from as u32, e.to as u32]).collect();
        let edges = shown
            .into_iter()
            .map(|e| {
                let norm = (e.count as f32).ln_1p() / max_count;
                let fail = e.failed_runs as f32 / e.count as f32;
                let rgb: [f32; 3] = std::array::from_fn(|c| EDGE_OK[c] + (EDGE_FAIL[c] - EDGE_OK[c]) * fail);
                let on_path = path_edges.as_ref().is_some_and(|s| s.contains(&(e.from, e.to)));
                let lit = path_edges.as_ref().is_none_or(|_| on_path) && style.focus.is_none_or(|f| e.from == f || e.to == f);
                GpuEdge {
                    // Pulses travel from `end` to `start`: put the source at `end`.
                    start: positions[e.to],
                    width: 1.0 + 3.0 * norm + if on_path { 1.5 } else { 0.0 },
                    end: positions[e.from],
                    score: 1.0,
                    color: [rgb[0], rgb[1], rgb[2], if lit { 0.25 + 0.65 * norm.max(f32::from(on_path)) } else { 0.04 }],
                    ..Default::default()
                }
            })
            .collect();
        (points, edges, ends)
    }

    /// Nodes worth labelling: terminals, the most visited steps, and anything
    /// focused / on the selected path / next to the focus.
    pub fn label_nodes(&self, style: FlowStyle<'_>) -> Vec<usize> {
        let mut by_visits: Vec<usize> = (3..self.nodes.len()).collect();
        by_visits.sort_by_key(|&n| std::cmp::Reverse(self.nodes[n].visits));
        let mut out: Vec<usize> = [START, END_OK, END_FAILED].into_iter().filter(|&n| self.nodes[n].visits > 0).collect();
        out.extend(by_visits.into_iter().take(MAX_LABELS));
        if let Some(f) = style.focus {
            out.extend(self.neighbors(f));
        }
        if let Some(p) = style.path {
            out.extend_from_slice(p);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Graph node of a span's step type.
    pub fn node_of(&self, span: &super::model::Span) -> Option<usize> {
        self.nodes.iter().position(|n| n.kind == Some(span.kind) && n.name == span.name)
    }

    /// Outgoing / incoming transitions of `node`, most frequent first.
    pub fn transitions(&self, node: usize) -> (Vec<FlowEdge>, Vec<FlowEdge>) {
        let mut out: Vec<_> = self.edges.iter().filter(|e| e.from == node).copied().collect();
        let mut inc: Vec<_> = self.edges.iter().filter(|e| e.to == node).copied().collect();
        out.sort_by_key(|e| std::cmp::Reverse(e.count));
        inc.sort_by_key(|e| std::cmp::Reverse(e.count));
        (out, inc)
    }
}

/// Center and uniformly scale layout positions into the render extent (CPU
/// twin of the GPU `bounds` + `write_nodes` passes).
pub fn normalize(raw: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let (lo, hi) = raw.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
        (std::array::from_fn(|a| lo[a].min(p[a])), std::array::from_fn(|a| hi[a].max(p[a])))
    });
    let center: [f32; 3] = std::array::from_fn(|a| (lo[a] + hi[a]) * 0.5);
    let half = (0..3).map(|a| (hi[a] - lo[a]) * 0.5).fold(1e-3f32, f32::max);
    let scale = TARGET_HALF_EXTENT / half;
    raw.iter().map(|p| std::array::from_fn(|a| (p[a] - center[a]) * scale)).collect()
}

/// Aggregate numbers for the panel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TraceStats {
    pub runs: usize,
    pub failed: usize,
    pub recovered: usize,
    pub spans: usize,
    pub tokens: u64,
    pub cost: Option<f64>,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub loops: usize,
    pub high_cost: usize,
    pub slow: usize,
    pub error_roots: usize,
}

impl TraceStats {
    pub fn compute(traces: &[Trace]) -> Self {
        let mut durations: Vec<f64> = traces.iter().map(Trace::duration_ms).collect();
        durations.sort_by(f64::total_cmp);
        let pick = |q: f64| durations.get(((durations.len().max(1) - 1) as f64 * q) as usize).copied().unwrap_or(0.0);
        let costs: Vec<f64> = traces.iter().filter_map(|t| t.cost).collect();
        let count = |kind: FindingKind| traces.iter().filter(|t| t.has_finding(kind)).count();
        Self {
            runs: traces.len(),
            failed: traces.iter().filter(|t| t.status == TraceStatus::Failed).count(),
            recovered: traces.iter().filter(|t| t.status == TraceStatus::Recovered).count(),
            spans: traces.iter().map(|t| t.spans.len()).sum(),
            tokens: traces.iter().map(|t| t.tokens).sum(),
            cost: (!costs.is_empty()).then(|| costs.iter().sum()),
            p50_ms: pick(0.5),
            p95_ms: pick(0.95),
            loops: count(FindingKind::Loop),
            high_cost: count(FindingKind::HighCost),
            slow: count(FindingKind::Slow),
            error_roots: count(FindingKind::ErrorRoot),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::model::{Span, tests::span};

    fn run(id: &str, steps: &[(SpanKind, &str)], failed: bool) -> Trace {
        let mut spans = vec![span("root", None, SpanKind::Other, "chain", 0.0, 100.0)];
        spans[0].error = failed.then(|| "boom".to_owned());
        spans.extend(steps.iter().enumerate().map(|(i, &(kind, name))| Span {
            args_key: Some(i as u64),
            ..span(&format!("s{i}"), Some("root"), kind, name, i as f64, i as f64 + 1.0)
        }));
        Trace::new(id.into(), spans)
    }

    #[test]
    fn aggregates_runs_into_transitions() {
        use SpanKind::*;
        let traces = vec![
            run("a", &[(Llm, "gpt"), (Tool, "search"), (Llm, "gpt")], false),
            run("b", &[(Llm, "gpt"), (Tool, "search"), (Tool, "search"), (Llm, "gpt")], false),
            run("c", &[(Llm, "gpt"), (Tool, "sql")], true),
        ];
        let g = FlowGraph::build(&traces);
        assert_eq!(g.nodes.len(), 3 + 3);
        let id = |label: &str| g.nodes.iter().position(|n| n.label() == label).unwrap();
        let (gpt, search, sql) = (id("llm:gpt"), id("tool:search"), id("tool:sql"));
        let edge = |a, b| g.edges.iter().find(|e| e.from == a && e.to == b).copied();
        assert_eq!(edge(START, gpt).map(|e| e.count), Some(3));
        assert_eq!(edge(gpt, search).map(|e| e.count), Some(2));
        assert_eq!(edge(sql, END_FAILED).map(|e| (e.count, e.failed_runs)), Some((1, 1)));
        assert_eq!(g.nodes[search].self_repeats, 1);
        assert_eq!((g.nodes[gpt].visits, g.nodes[gpt].runs), (5, 3));
        assert_eq!(g.paths[2], vec![START, gpt, sql, END_FAILED]);
        assert_eq!((g.nodes[START].layer, g.nodes[gpt].layer, g.nodes[END_OK].layer), (0, 1, 3));
    }

    #[test]
    fn adjacency_and_geometry_follow_the_graph() {
        let traces = crate::agent::simulate::simulate(60, 2);
        let g = FlowGraph::build(&traces);
        let (offsets, entries) = g.adjacency();
        assert_eq!(offsets.len(), g.nodes.len() + 1);
        assert_eq!(entries.len(), g.edges.len() * 2);
        assert!(entries.iter().all(|&(n, w)| (n as usize) < g.nodes.len() && (0.4..=1.0).contains(&w)));

        let positions = normalize(&g.seeds);
        assert!(positions.iter().flatten().all(|v| v.abs() <= TARGET_HALF_EXTENT + 1e-3));
        let path = g.paths[0].clone();
        let (points, edges, ends) = g.geometry(FlowStyle { path: Some(&path), ..Default::default() }, &positions);
        assert_eq!(points.len(), g.nodes.len());
        assert_eq!(edges.len(), ends.len());
        for (e, [from, to]) in edges.iter().zip(&ends) {
            assert_eq!((e.end, e.start), (positions[*from as usize], positions[*to as usize]));
        }
        let lit = edges.iter().filter(|e| e.color[3] > 0.1).count();
        assert!(lit > 0 && lit < path.len());
        let (_, few, _) = g.geometry(FlowStyle { min_count: 1_000_000, ..Default::default() }, &positions);
        assert!(few.is_empty());
        assert!(g.label_nodes(FlowStyle::default()).contains(&START));
    }
}
