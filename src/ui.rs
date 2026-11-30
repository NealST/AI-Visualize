//! egui overlay: a translucent control panel pinned to the top-left corner.

use egui::{Align2, Color32, CornerRadius, Frame, Margin, RichText, Stroke};

use crate::agent::flow::kind_color;
use crate::agent::{FindingKind, FlowGraph, Span, SpanKind, Trace, TraceStats, TraceStatus};
use crate::dataset::{MAX_NODE_COUNT, MIN_NODE_COUNT};
use crate::ingest::{DroppedFileInfo, format_bytes};
use crate::retrieval::{QueryStatus, RetrievalOverlay, RetrievalRecord};

const MAX_DROPPED_HISTORY: usize = 5;
const ACCENT: Color32 = Color32::from_rgb(0, 230, 255);
const DANGER: Color32 = Color32::from_rgb(255, 60, 70);
const WARN: Color32 = Color32::from_rgb(255, 140, 40);
const GOLD: Color32 = Color32::from_rgb(255, 210, 90);
/// Default cloud brightness while a retrieval log is shown.
pub const RAG_CLOUD_BRIGHTNESS: f32 = 0.3;
const SIMULATED_QUERIES: usize = 200;
const MAX_TEXT_CHARS: usize = 600;

/// Persistent UI state, mutated by widgets.
#[derive(Debug, Clone)]
pub struct UiState {
    /// Slider value; only applied when the user releases the slider.
    pub requested_node_count: u32,
    pub filter_anomalies: bool,
    pub point_scale: f32,
    pub auto_rotate: bool,
    /// A file is being dragged over the window (native only).
    pub hovering_file: bool,
    pub dropped_files: Vec<DroppedFileInfo>,
    /// File currently being parsed in the background (web worker).
    pub loading: Option<String>,
    pub rag: RagUi,
    pub agent: AgentUi,
    pub view: ViewMode,
}

/// Which scene is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewMode {
    /// Embedding point cloud (+ RAG retrieval overlay).
    #[default]
    VectorSpace,
    /// Aggregated agent behavior-flow graph.
    AgentFlow,
}

/// Which runs the agent run list shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunFilter {
    #[default]
    All,
    Failed,
    Loops,
    Costly,
    Slow,
}

/// Agent-flow controls and selection.
#[derive(Debug, Clone)]
pub struct AgentUi {
    /// Focused flow-graph node.
    pub focus: Option<usize>,
    /// Selected run (index into the trace list): shows its timeline and path.
    pub selected: Option<usize>,
    pub filter: RunFilter,
    pub show_labels: bool,
    pub flow: bool,
    pub edge_width: f32,
    /// Hide transitions seen fewer times than this.
    pub min_count: u32,
    listed_selected: Option<usize>,
}

impl Default for AgentUi {
    fn default() -> Self {
        Self {
            focus: None,
            selected: None,
            filter: RunFilter::All,
            show_labels: true,
            flow: true,
            edge_width: 1.0,
            min_count: 1,
            listed_selected: None,
        }
    }
}

/// Read-only view of loaded agent traces for the panel.
pub struct AgentView<'a> {
    pub name: &'a str,
    pub traces: &'a [Trace],
    pub graph: &'a FlowGraph,
    pub stats: &'a TraceStats,
}

#[derive(Debug, Clone, Default)]
pub struct AgentActions {
    /// Generate this many simulated runs.
    pub simulate: Option<usize>,
    pub relayout: bool,
    pub clear: bool,
}

/// A text label anchored at a projected 3D position (egui points).
pub struct SceneLabel {
    pub pos: egui::Pos2,
    pub text: String,
    pub color: Color32,
}

/// Which queries the retrieval list shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueryFilter {
    #[default]
    All,
    Weak,
    Errors,
}

/// Retrieval-overlay controls.
#[derive(Debug, Clone)]
pub struct RagUi {
    pub show_lines: bool,
    pub show_queries: bool,
    pub flow: bool,
    /// Line width multiplier (logical px).
    pub line_width: f32,
    /// Hide edges whose normalized score is below this.
    pub min_score: f32,
    pub cloud_brightness: f32,
    /// Focused query (index into the overlay's placed queries).
    pub focus: Option<usize>,
    pub playing: bool,
    /// Top-1 score under which a query is "weak"; `None` = automatic.
    pub weak_threshold: Option<f32>,
    pub filter: QueryFilter,
    /// Focus at the last list draw; a change scrolls the list to the new row.
    listed_focus: Option<usize>,
}

impl Default for RagUi {
    fn default() -> Self {
        Self {
            show_lines: true,
            show_queries: true,
            flow: true,
            line_width: 1.0,
            min_score: 0.0,
            cloud_brightness: RAG_CLOUD_BRIGHTNESS,
            focus: None,
            playing: false,
            weak_threshold: None,
            filter: QueryFilter::All,
            listed_focus: None,
        }
    }
}

/// Read-only view of the loaded retrieval log for the panel.
pub struct RagView<'a> {
    pub name: &'a str,
    pub records: &'a [RetrievalRecord],
    pub overlay: &'a RetrievalOverlay,
}

#[derive(Debug, Clone, Default)]
pub struct RagActions {
    /// Generate this many simulated queries against the current dataset.
    pub simulate: Option<usize>,
    pub clear: bool,
    /// Rebuild the overlay (e.g. the weak threshold changed).
    pub rebuild: bool,
}

impl UiState {
    pub fn new(node_count: u32) -> Self {
        Self {
            requested_node_count: node_count,
            filter_anomalies: false,
            point_scale: 1.0,
            auto_rotate: false,
            hovering_file: false,
            dropped_files: Vec::new(),
            loading: None,
            rag: RagUi::default(),
            agent: AgentUi::default(),
            view: ViewMode::default(),
        }
    }

    pub fn push_dropped_file(&mut self, info: DroppedFileInfo) {
        self.dropped_files.insert(0, info);
        self.dropped_files.truncate(MAX_DROPPED_HISTORY);
    }
}

/// Read-only per-frame statistics displayed by the panel.
#[derive(Debug, Clone, Default)]
pub struct UiStats {
    pub fps: f32,
    pub frame_ms: f32,
    pub node_count: u32,
    pub anomaly_count: usize,
    pub backend: String,
    pub adapter_name: String,
    /// "Synthetic (8 clusters)" or the loaded file name.
    pub dataset_label: String,
}

/// Commands emitted by the UI for the app to execute after the egui pass.
#[derive(Debug, Clone, Default)]
pub struct UiActions {
    pub regenerate: Option<u32>,
    pub reset_camera: bool,
}

pub fn draw(ctx: &egui::Context, state: &mut UiState, stats: &UiStats) -> UiActions {
    let mut actions = UiActions::default();


    egui::Window::new("VectorLens")
        .anchor(Align2::LEFT_TOP, [14.0, 14.0])
        .auto_sized()
        .collapsible(true)
        .title_bar(true)
        .frame(panel_frame())
        .show(ctx, |ui| {
            panel_body(ui, "main-panel", 280.0, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;

            ui.horizontal(|ui| {
                ui.label("View");
                ui.selectable_value(&mut state.view, ViewMode::VectorSpace, "Vector space");
                ui.selectable_value(&mut state.view, ViewMode::AgentFlow, "Agent flow");
            });
            ui.separator();

            // ---- Live stats ------------------------------------------------
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{:.0} FPS", stats.fps)).size(22.0).strong().color(ACCENT));
                ui.label(RichText::new(format!("{:.2} ms", stats.frame_ms)).weak());
            });
            ui.label(RichText::new(format!("{} Nodes", format_thousands(stats.node_count as u64))).strong());
            ui.label(RichText::new(format!("Dataset: {}", stats.dataset_label)).small());
            ui.label(
                RichText::new(format!("{} anomalies", format_thousands(stats.anomaly_count as u64)))
                    .color(DANGER),
            );
            ui.label(format!("Backend: {}", stats.backend));
            // Browsers usually hide the adapter name for privacy.
            if !stats.adapter_name.is_empty() {
                ui.label(RichText::new(&stats.adapter_name).small().weak());
            }

            ui.separator();

            // ---- Dataset ---------------------------------------------------
            let slider = ui.add(
                egui::Slider::new(&mut state.requested_node_count, MIN_NODE_COUNT..=MAX_NODE_COUNT)
                    .step_by(10_000.0)
                    .custom_formatter(|v, _| format_thousands(v as u64))
                    .text("nodes"),
            );
            // Regenerate on release (or keyboard/typed edits), not on every drag tick.
            if (slider.drag_stopped() || (slider.changed() && !slider.dragged()))
                && state.requested_node_count != stats.node_count
            {
                actions.regenerate = Some(state.requested_node_count);
            }
            ui.horizontal(|ui| {
                for preset in [10_000, 100_000, 250_000, 500_000] {
                    if ui.small_button(format!("{}k", preset / 1000)).clicked() {
                        state.requested_node_count = preset;
                        actions.regenerate = Some(preset);
                    }
                }
            });

            ui.separator();

            // ---- Display ---------------------------------------------------
            ui.checkbox(&mut state.filter_anomalies, "Highlight anomalies only (flags == 2)");
            ui.add(egui::Slider::new(&mut state.point_scale, 0.2..=5.0).text("point size").logarithmic(true));
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.auto_rotate, "Auto-rotate");
                if ui.button("Reset camera").on_hover_text("R").clicked() {
                    actions.reset_camera = true;
                }
            });
            ui.label(
                RichText::new("L-drag orbit | R-drag / Shift+L-drag pan | wheel zoom")
                    .small()
                    .weak(),
            );

            ui.separator();

            // ---- File drop zone ---------------------------------------------
            let (stroke_color, hint) = if state.hovering_file {
                (ACCENT, "Release to load file...")
            } else {
                (Color32::from_gray(90), "Drop .parquet (vectors), RAG logs or agent traces (.json / .jsonl)")
            };
            Frame::new()
                .stroke(Stroke::new(1.0, stroke_color))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(hint).small());
                    if let Some(name) = &state.loading {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(RichText::new(format!("Parsing {name} in background...")).small().color(ACCENT));
                        });
                    }
                    egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                        for file in &state.dropped_files {
                            ui.label(
                                RichText::new(format!("{}  ({})", file.name, format_bytes(file.size_bytes)))
                                    .strong()
                                    .small(),
                            );
                            ui.label(RichText::new(&file.summary).small().weak());
                        }
                    });
                });
            })
        });

    actions
}

fn panel_frame() -> Frame {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(10, 12, 22, 205))
        .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(0, 230, 255, 60)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Panels scroll instead of running off small screens.
fn max_panel_height(ctx: &egui::Context) -> f32 {
    (ctx.content_rect().height() - 90.0).max(160.0)
}

/// Panel content: a fixed width (so text wraps inside auto-sized windows) in
/// a vertical scroll area that shrinks to fit and caps at the screen height.
/// Panels are auto-sized windows because a non-resizable egui window keeps
/// the largest size it ever had.
fn panel_body<R>(ui: &mut egui::Ui, id: &str, width: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let max_height = max_panel_height(ui.ctx());
    egui::ScrollArea::vertical()
        .id_salt(id)
        .max_height(max_height)
        .show(ui, |ui| {
            ui.set_width(width);
            add(ui)
        })
        .inner
}

fn status_color(status: QueryStatus) -> Color32 {
    match status {
        QueryStatus::Ok => GOLD,
        QueryStatus::Weak => WARN,
        QueryStatus::Error => DANGER,
    }
}

pub fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}...", &text[..cut]),
        None => text.to_owned(),
    }
}

fn fmt_score(score: Option<f32>) -> String {
    score.map_or_else(|| "-".to_owned(), |s| format!("{s:.3}"))
}

/// Right-hand "RAG Retrieval" panel: load / simulate, stats, display
/// controls, replay, query list and the focused query's details.
pub fn draw_rag(ctx: &egui::Context, state: &mut RagUi, view: Option<RagView<'_>>) -> RagActions {
    let mut actions = RagActions::default();
    egui::Window::new("RAG Retrieval")
        .anchor(Align2::RIGHT_TOP, [-14.0, 14.0])
        .auto_sized()
        .collapsible(true)
        .frame(panel_frame())
        .show(ctx, |ui| {
            panel_body(ui, "rag-panel", 340.0, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            let Some(view) = view else {
                ui.label(RichText::new("Drop a retrieval log (.json / .jsonl) onto the canvas").small());
                ui.label(
                    RichText::new("One record per query: query, retrieved [{chunk_id, score, rank}], optional x/y/z")
                        .small()
                        .weak(),
                );
                if ui.button(format!("Simulate {SIMULATED_QUERIES} queries on this dataset")).clicked() {
                    actions.simulate = Some(SIMULATED_QUERIES);
                }
                return;
            };
            let overlay = view.overlay;
            let stats = &overlay.stats;

            // ---- Stats ----------------------------------------------------------
            ui.label(RichText::new(view.name).strong());
            egui::Grid::new("rag-stats").num_columns(2).spacing([16.0, 2.0]).show(ui, |ui| {
                ui.label("Queries");
                ui.label(format!("{} / {}", format_thousands(overlay.queries.len() as u64), format_thousands(stats.records as u64)));
                ui.end_row();
                ui.label("Hits (edges)");
                ui.label(format_thousands(overlay.edges.len() as u64));
                ui.end_row();
                if stats.unmatched_hits > 0 {
                    ui.label(RichText::new("Unmatched hit IDs").color(WARN));
                    ui.label(RichText::new(format_thousands(stats.unmatched_hits as u64)).color(WARN));
                    ui.end_row();
                }
                ui.label(RichText::new("Weak retrievals").color(WARN));
                ui.label(RichText::new(format_thousands(stats.weak as u64)).color(WARN));
                ui.end_row();
                ui.label(RichText::new("Errors").color(DANGER));
                ui.label(RichText::new(format_thousands(stats.errors as u64)).color(DANGER));
                ui.end_row();
                ui.label("Mean top-1 score");
                ui.label(fmt_score(stats.mean_top_score));
                ui.end_row();
            });
            if stats.hits > 0 && stats.unmatched_hits == stats.hits {
                ui.label(
                    RichText::new("No chunk IDs matched the loaded dataset. Load the chunk file this log refers to.")
                        .small()
                        .color(WARN),
                );
            }

            ui.separator();

            // ---- Display ----------------------------------------------------------
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.show_lines, "Edges");
                ui.checkbox(&mut state.show_queries, "Queries");
                ui.checkbox(&mut state.flow, "Flow");
            });
            ui.add(egui::Slider::new(&mut state.min_score, 0.0..=1.0).text("min relevance"));
            ui.add(egui::Slider::new(&mut state.line_width, 0.3..=3.0).text("edge width"));
            ui.add(egui::Slider::new(&mut state.cloud_brightness, 0.02..=1.0).text("cloud brightness"));
            if let Some((lo, hi)) = stats.score_range.filter(|(lo, hi)| hi > lo) {
                ui.horizontal(|ui| {
                    let mut threshold = state.weak_threshold.or(stats.weak_threshold).unwrap_or(lo);
                    let slider = ui.add(egui::Slider::new(&mut threshold, lo..=hi).text("weak if top-1 <"));
                    if slider.changed() {
                        state.weak_threshold = Some(threshold);
                        actions.rebuild = true;
                    }
                    if state.weak_threshold.is_some() && ui.small_button("auto").clicked() {
                        state.weak_threshold = None;
                        actions.rebuild = true;
                    }
                });
            }

            // ---- Replay -----------------------------------------------------------
            let count = overlay.queries.len();
            ui.horizontal(|ui| {
                if ui.button("<").on_hover_text("Previous query (Left arrow)").clicked() && count > 0 {
                    state.focus = Some(state.focus.map_or(count - 1, |f| (f + count - 1) % count));
                }
                if ui.button(if state.playing { "Pause" } else { "Replay" }).clicked() {
                    state.playing = !state.playing;
                }
                if ui.button(">").on_hover_text("Next query (Right arrow)").clicked() && count > 0 {
                    state.focus = Some(state.focus.map_or(0, |f| (f + 1) % count));
                }
                if state.focus.is_some() && ui.button("Unfocus").on_hover_text("Esc").clicked() {
                    state.focus = None;
                    state.playing = false;
                }
            });
            ui.horizontal(|ui| {
                if ui.small_button(format!("Simulate {SIMULATED_QUERIES} more")).clicked() {
                    actions.simulate = Some(SIMULATED_QUERIES);
                }
                if ui.small_button("Close log").clicked() {
                    actions.clear = true;
                }
            });

            ui.separator();

            // ---- Query list -------------------------------------------------------
            ui.horizontal(|ui| {
                ui.label(RichText::new("Queries").strong());
                ui.selectable_value(&mut state.filter, QueryFilter::All, "All");
                ui.selectable_value(&mut state.filter, QueryFilter::Weak, "Weak");
                ui.selectable_value(&mut state.filter, QueryFilter::Errors, "Errors");
            });
            // Focus changed elsewhere (replay, keys, 3D click): bring its row into view.
            let scroll_to_focus = state.focus != state.listed_focus;
            state.listed_focus = state.focus;
            egui::ScrollArea::vertical()
                .id_salt("rag-query-list")
                .max_height(160.0)
                .show(ui, |ui| {
                    for (i, q) in overlay.queries.iter().enumerate() {
                        let keep = match state.filter {
                            QueryFilter::All => true,
                            QueryFilter::Weak => q.status == QueryStatus::Weak,
                            QueryFilter::Errors => q.status == QueryStatus::Error,
                        };
                        if !keep {
                            continue;
                        }
                        let record = &view.records[q.record];
                        let text = RichText::new(format!(
                            "{}  {}  {}",
                            fmt_score(q.top_score),
                            record.id,
                            truncate(&record.query, 48)
                        ))
                        .small()
                        .color(status_color(q.status));
                        let selected = state.focus == Some(i);
                        let response = ui.selectable_label(selected, text);
                        if selected && scroll_to_focus {
                            response.scroll_to_me(Some(egui::Align::Center));
                        }
                        if response.clicked() {
                            state.focus = if selected { None } else { Some(i) };
                            state.listed_focus = state.focus;
                            state.playing = false;
                        }
                    }
                });

            // ---- Focused query ------------------------------------------------------
            let Some(q) = state.focus.and_then(|f| overlay.queries.get(f)) else {
                ui.label(RichText::new("Click a query (list or 3D ring) to inspect it").small().weak());
                return;
            };
            let record = &view.records[q.record];
            ui.separator();
            ui.label(RichText::new(truncate(&record.query, MAX_TEXT_CHARS)).strong().color(status_color(q.status)));
            let mut meta = vec![format!("id {}", record.id)];
            if let Some(t) = &record.timestamp {
                meta.push(t.clone());
            }
            if let Some(ms) = record.latency_ms {
                meta.push(format!("{ms:.0} ms"));
            }
            meta.push(format!("top-1 {}", fmt_score(q.top_score)));
            ui.label(RichText::new(meta.join("  |  ")).small().weak());
            if let Some(err) = &record.error {
                ui.label(RichText::new(format!("Error: {}", truncate(err, MAX_TEXT_CHARS))).small().color(DANGER));
            }
            egui::ScrollArea::vertical()
                .id_salt("rag-hits")
                .max_height(130.0)
                .show(ui, |ui| {
                    egui::Grid::new("rag-hits-grid").num_columns(3).striped(true).show(ui, |ui| {
                        ui.label(RichText::new("rank").small().weak());
                        ui.label(RichText::new("chunk").small().weak());
                        ui.label(RichText::new("score").small().weak());
                        ui.end_row();
                        for hit in &record.hits {
                            let linked = q.matched.iter().any(|m| m.rank == hit.rank);
                            ui.label(RichText::new(hit.rank.to_string()).small());
                            let key = RichText::new(truncate(&hit.key.to_string(), 32)).small();
                            ui.label(if linked { key } else { key.color(WARN) })
                                .on_hover_text(if linked { "Highlighted in 3D" } else { "Not found in the loaded dataset" });
                            ui.label(RichText::new(fmt_score(hit.score)).small());
                            ui.end_row();
                        }
                    });
                });
            if let Some(answer) = &record.answer {
                egui::CollapsingHeader::new("Answer").show(ui, |ui| {
                    ui.label(RichText::new(truncate(answer, MAX_TEXT_CHARS)).small());
                });
            }
            })
        });
    actions
}

fn rgb(c: [f32; 3]) -> Color32 {
    Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8)
}

pub fn kind_color32(kind: SpanKind) -> Color32 {
    rgb(kind_color(kind))
}

fn run_status_color(status: TraceStatus) -> Color32 {
    match status {
        TraceStatus::Ok => Color32::from_rgb(80, 230, 140),
        TraceStatus::Recovered => WARN,
        TraceStatus::Failed => DANGER,
    }
}

fn finding_color(kind: FindingKind) -> Color32 {
    match kind {
        FindingKind::Loop => WARN,
        FindingKind::HighCost => GOLD,
        FindingKind::Slow => Color32::from_rgb(120, 170, 255),
        FindingKind::ErrorRoot => DANGER,
    }
}

pub fn fmt_ms(ms: f64) -> String {
    if ms >= 1_000.0 { format!("{:.1} s", ms / 1_000.0) } else { format!("{ms:.0} ms") }
}

fn fmt_tokens(tokens: u64) -> String {
    match tokens {
        t if t >= 1_000_000 => format!("{:.1}M", t as f64 / 1e6),
        t if t >= 1_000 => format!("{:.1}k", t as f64 / 1e3),
        t => t.to_string(),
    }
}

fn run_matches(trace: &Trace, filter: RunFilter) -> bool {
    match filter {
        RunFilter::All => true,
        RunFilter::Failed => trace.status == TraceStatus::Failed,
        RunFilter::Loops => trace.has_finding(FindingKind::Loop),
        RunFilter::Costly => trace.has_finding(FindingKind::HighCost),
        RunFilter::Slow => trace.has_finding(FindingKind::Slow),
    }
}

/// Labels for flow-graph nodes, painted below the panels.
pub fn draw_labels(ctx: &egui::Context, labels: &[SceneLabel]) {
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::unique("scene-labels")));
    for label in labels {
        painter.text(
            label.pos + egui::vec2(0.0, 9.0),
            Align2::CENTER_TOP,
            &label.text,
            egui::FontId::proportional(11.0),
            label.color,
        );
    }
}

/// Right-hand "Agent Traces" panel.
pub fn draw_agent(ctx: &egui::Context, state: &mut AgentUi, view: Option<AgentView<'_>>) -> AgentActions {
    let mut actions = AgentActions::default();
    egui::Window::new("Agent Traces")
        .anchor(Align2::RIGHT_TOP, [-14.0, 14.0])
        .auto_sized()
        .collapsible(true)
        .frame(panel_frame())
        .show(ctx, |ui| {
            panel_body(ui, "agent-panel", 350.0, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            let Some(view) = view else {
                ui.label(RichText::new("Drop agent traces (.jsonl spans or OpenTelemetry OTLP .json)").small());
                if ui.button("Simulate 300 agent runs").clicked() {
                    actions.simulate = Some(300);
                }
                return;
            };
            let s = view.stats;
            let pct = |n: usize| if s.runs == 0 { 0.0 } else { n as f32 * 100.0 / s.runs as f32 };

            // ---- Stats ----------------------------------------------------------
            ui.label(RichText::new(view.name).strong());
            egui::Grid::new("agent-stats").num_columns(2).spacing([16.0, 2.0]).show(ui, |ui| {
                ui.label("Runs");
                ui.label(format_thousands(s.runs as u64));
                ui.end_row();
                ui.label(RichText::new("Failed").color(DANGER));
                ui.label(RichText::new(format!("{} ({:.1}%)", s.failed, pct(s.failed))).color(DANGER));
                ui.end_row();
                ui.label(RichText::new("Recovered").color(WARN));
                ui.label(RichText::new(format!("{} ({:.1}%)", s.recovered, pct(s.recovered))).color(WARN));
                ui.end_row();
                ui.label("Steps");
                ui.label(format_thousands(s.spans as u64));
                ui.end_row();
                ui.label("Tokens / cost");
                ui.label(format!("{}{}", fmt_tokens(s.tokens), s.cost.map_or(String::new(), |c| format!("  /  ${c:.2}"))));
                ui.end_row();
                ui.label("Run time p50 / p95");
                ui.label(format!("{} / {}", fmt_ms(s.p50_ms), fmt_ms(s.p95_ms)));
                ui.end_row();
            });
            ui.horizontal_wrapped(|ui| {
                for (kind, n) in [
                    (FindingKind::Loop, s.loops),
                    (FindingKind::ErrorRoot, s.error_roots),
                    (FindingKind::HighCost, s.high_cost),
                    (FindingKind::Slow, s.slow),
                ] {
                    ui.label(RichText::new(format!("{n} {}", kind.label())).small().color(finding_color(kind)));
                }
                ui.label(RichText::new("runs flagged").small().weak());
            });

            ui.separator();

            // ---- Graph controls -------------------------------------------------
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.show_labels, "Labels");
                ui.checkbox(&mut state.flow, "Flow");
                if ui.button("Re-layout").clicked() {
                    actions.relayout = true;
                }
            });
            ui.add(egui::Slider::new(&mut state.edge_width, 0.3..=3.0).text("edge width"));
            let max_count = view.graph.edges.iter().map(|e| e.count).max().unwrap_or(1).max(2);
            ui.add(egui::Slider::new(&mut state.min_count, 1..=max_count).logarithmic(true).text("min transitions"));
            ui.label(
                RichText::new("Node = step type, edge = 'followed by' (width = frequency, red = in failed runs). Pulsing = loops / failing step.")
                    .small()
                    .weak(),
            );

            // ---- Focused step ---------------------------------------------------
            if let Some(node) = state.focus.and_then(|f| view.graph.nodes.get(f).map(|n| (f, n))) {
                let (f, n) = node;
                ui.separator();
                let color = n.kind.map_or(Color32::WHITE, kind_color32);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(n.label()).strong().color(color));
                    if ui.small_button("x").on_hover_text("Unfocus (Esc)").clicked() {
                        state.focus = None;
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "{} visits in {} runs | errors {:.0}% | avg {}",
                        format_thousands(n.visits as u64),
                        n.runs,
                        n.error_rate() * 100.0,
                        fmt_ms(n.mean_ms())
                    ))
                    .small(),
                );
                if n.tokens > 0 || n.cost > 0.0 {
                    ui.label(RichText::new(format!("{} tokens | ${:.3}", fmt_tokens(n.tokens), n.cost)).small().weak());
                }
                if n.loop_visits > 0 || n.self_repeats > 0 {
                    ui.label(
                        RichText::new(format!("{} visits inside loops | repeated itself {}x", n.loop_visits, n.self_repeats))
                            .small()
                            .color(WARN),
                    );
                }
                let (out, inc) = view.graph.transitions(f);
                let edge_row = |ui: &mut egui::Ui, arrow: &str, other: usize, e: &crate::agent::flow::FlowEdge| {
                    let fail = e.failed_runs as f32 * 100.0 / e.count as f32;
                    let text = format!("{arrow} {}  x{}{}", view.graph.nodes[other].label(), e.count, if fail > 0.0 { format!("  ({fail:.0}% failed runs)") } else { String::new() });
                    ui.label(RichText::new(text).small().color(if fail >= 50.0 { DANGER } else { Color32::LIGHT_GRAY }));
                };
                for e in out.iter().take(4) {
                    edge_row(ui, "->", e.to, e);
                }
                for e in inc.iter().take(3) {
                    edge_row(ui, "<-", e.from, e);
                }
            }

            ui.separator();

            // ---- Runs -----------------------------------------------------------
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Runs").strong());
                for (filter, label) in [
                    (RunFilter::All, "All"),
                    (RunFilter::Failed, "Failed"),
                    (RunFilter::Loops, "Loops"),
                    (RunFilter::Costly, "Costly"),
                    (RunFilter::Slow, "Slow"),
                ] {
                    ui.selectable_value(&mut state.filter, filter, label);
                }
            });
            if let Some(f) = state.focus {
                ui.label(RichText::new(format!("through {}", view.graph.nodes[f].label())).small().weak());
            }
            let scroll_to_selected = state.selected != state.listed_selected;
            state.listed_selected = state.selected;
            egui::ScrollArea::vertical().id_salt("agent-runs").max_height(190.0).show(ui, |ui| {
                for (i, trace) in view.traces.iter().enumerate() {
                    let through_focus = state.focus.is_none_or(|f| view.graph.paths[i].contains(&f));
                    if !run_matches(trace, state.filter) || !through_focus {
                        continue;
                    }
                    let badges: String = [FindingKind::Loop, FindingKind::ErrorRoot, FindingKind::HighCost, FindingKind::Slow]
                        .into_iter()
                        .filter(|k| trace.has_finding(*k))
                        .map(|k| format!(" [{}]", k.label()))
                        .collect();
                    let text = RichText::new(format!(
                        "{}  {} steps  {}  {}{badges}",
                        trace.id,
                        trace.actions().count(),
                        fmt_ms(trace.duration_ms()),
                        fmt_tokens(trace.tokens)
                    ))
                    .small()
                    .color(run_status_color(trace.status));
                    let selected = state.selected == Some(i);
                    let response = ui.selectable_label(selected, text);
                    if selected && scroll_to_selected {
                        response.scroll_to_me(Some(egui::Align::Center));
                    }
                    if response.clicked() {
                        state.selected = if selected { None } else { Some(i) };
                        state.listed_selected = state.selected;
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.small_button("Simulate 300 runs").clicked() {
                    actions.simulate = Some(300);
                }
                if ui.small_button("Close traces").clicked() {
                    actions.clear = true;
                }
            });
            })
        });
    actions
}

fn span_tooltip(ui: &mut egui::Ui, span: &Span) {
    ui.label(RichText::new(format!("{}  ({})", span.name, span.kind.label())).strong().color(kind_color32(span.kind)));
    let mut meta = vec![fmt_ms(span.duration_ms())];
    if let Some(agent) = &span.agent {
        meta.push(format!("agent {agent}"));
    }
    if span.tokens() > 0 {
        meta.push(format!("{} in / {} out tokens", span.input_tokens, span.output_tokens));
    }
    if let Some(cost) = span.cost {
        meta.push(format!("${cost:.4}"));
    }
    ui.label(RichText::new(meta.join(" | ")).small());
    if let Some(err) = &span.error {
        ui.label(RichText::new(format!("Error: {}", truncate(err, 300))).small().color(DANGER));
    }
    if let Some(input) = &span.input {
        ui.label(RichText::new(format!("in: {}", truncate(input, 300))).small().weak());
    }
    if let Some(output) = &span.output {
        ui.label(RichText::new(format!("out: {}", truncate(output, 300))).small().weak());
    }
}

/// Bottom "run timeline" window: waterfall of the selected run's spans.
/// Clicking a span focuses its step in the flow graph.
pub fn draw_timeline(ctx: &egui::Context, state: &mut AgentUi, trace: &Trace, graph: &FlowGraph) {
    let screen = ctx.content_rect();
    let width = (screen.width() - 40.0).clamp(320.0, 1100.0);
    let mut open = true;
    egui::Window::new(format!("Run {}", trace.id))
        .id(egui::Id::unique("agent-timeline"))
        .anchor(Align2::CENTER_BOTTOM, [0.0, -14.0])
        .open(&mut open)
        .resizable(false)
        .collapsible(true)
        .frame(panel_frame())
        .fixed_size([width, 0.0])
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(trace.status.label()).strong().color(run_status_color(trace.status)));
                ui.label(format!(
                    "{}  |  {} steps  |  {} tokens{}",
                    fmt_ms(trace.duration_ms()),
                    trace.spans.len(),
                    fmt_tokens(trace.tokens),
                    trace.cost.map_or(String::new(), |c| format!("  |  ${c:.3}"))
                ));
            });
            for f in &trace.findings {
                ui.label(RichText::new(format!("{}: {}", f.kind.label(), f.message)).small().color(finding_color(f.kind)));
            }

            let flagged: std::collections::HashMap<usize, FindingKind> =
                trace.findings.iter().flat_map(|f| f.spans.iter().map(move |&s| (s, f.kind))).collect();
            let t0 = trace.start_ms;
            let total = trace.duration_ms().max(1.0);
            let label_w = 240.0f32;
            let row_h = 16.0;
            egui::ScrollArea::vertical().id_salt("timeline-rows").max_height((screen.height() * 0.3).clamp(120.0, 260.0)).show(ui, |ui| {
                for i in trace.tree_order() {
                    let span = &trace.spans[i];
                    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), row_h), egui::Sense::click());
                    let painter = ui.painter_at(rect);
                    if response.hovered() {
                        painter.rect_filled(rect, 2.0, Color32::from_white_alpha(12));
                    }
                    let color = kind_color32(span.kind);
                    let indent = 10.0 * span.depth.min(8) as f32;
                    painter.text(
                        rect.left_center() + egui::vec2(indent, 0.0),
                        Align2::LEFT_CENTER,
                        truncate(&format!("{} {}", span.kind.label(), span.name), 34),
                        egui::FontId::proportional(11.0),
                        if span.kind.is_action() { color } else { Color32::GRAY },
                    );
                    let bar_area = egui::Rect::from_min_max(rect.min + egui::vec2(label_w, 2.0), rect.max - egui::vec2(60.0, 2.0));
                    let x0 = bar_area.left() + bar_area.width() * ((span.start_ms - t0) / total) as f32;
                    let x1 = (bar_area.left() + bar_area.width() * ((span.end_ms - t0) / total) as f32).max(x0 + 2.0);
                    let bar = egui::Rect::from_min_max(egui::pos2(x0, bar_area.top()), egui::pos2(x1, bar_area.bottom()));
                    let fill = if span.error.is_some() { DANGER } else { color.gamma_multiply(0.75) };
                    painter.rect_filled(bar, 2.0, fill);
                    if let Some(kind) = flagged.get(&i) {
                        painter.rect_stroke(bar.expand(1.5), 2.0, Stroke::new(1.5, finding_color(*kind)), egui::StrokeKind::Outside);
                    }
                    painter.text(
                        egui::pos2(x1 + 4.0, rect.center().y),
                        Align2::LEFT_CENTER,
                        fmt_ms(span.duration_ms()),
                        egui::FontId::proportional(10.0),
                        Color32::GRAY,
                    );
                    let clicked = response.clicked();
                    response.on_hover_ui(|ui| span_tooltip(ui, span));
                    if clicked {
                        state.focus = graph.node_of(span);
                    }
                }
            });
        });
    if !open {
        state.selected = None;
    }
}

/// `1234567` -> `"1,234,567"`.
pub fn format_thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::format_thousands;

    #[test]
    fn thousands_separators() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(999), "999");
        assert_eq!(format_thousands(100_000), "100,000");
        assert_eq!(format_thousands(1_234_567), "1,234,567");
    }
}
