//! VectorLens: a cross-platform (macOS Metal / Web WebGPU+WebGL2) engine for
//! rendering 100k+ point RAG vector spaces and Agent traces at 60 fps.
//!
//! Module map:
//! - [`gpu_types`] - `#[repr(C)]` GPU structs (zero-copy via bytemuck)
//! - [`camera`]    - orbit camera + mouse controls
//! - [`dataset`]   - synthetic clustered embedding generator
//! - [`renderer`]  - instanced billboard pipeline (`shader.wgsl`)
//! - [`ui`]        - egui control panel
//! - [`ingest`]    - drag-and-drop file inspection
//! - [`parquet_loader`] - Parquet -> nodes (column-pruned, shared native/web)
//! - [`range_reader`] - on-demand byte ranges (File.slice / HTTP Range) for huge files
//! - [`retrieval`] - RAG retrieval logs -> query/edge overlay on the chunk cloud
//! - [`agent`] - agent traces: parsing, problem detection, behavior-flow graph
//!
//! This file owns the winit [`ApplicationHandler`] state machine and the
//! platform entry points: [`run_native`] (desktop) and `start_web` (wasm).

pub mod agent;
pub mod camera;
pub mod dataset;
pub mod gpu_types;
pub mod ingest;
pub mod parquet_loader;
pub mod range_reader;
pub mod renderer;
pub mod retrieval;
pub mod ui;

use std::sync::Arc;

use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::agent::{FlowGraph, FlowStyle, GpuFlowLayout, Trace, TraceStats};
use crate::camera::OrbitCamera;
use crate::dataset::LoadedData;
use crate::gpu_types::{LineParams, NO_FOCUS, RenderParams};
use crate::parquet_loader::ParquetDataset;
use crate::renderer::{LINE_SHADER, LineRenderer, POINT_SHADER, PointRenderer};
use crate::retrieval::{RetrievalOverlay, RetrievalRecord};
use crate::ui::{UiState, UiStats, ViewMode};

const DATASET_SEED: u64 = 0x5EED_0A11;
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.006,
    g: 0.007,
    b: 0.016,
    a: 1.0,
};
const FPS_SAMPLE_SECS: f32 = 0.5;
const SYNTHETIC_LABEL: &str = "Synthetic (8 clusters)";
/// Seconds per query during retrieval replay.
const REPLAY_STEP_SECS: f32 = 1.6;
/// Camera distance when flying to a focused query.
const FOCUS_DISTANCE: f32 = 55.0;
/// Minimum time between layout position readbacks (labels / picking) while it moves.
const LAYOUT_READBACK_INTERVAL_MS: u128 = 150;
/// Max cursor travel (px) between press and release that still counts as a click.
const CLICK_SLOP_PX: f64 = 5.0;

/// Custom events delivered through the winit event loop.
pub enum UserEvent {
    /// Async GPU initialisation finished (used on the web, where wgpu setup
    /// cannot block the main thread).
    GraphicsReady(Box<Engine>),
    /// Raw bytes of a dropped file (web `load_file_from_web`, or an embedder).
    /// Parquet files are parsed, anything else is inspected and summarised.
    FileDropped {
        name: String,
        size_bytes: u64,
        bytes: Vec<u8>,
    },
    /// A file started parsing elsewhere (Web Worker); show progress in the UI.
    LoadingStarted { name: String },
    /// A dataset produced outside the event loop (Web Worker), or the error
    /// that prevented it. `Ok` holds the data and a human-readable summary.
    DatasetLoaded {
        name: String,
        size_bytes: u64,
        result: Result<(LoadedData, String), String>,
    },
    /// A Parquet file already parsed outside the event loop (web
    /// `load_parquet_from_web`), ready to replace the current dataset.
    ParquetParsed {
        name: String,
        size_bytes: u64,
        result: Result<ParquetDataset, String>,
        elapsed_ms: f64,
    },
}

/// All GPU + UI state for one window. Created asynchronously once a window exists.
pub struct Engine {
    window: Arc<Window>,
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    points: PointRenderer,
    /// Query rings + highlighted retrieved chunks.
    overlay_points: PointRenderer,
    /// Query -> chunk edges.
    lines: LineRenderer,
    camera: OrbitCamera,
    /// CPU copy of the rendered dataset (needed to link retrieval logs).
    data: LoadedData,
    retrieval: Option<RetrievalState>,
    agent: Option<AgentState>,
    /// Agent flow graph nodes / transitions.
    agent_points: PointRenderer,
    agent_lines: LineRenderer,
    /// Style the agent geometry was last uploaded with (re-upload on change).
    agent_uploaded: Option<(Option<usize>, Option<usize>, u32)>,
    last_view: ViewMode,
    cursor: Option<PhysicalPosition<f64>>,
    press_position: Option<PhysicalPosition<f64>>,
    last_focus: Option<usize>,
    replay_timer: f32,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    ui: UiState,
    stats: UiStats,

    start_time: Instant,
    last_frame: Instant,
    fps_window_start: Instant,
    fps_frames: u32,
}

impl Engine {
    pub async fn new(window: Arc<Window>) -> Result<Self, String> {
        let (instance, surface) = create_instance_and_surface(window.clone()).await?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no suitable GPU adapter: {e}"))?;
        let info = adapter.get_info();
        log::info!("Adapter: {} ({:?})", info.name, info.backend);

        // Conservative limits, plus the adapter's real texture size (large /
        // Retina canvases) and buffer sizes (1M+ nodes = 48 MB+ buffers).
        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        required_limits.max_buffer_size = adapter_limits.max_buffer_size;
        required_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        // The graph-layout write-out pass binds 5 storage buffers (WebGPU guarantees 8).
        required_limits.max_storage_buffers_per_shader_stage = adapter_limits.max_storage_buffers_per_shader_stage;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vector-lens device"),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("failed to create device: {e}"))?;

        let size = clamp_size(window.inner_size(), &device);
        let mut config = surface
            .get_default_config(&adapter, size.width, size.height)
            .ok_or("surface is not supported by the adapter")?;
        let caps = surface.get_capabilities(&adapter);
        // egui-wgpu expects a non-sRGB (gamma-space) target; additive blending
        // in gamma space also gives the punchier neon look we want.
        config.format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        let mut points = PointRenderer::new(&device, config.format, "points", POINT_SHADER);
        let overlay_points = PointRenderer::new(&device, config.format, "overlay points", POINT_SHADER);
        let lines = LineRenderer::new(&device, config.format, "lines", LINE_SHADER);
        let agent_points = PointRenderer::new(&device, config.format, "agent nodes", POINT_SHADER);
        let agent_lines = LineRenderer::new(&device, config.format, "agent edges", LINE_SHADER);
        let camera = OrbitCamera::new(config.width, config.height);

        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&device, config.format, egui_wgpu::RendererOptions::default());

        let t0 = Instant::now();
        let nodes = dataset::generate(dataset::DEFAULT_NODE_COUNT, DATASET_SEED);
        points.upload(&device, &queue, &nodes)?;
        log::info!(
            "Generated + uploaded {} nodes in {:?} (GPU limit: {} nodes)",
            nodes.len(),
            t0.elapsed(),
            points.max_instances()
        );

        let stats = UiStats {
            node_count: points.count(),
            anomaly_count: dataset::count_anomalies(&nodes),
            backend: backend_label(info.backend).to_owned(),
            adapter_name: info.name.clone(),
            dataset_label: SYNTHETIC_LABEL.to_owned(),
            ..Default::default()
        };

        let now = Instant::now();
        Ok(Self {
            window,
            instance,
            surface,
            device,
            queue,
            config,
            points,
            overlay_points,
            lines,
            camera,
            data: LoadedData {
                nodes,
                ..Default::default()
            },
            retrieval: None,
            agent: None,
            agent_points,
            agent_lines,
            agent_uploaded: None,
            last_view: ViewMode::VectorSpace,
            cursor: None,
            press_position: None,
            last_focus: None,
            replay_timer: 0.0,
            egui_ctx,
            egui_state,
            egui_renderer,
            ui: UiState::new(dataset::DEFAULT_NODE_COUNT),
            stats,
            start_time: now,
            last_frame: now,
            fps_window_start: now,
            fps_frames: 0,
        })
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        let size = clamp_size(size, &self.device);
        if size.width == self.config.width && size.height == self.config.height {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        self.camera.resize(size.width, size.height);
    }

    /// Regenerate the synthetic dataset and re-upload the GPU buffer.
    pub fn regenerate(&mut self, count: u32) {
        let t0 = Instant::now();
        let data = LoadedData {
            nodes: dataset::generate(count, DATASET_SEED),
            ..Default::default()
        };
        match self.replace_data(data, SYNTHETIC_LABEL.to_owned()) {
            Ok(()) => log::info!("Regenerated {count} nodes in {:?}", t0.elapsed()),
            Err(err) => log::error!("{err}"),
        }
    }

    /// Swap the rendered dataset (GPU buffer + stats) and re-link any loaded
    /// retrieval log to the new points.
    fn replace_data(&mut self, data: LoadedData, label: String) -> Result<(), String> {
        self.points.upload(&self.device, &self.queue, &data.nodes)?;
        self.stats.node_count = self.points.count();
        self.stats.anomaly_count = dataset::count_anomalies(&data.nodes);
        self.stats.dataset_label = label;
        self.data = data;
        if self.retrieval.is_some() {
            self.rebuild_overlay();
        }
        Ok(())
    }

    /// Show a RAG retrieval log on top of the current dataset.
    pub fn load_retrieval(&mut self, name: &str, size_bytes: u64, records: Vec<RetrievalRecord>) {
        self.retrieval = Some(RetrievalState {
            name: name.to_owned(),
            records,
            overlay: RetrievalOverlay::default(),
        });
        self.ui.rag.focus = None;
        self.ui.rag.playing = false;
        self.ui.rag.weak_threshold = None;
        self.ui.rag.cloud_brightness = ui::RAG_CLOUD_BRIGHTNESS;
        self.rebuild_overlay();

        let summary = self.retrieval.as_ref().map(|r| r.summary()).unwrap_or_default();
        log::info!("Loaded retrieval log {name}: {summary}");
        self.ui.hovering_file = false;
        // Simulated logs (no file) are shown in the RAG panel only.
        if size_bytes > 0 {
            self.ui.push_dropped_file(ingest::DroppedFileInfo {
                name: name.to_owned(),
                size_bytes,
                kind: ingest::FileKind::Json,
                summary,
            });
        }
    }

    fn clear_retrieval(&mut self) {
        self.retrieval = None;
        self.ui.rag.focus = None;
        self.ui.rag.playing = false;
        self.rebuild_overlay();
    }

    /// Show agent traces as a behavior-flow graph (switches to the agent view).
    pub fn load_agent(&mut self, name: &str, size_bytes: u64, traces: Vec<Trace>) {
        let t0 = Instant::now();
        let graph = FlowGraph::build(&traces);
        let stats = TraceStats::compute(&traces);
        let summary = format!(
            "Agent traces: {} runs | {} failed | {} recovered | {} steps | {} step types | loops in {} runs",
            stats.runs,
            stats.failed,
            stats.recovered,
            stats.spans,
            graph.nodes.len().saturating_sub(3),
            stats.loops
        );
        log::info!("Loaded {name}: {summary} ({:?})", t0.elapsed());
        let layout = GpuFlowLayout::new(&self.device, &graph);
        self.agent = Some(AgentState {
            name: name.to_owned(),
            positions: agent::flow::normalize(&graph.seeds),
            traces,
            graph,
            stats,
            layout,
            last_readback: Instant::now(),
            final_readback_done: false,
        });
        self.ui.agent = ui::AgentUi::default();
        self.ui.view = ViewMode::AgentFlow;
        self.stats.agent_loaded = true;
        self.agent_uploaded = None;
        self.camera.reset_front();
        self.last_view = ViewMode::AgentFlow;
        self.ui.hovering_file = false;
        if size_bytes > 0 {
            self.ui.push_dropped_file(ingest::DroppedFileInfo {
                name: name.to_owned(),
                size_bytes,
                kind: ingest::FileKind::Json,
                summary,
            });
        }
    }

    fn clear_agent(&mut self) {
        self.agent = None;
        self.stats.agent_loaded = false;
        self.ui.view = ViewMode::VectorSpace;
        self.agent_uploaded = None;
        self.camera.reset();
    }

    /// Pick up layout readbacks and re-upload the agent geometry when its
    /// style changed. Positions themselves are written by the GPU layout.
    fn update_agent_scene(&mut self) {
        let Some(agent) = &mut self.agent else { return };
        if let Some(positions) = agent.layout.take_positions(&self.device, agent.graph.nodes.len()) {
            agent.positions = positions;
        }
        let a = &self.ui.agent;
        let key = (a.focus, a.selected, a.min_count);
        if self.agent_uploaded == Some(key) {
            return;
        }
        let path = a.selected.and_then(|s| agent.graph.paths.get(s)).map(Vec::as_slice);
        let style = FlowStyle {
            focus: a.focus,
            path,
            min_count: a.min_count,
        };
        let (points, edges, ends) = agent.graph.geometry(style, &agent.positions);
        let uploaded = self
            .agent_points
            .upload(&self.device, &self.queue, &points)
            .and_then(|()| self.agent_lines.upload(&self.device, &self.queue, &edges));
        if let Err(err) = uploaded {
            log::error!("agent graph: {err}");
        }
        agent.layout.set_edge_ends(&self.device, &self.queue, &ends);
        self.agent_uploaded = Some(key);
    }

    /// Encode the GPU layout (and a periodic position readback) for this frame.
    fn encode_agent_layout(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(agent) = &mut self.agent else { return };
        agent.layout.encode(&self.device, &self.queue, encoder, &self.agent_points, &self.agent_lines);
        let settled = agent.layout.is_settled();
        let due = if settled {
            !agent.final_readback_done
        } else {
            agent.last_readback.elapsed().as_millis() >= LAYOUT_READBACK_INTERVAL_MS
        };
        if due && agent.layout.request_readback(&self.device, encoder, &self.agent_points) {
            agent.last_readback = Instant::now();
            agent.final_readback_done = settled;
        }
    }

    /// Projected node labels for the agent flow view (egui points).
    fn agent_labels(&self, pixels_per_point: f32) -> Vec<ui::SceneLabel> {
        let (Some(agent), true) = (&self.agent, self.ui.agent.show_labels) else {
            return Vec::new();
        };
        let a = &self.ui.agent;
        let path = a.selected.and_then(|s| agent.graph.paths.get(s)).map(Vec::as_slice);
        let style = FlowStyle {
            focus: a.focus,
            path,
            min_count: a.min_count,
        };
        let positions = &agent.positions;
        let view_proj = self.camera.view_proj();
        let viewport = [self.config.width as f32, self.config.height as f32];
        let emphasized: Option<std::collections::HashSet<usize>> = (a.focus.is_some() || path.is_some()).then(|| {
            let mut set: std::collections::HashSet<usize> = path.map(|p| p.iter().copied().collect()).unwrap_or_default();
            if let Some(f) = a.focus {
                set.insert(f);
                for e in &agent.graph.edges {
                    if e.from == f {
                        set.insert(e.to);
                    } else if e.to == f {
                        set.insert(e.from);
                    }
                }
            }
            set
        });
        agent
            .graph
            .label_nodes(style)
            .into_iter()
            .filter_map(|n| {
                let px = camera::project(view_proj, viewport, positions[n])?;
                let node = &agent.graph.nodes[n];
                let lit = emphasized.as_ref().is_none_or(|s| s.contains(&n));
                let base = node.kind.map_or(egui::Color32::WHITE, ui::kind_color32);
                Some(ui::SceneLabel {
                    pos: egui::pos2(px[0] / pixels_per_point, px[1] / pixels_per_point),
                    text: node.label(),
                    color: if lit { base } else { base.gamma_multiply(0.25) },
                })
            })
            .collect()
    }

    /// Re-link the retrieval log to the dataset and re-upload the overlay.
    fn rebuild_overlay(&mut self) {
        let edges = match &mut self.retrieval {
            Some(r) => {
                r.overlay = retrieval::build_overlay(&r.records, &self.data, self.ui.rag.weak_threshold);
                if self.ui.rag.focus.is_some_and(|f| f >= r.overlay.queries.len()) {
                    self.ui.rag.focus = None;
                }
                r.overlay.edges.as_slice()
            }
            None => &[][..],
        };
        if let Err(err) = self.lines.upload(&self.device, &self.queue, edges) {
            log::error!("retrieval edges: {err}");
        }
        self.upload_overlay_points();
    }

    /// Upload query rings + hit highlights, styled for the current focus.
    fn upload_overlay_points(&mut self) {
        let points = self
            .retrieval
            .as_ref()
            .map(|r| r.overlay.styled_points(self.ui.rag.focus))
            .unwrap_or_default();
        if let Err(err) = self.overlay_points.upload(&self.device, &self.queue, &points) {
            log::error!("retrieval points: {err}");
        }
    }

    fn focus_query(&mut self, focus: Option<usize>) {
        self.ui.rag.focus = focus;
    }

    fn step_focus(&mut self, delta: isize) {
        if self.ui.view == ViewMode::AgentFlow {
            let Some(n) = self.agent.as_ref().map(|a| a.traces.len()).filter(|&n| n > 0) else {
                return;
            };
            let a = &mut self.ui.agent;
            a.selected = Some(match a.selected {
                Some(s) => (s as isize + delta).rem_euclid(n as isize) as usize,
                None if delta >= 0 => 0,
                None => n - 1,
            });
            return;
        }
        let Some(n) = self.retrieval.as_ref().map(|r| r.overlay.queries.len()).filter(|&n| n > 0) else {
            return;
        };
        let next = match self.ui.rag.focus {
            Some(f) => (f as isize + delta).rem_euclid(n as isize) as usize,
            None if delta >= 0 => 0,
            None => n - 1,
        };
        self.focus_query(Some(next));
    }

    /// Focus whatever is under the cursor (click without drag); empty space clears focus.
    fn pick_at_cursor(&mut self) {
        if self.ui.view == ViewMode::AgentFlow {
            let (Some(cursor), Some(agent)) = (self.cursor, &self.agent) else {
                return;
            };
            let picked = camera::pick_nearest(
                agent.positions.iter().copied(),
                self.camera.view_proj(),
                [self.config.width as f32, self.config.height as f32],
                [cursor.x as f32, cursor.y as f32],
                16.0 * self.window.scale_factor() as f32,
            );
            self.ui.agent.focus = picked;
            return;
        }
        let (Some(cursor), Some(r)) = (self.cursor, &self.retrieval) else {
            return;
        };
        let view_proj = self.camera.projection() * self.camera.view();
        let radius = 14.0 * self.window.scale_factor() as f32;
        let picked = retrieval::pick_query(
            &r.overlay.queries,
            view_proj,
            [self.config.width as f32, self.config.height as f32],
            [cursor.x as f32, cursor.y as f32],
            radius,
        );
        self.focus_query(picked);
    }

    /// Byte-stream ingestion entry point shared by native and web drops:
    /// Parquet replaces the dataset, other files are inspected and summarised.
    pub fn ingest_bytes(&mut self, name: &str, size_bytes: u64, bytes: Vec<u8>) {
        if ingest::FileKind::from_name(name) == ingest::FileKind::Parquet {
            let t0 = Instant::now();
            // `Bytes::from(Vec)` takes ownership without copying.
            let result = parquet_loader::load_parquet(bytes::Bytes::from(bytes)).map_err(|e| format!("{e:#}"));
            self.apply_parquet(name, size_bytes, result, t0.elapsed().as_secs_f64() * 1e3);
            return;
        }
        if ingest::FileKind::from_name(name) == ingest::FileKind::Json {
            // Agent spans and RAG records have disjoint required fields, so
            // trying both is unambiguous.
            let agent_err = match agent::load(&bytes) {
                Ok(traces) => return self.load_agent(name, size_bytes, traces),
                Err(err) => err,
            };
            match retrieval::parse_log(&bytes) {
                Ok(records) => return self.load_retrieval(name, size_bytes, records),
                // `.jsonl` is one of our log formats: report why neither matched.
                Err(rag_err) if name.to_ascii_lowercase().ends_with(".jsonl") => {
                    self.ui.hovering_file = false;
                    self.ui.push_dropped_file(ingest::DroppedFileInfo {
                        name: name.to_owned(),
                        size_bytes,
                        kind: ingest::FileKind::Json,
                        summary: format!("Error: not agent traces ({agent_err:#}) nor a RAG log ({rag_err:#})"),
                    });
                    return;
                }
                Err(_) => {}
            }
        }
        let info = ingest::inspect(name, size_bytes, &bytes);
        log::info!("Dropped {} ({} bytes): {}", info.name, info.size_bytes, info.summary);
        self.ui.hovering_file = false;
        self.ui.push_dropped_file(info);
    }

    /// Show a parsed Parquet dataset (or its error) and frame it in the camera.
    pub fn apply_parquet(
        &mut self,
        name: &str,
        size_bytes: u64,
        result: Result<ParquetDataset, String>,
        elapsed_ms: f64,
    ) {
        let result = result.map(|ds| {
            let summary = format!("{} | parsed in {elapsed_ms:.0} ms", ds.report.summary());
            (ds.into_loaded(), summary)
        });
        self.apply_loaded(name, size_bytes, result);
    }

    /// Replace the dataset with already-built nodes (or show the load error),
    /// and frame the new data in the camera.
    pub fn apply_loaded(&mut self, name: &str, size_bytes: u64, result: Result<(LoadedData, String), String>) {
        let summary = result.and_then(|(data, summary)| {
            self.replace_data(data, name.to_owned())?;
            self.camera.reset();
            Ok(summary)
        });
        if self.ui.loading.as_deref() == Some(name) {
            self.ui.loading = None;
        }
        let summary = match summary {
            Ok(summary) => {
                log::info!("Loaded {name}: {summary}");
                summary
            }
            Err(err) => {
                log::error!("Failed to load {name}: {err}");
                format!("Error: {err}")
            }
        };
        self.ui.hovering_file = false;
        self.ui.push_dropped_file(ingest::DroppedFileInfo {
            name: name.to_owned(),
            size_bytes,
            kind: ingest::FileKind::Parquet,
            summary,
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ingest_path(&mut self, path: &std::path::Path) {
        use std::io::Read;

        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());

        if ingest::FileKind::from_name(&name) == ingest::FileKind::Parquet {
            // Read through the file handle so pruned columns never leave the disk.
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let t0 = Instant::now();
            let result = parquet_loader::load_parquet_file(path).map_err(|e| format!("{e:#}"));
            self.apply_parquet(&name, size, result, t0.elapsed().as_secs_f64() * 1e3);
            return;
        }

        let read = || -> std::io::Result<(u64, Vec<u8>)> {
            let size = std::fs::metadata(path)?.len();
            let bytes = if ingest::FileKind::from_name(&name).needs_full_contents() {
                std::fs::read(path)?
            } else {
                let mut head = Vec::with_capacity(16);
                std::fs::File::open(path)?.take(16).read_to_end(&mut head)?;
                head
            };
            Ok((size, bytes))
        };
        match read() {
            Ok((size, bytes)) => self.ingest_bytes(&name, size, bytes),
            Err(err) => {
                log::error!("Failed to read {}: {err}", path.display());
                self.ui.hovering_file = false;
                self.ui.push_dropped_file(ingest::DroppedFileInfo {
                    name,
                    size_bytes: 0,
                    kind: ingest::FileKind::from_name(&path.to_string_lossy()),
                    summary: format!("Read error: {err}"),
                });
            }
        }
    }

    fn on_window_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) {
        let egui_response = self.egui_state.on_window_event(&self.window, &event);
        // Camera must ignore the pointer while it is over / used by the panel.
        let pointer_over_ui = egui_response.consumed || self.egui_ctx.egui_wants_pointer_input();

        match &event {
            WindowEvent::CursorMoved { position, .. } => self.cursor = Some(*position),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed if !pointer_over_ui => self.press_position = self.cursor,
                ElementState::Pressed => self.press_position = None,
                ElementState::Released => {
                    let clicked = matches!((self.press_position.take(), self.cursor),
                        (Some(a), Some(b)) if (a.x - b.x).hypot(a.y - b.y) <= CLICK_SLOP_PX);
                    if clicked {
                        self.pick_at_cursor();
                    }
                }
            },
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::Resized(size) => self.resize(*size),
            WindowEvent::ScaleFactorChanged { .. } => self.resize(self.window.inner_size()),
            WindowEvent::RedrawRequested => {
                self.render();
                // Continuous rendering: shader animations + live FPS readout.
                self.window.request_redraw();
                return;
            }
            WindowEvent::HoveredFile(_) => self.ui.hovering_file = true,
            WindowEvent::HoveredFileCancelled => self.ui.hovering_file = false,
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::DroppedFile(path) => self.ingest_path(path),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Character(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !egui_response.consumed && key.eq_ignore_ascii_case("r") => match self.ui.view {
                ViewMode::AgentFlow => self.camera.reset_front(),
                ViewMode::VectorSpace => self.camera.reset(),
            },
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !egui_response.consumed => match key {
                NamedKey::ArrowRight | NamedKey::ArrowDown => self.step_focus(1),
                NamedKey::ArrowLeft | NamedKey::ArrowUp => self.step_focus(-1),
                NamedKey::Escape if self.ui.view == ViewMode::AgentFlow => {
                    let a = &mut self.ui.agent;
                    if a.focus.take().is_none() {
                        a.selected = None;
                    }
                }
                NamedKey::Escape => self.focus_query(None),
                _ => {}
            },
            _ => {}
        }

        self.camera.handle_event(&event, pointer_over_ui);
    }

    fn update_fps(&mut self, now: Instant) {
        self.fps_frames += 1;
        let elapsed = (now - self.fps_window_start).as_secs_f32();
        if elapsed >= FPS_SAMPLE_SECS {
            self.stats.fps = self.fps_frames as f32 / elapsed;
            self.stats.frame_ms = elapsed * 1000.0 / self.fps_frames as f32;
            log::debug!("{:.1} fps, {} nodes", self.stats.fps, self.stats.node_count);
            self.fps_frames = 0;
            self.fps_window_start = now;
        }
    }

    fn render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.update_fps(now);

        self.camera.auto_rotate_speed = if self.ui.auto_rotate { 0.15 } else { 0.0 };

        // Retrieval replay: step through queries in log order.
        if self.ui.rag.playing && self.retrieval.is_some() {
            self.replay_timer += dt;
            if self.replay_timer >= REPLAY_STEP_SECS {
                self.replay_timer = 0.0;
                self.step_focus(1);
            }
        } else {
            self.replay_timer = 0.0;
        }

        // ---- UI pass (CPU) ----------------------------------------------------
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut actions = ui::UiActions::default();
        let mut rag_actions = ui::RagActions::default();
        let mut agent_actions = ui::AgentActions::default();
        let agent_view = self.ui.view == ViewMode::AgentFlow;
        let labels = if agent_view { self.agent_labels(self.egui_ctx.pixels_per_point()) } else { Vec::new() };
        let egui::FullOutput {
            platform_output,
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = self.egui_ctx.run_pass(raw_input, |ctx| {
            actions = ui::draw(ctx, &mut self.ui, &self.stats);
            if agent_view {
                ui::draw_labels(ctx, &labels);
                let view = self.agent.as_ref().map(|a| ui::AgentView {
                    name: &a.name,
                    traces: &a.traces,
                    graph: &a.graph,
                    stats: &a.stats,
                });
                agent_actions = ui::draw_agent(ctx, &mut self.ui.agent, view);
                if let Some((agent, selected)) = self.agent.as_ref().zip(self.ui.agent.selected)
                    && let Some(trace) = agent.traces.get(selected)
                {
                    ui::draw_timeline(ctx, &mut self.ui.agent, trace, &agent.graph);
                }
            } else {
                let view = self.retrieval.as_ref().map(|r| ui::RagView {
                    name: &r.name,
                    records: &r.records,
                    overlay: &r.overlay,
                });
                rag_actions = ui::draw_rag(ctx, &mut self.ui.rag, view);
            }
        });
        self.egui_state
            .handle_platform_output(&self.window, platform_output);

        if let Some(count) = actions.regenerate {
            self.regenerate(count);
        }
        if actions.reset_camera {
            match self.ui.view {
                ViewMode::AgentFlow => self.camera.reset_front(),
                ViewMode::VectorSpace => self.camera.reset(),
            }
        }
        if let Some(count) = agent_actions.simulate {
            let seed = DATASET_SEED ^ (self.start_time.elapsed().as_millis() as u64);
            let traces = agent::simulate::simulate(count, seed);
            self.load_agent(&format!("Simulated ({count} runs)"), 0, traces);
        }
        if agent_actions.relayout
            && let Some(agent) = &mut self.agent
        {
            agent.layout.reheat();
            agent.final_readback_done = false;
        }
        if agent_actions.clear {
            self.clear_agent();
        }
        if self.ui.view != self.last_view {
            // Each scene frames differently; start from its default view.
            self.last_view = self.ui.view;
            match self.ui.view {
                ViewMode::AgentFlow => self.camera.reset_front(),
                ViewMode::VectorSpace => self.camera.reset(),
            }
        }
        if self.ui.view == ViewMode::AgentFlow {
            self.update_agent_scene();
        }
        if let Some(count) = rag_actions.simulate {
            let seed = DATASET_SEED ^ (self.start_time.elapsed().as_millis() as u64);
            let records = retrieval::simulate(&self.data, count, 8, seed);
            self.load_retrieval(&format!("Simulated ({count} queries)"), 0, records);
        }
        if rag_actions.clear {
            self.clear_retrieval();
        }
        if rag_actions.rebuild {
            self.rebuild_overlay();
        }
        // Fly to a newly focused query (from the list, a click, keys or replay).
        if self.ui.rag.focus != self.last_focus {
            self.last_focus = self.ui.rag.focus;
            self.upload_overlay_points();
            let target = self.ui.rag.focus.and_then(|f| self.retrieval.as_ref()?.overlay.queries.get(f));
            if let Some(q) = target {
                self.camera.fly_to(glam::Vec3::from(q.position), FOCUS_DISTANCE);
            }
        }
        self.camera.update(dt);

        let paint_jobs = self.egui_ctx.tessellate(shapes, pixels_per_point);
        // Texture uploads must happen even if this frame is skipped below,
        // otherwise egui's font atlas could go missing. egui asserts that every
        // delta is consumed, hence `drain`.
        for (id, deltas) in textures_delta.set.drain() {
            for delta in &deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, delta);
            }
        }
        let textures_to_free: Vec<egui::TextureId> = textures_delta.free.drain().collect();
        let free_textures = |renderer: &mut egui_wgpu::Renderer| {
            for id in &textures_to_free {
                renderer.free_texture(id);
            }
        };

        // ---- Acquire swapchain image -------------------------------------------
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Render this one, reconfigure for the next.
                self.surface.configure(&self.device, &self.config);
                frame
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                free_textures(&mut self.egui_renderer);
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                free_textures(&mut self.egui_renderer);
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface();
                free_textures(&mut self.egui_renderer);
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error while acquiring frame");
                free_textures(&mut self.egui_renderer);
                return;
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        // ---- GPU uploads ---------------------------------------------------------
        let time = (now - self.start_time).as_secs_f32();
        let camera_uniform = self.camera.uniform(time);
        let rag = &self.ui.rag;
        let has_overlay = self.retrieval.is_some();
        let params = RenderParams {
            proj_scale: self.camera.proj_scale(),
            point_scale: self.ui.point_scale,
            filter_mode: u32::from(self.ui.filter_anomalies),
            // Dim the cloud so retrieval edges and hits stand out.
            intensity: if has_overlay { rag.cloud_brightness } else { 1.0 },
            ..Default::default()
        };
        self.points.update_uniforms(&self.queue, &camera_uniform, &params);
        let overlay_params = RenderParams {
            filter_mode: 0,
            intensity: 1.0,
            ..params
        };
        self.overlay_points
            .update_uniforms(&self.queue, &camera_uniform, &overlay_params);
        let line_params = LineParams {
            viewport: [self.config.width as f32, self.config.height as f32],
            // Widths are authored in logical pixels.
            width_scale: rag.line_width * self.window.scale_factor() as f32,
            focus: rag.focus.map_or(NO_FOCUS, |f| f as u32),
            min_score: rag.min_score,
            flow_speed: if rag.flow { 0.6 } else { 0.0 },
            ..Default::default()
        };
        self.lines.update_uniforms(&self.queue, &camera_uniform, &line_params);
        let (show_lines, show_queries) = (has_overlay && rag.show_lines, has_overlay && rag.show_queries);
        if agent_view {
            let a = &self.ui.agent;
            let node_params = RenderParams {
                filter_mode: 0,
                intensity: 1.0,
                ..params
            };
            self.agent_points.update_uniforms(&self.queue, &camera_uniform, &node_params);
            let edge_params = LineParams {
                width_scale: a.edge_width * self.window.scale_factor() as f32,
                focus: NO_FOCUS,
                min_score: 0.0,
                flow_speed: if a.flow { 0.5 } else { 0.0 },
                ..line_params
            };
            self.agent_lines.update_uniforms(&self.queue, &camera_uniform, &edge_params);
        }

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        let egui_cmds = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        // GPU graph layout: simulate + write positions into the instance buffers.
        if agent_view {
            self.encode_agent_layout(&mut encoder);
        }

        // ---- Single pass: point cloud, then UI on top ---------------------------
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("main pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                // egui-wgpu requires a `RenderPass<'static>`.
                .forget_lifetime();
            if agent_view {
                self.agent_lines.draw(&mut pass);
                self.agent_points.draw(&mut pass);
            } else {
                self.points.draw(&mut pass);
                if show_lines {
                    self.lines.draw(&mut pass);
                }
                if show_queries {
                    self.overlay_points.draw(&mut pass);
                }
            }
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }

        self.queue
            .submit(egui_cmds.into_iter().chain(std::iter::once(encoder.finish())));
        if let Some(agent) = &mut self.agent {
            agent.layout.after_submit();
        }
        self.window.pre_present_notify();
        self.queue.present(frame);
        free_textures(&mut self.egui_renderer);
    }

    fn recreate_surface(&mut self) {
        match self.instance.create_surface(self.window.clone()) {
            Ok(surface) => {
                self.surface = surface;
                self.surface.configure(&self.device, &self.config);
                log::warn!("surface lost; recreated");
            }
            Err(err) => log::error!("failed to recreate surface: {err}"),
        }
    }
}

/// Loaded agent traces and their behavior-flow graph.
struct AgentState {
    name: String,
    traces: Vec<Trace>,
    graph: FlowGraph,
    stats: TraceStats,
    layout: GpuFlowLayout,
    /// Latest node positions read back from the GPU (render space).
    positions: Vec<[f32; 3]>,
    last_readback: Instant,
    final_readback_done: bool,
}

/// A loaded retrieval log and its overlay on the current dataset.
struct RetrievalState {
    name: String,
    records: Vec<RetrievalRecord>,
    overlay: RetrievalOverlay,
}

impl RetrievalState {
    fn summary(&self) -> String {
        let s = &self.overlay.stats;
        let mut out = format!(
            "RAG log: {} queries | {} hits",
            self.overlay.queries.len(),
            self.overlay.edges.len()
        );
        if s.unmatched_hits > 0 {
            out.push_str(&format!(" | {} hit IDs not in dataset", s.unmatched_hits));
        }
        if s.unplaced > 0 {
            out.push_str(&format!(" | {} queries unplaced", s.unplaced));
        }
        out.push_str(&format!(" | {} weak | {} errors", s.weak, s.errors));
        if s.hits > 0 && s.unmatched_hits == s.hits {
            out.push_str(" | WARNING: no chunk IDs matched; load the chunk dataset this log refers to");
        }
        out
    }
}

/// Create a wgpu instance and a surface for `window`.
///
/// Native uses the primary backend (Metal on macOS); the browser requires
/// WebGPU (storage buffers in vertex shaders and compute shaders are used
/// throughout, so there is no WebGL fallback).
async fn create_instance_and_surface(
    window: Arc<Window>,
) -> Result<(wgpu::Instance, wgpu::Surface<'static>), String> {
    #[cfg(not(target_arch = "wasm32"))]
    let backends = wgpu::Backends::PRIMARY;
    #[cfg(target_arch = "wasm32")]
    let backends = if wgpu::util::is_browser_webgpu_supported().await {
        wgpu::Backends::BROWSER_WEBGPU
    } else {
        return Err("WebGPU is not available in this browser. Use a recent Chrome, Edge, Safari or Firefox with WebGPU enabled.".into());
    };

    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let surface = instance
        .create_surface(window)
        .map_err(|e| format!("failed to create surface: {e}"))?;
    Ok((instance, surface))
}

fn clamp_size(size: PhysicalSize<u32>, device: &wgpu::Device) -> PhysicalSize<u32> {
    let max = device.limits().max_texture_dimension_2d;
    PhysicalSize::new(size.width.clamp(1, max), size.height.clamp(1, max))
}

fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Dx12 => "DirectX 12",
        wgpu::Backend::BrowserWebGpu => "WebGPU/WASM",
        wgpu::Backend::Gl => "OpenGL",
        _ => "Unknown",
    }
}

fn window_attributes() -> WindowAttributes {
    let attrs = Window::default_attributes().with_title("VectorLens");

    #[cfg(not(target_arch = "wasm32"))]
    {
        attrs.with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0))
    }
    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::WindowAttributesExtWebSys;
        // Mount onto <canvas id="canvas">; its CSS size drives the surface
        // size via winit's ResizeObserver (-> WindowEvent::Resized).
        let canvas = web::find_canvas();
        let append = canvas.is_none();
        attrs.with_canvas(canvas).with_append(append)
    }
}

/// winit application: creates the window, initialises the [`Engine`], routes events.
pub struct App {
    #[cfg(target_arch = "wasm32")]
    proxy: winit::event_loop::EventLoopProxy<UserEvent>,
    engine: Option<Engine>,
    initializing: bool,
    /// Data events that arrived before the GPU was ready (e.g. an early drop on the web).
    pending: Vec<UserEvent>,
}

impl App {
    pub fn new(#[allow(unused_variables)] event_loop: &EventLoop<UserEvent>) -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            proxy: event_loop.create_proxy(),
            engine: None,
            initializing: false,
            pending: Vec::new(),
        }
    }

    fn install_engine(&mut self, mut engine: Engine) {
        let size = engine.window.inner_size();
        engine.resize(size);
        engine.window.request_redraw();
        for event in self.pending.drain(..) {
            Self::apply_data_event(&mut engine, event);
        }
        self.engine = Some(engine);
        self.initializing = false;
    }

    fn apply_data_event(engine: &mut Engine, event: UserEvent) {
        match event {
            UserEvent::GraphicsReady(_) => {}
            UserEvent::LoadingStarted { name } => engine.ui.loading = Some(name),
            UserEvent::DatasetLoaded { name, size_bytes, result } => engine.apply_loaded(&name, size_bytes, result),
            UserEvent::FileDropped { name, size_bytes, bytes } => engine.ingest_bytes(&name, size_bytes, bytes),
            UserEvent::ParquetParsed {
                name,
                size_bytes,
                result,
                elapsed_ms,
            } => engine.apply_parquet(&name, size_bytes, result, elapsed_ms),
        }
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_some() || self.initializing {
            return;
        }
        self.initializing = true;
        let window = match event_loop.create_window(window_attributes()) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                log::error!("failed to create window: {err}");
                event_loop.exit();
                return;
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        match pollster::block_on(Engine::new(window)) {
            Ok(engine) => self.install_engine(engine),
            Err(err) => {
                log::error!("{err}");
                event_loop.exit();
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            let proxy = self.proxy.clone();
            wasm_bindgen_futures::spawn_local(async move {
                match Engine::new(window).await {
                    Ok(engine) => {
                        if proxy.send_event(UserEvent::GraphicsReady(Box::new(engine))).is_err() {
                            log::error!("event loop closed before graphics were ready");
                        }
                    }
                    Err(err) => {
                        log::error!("{err}");
                        web::show_message(&err);
                    }
                }
            });
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match (event, &mut self.engine) {
            (UserEvent::GraphicsReady(engine), _) => self.install_engine(*engine),
            (event, Some(engine)) => Self::apply_data_event(engine, event),
            (event, None) => self.pending.push(event),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        if let Some(engine) = &mut self.engine
            && engine.window.id() == window_id
        {
            engine.on_window_event(event_loop, event);
        }
    }
}

/// Desktop entry point (macOS uses the Metal backend).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native() -> Result<(), winit::error::EventLoopError> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .init();
    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    let mut app = App::new(&event_loop);
    event_loop.run_app(&mut app)
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;

    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;
    use web_sys::HtmlCanvasElement;
    use winit::event_loop::{EventLoop, EventLoopProxy};
    use winit::platform::web::EventLoopExtWebSys;

    use super::{App, UserEvent};
    use crate::dataset::{ChunkIds, CoordTransform, LoadedData};
    use crate::gpu_types::GpuNode;
    use crate::parquet_loader;
    use crate::range_reader::RangeSource;
    use crate::range_reader::web::{BlobSource, HttpSource};
    use crate::ui::format_thousands;

    thread_local! {
        /// Lets the free `#[wasm_bindgen]` functions below reach the running app.
        static PROXY: RefCell<Option<EventLoopProxy<UserEvent>>> = const { RefCell::new(None) };
    }

    /// Show a fatal message in the page's `#message` element.
    pub fn show_message(text: &str) {
        if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("message")) {
            el.set_text_content(Some(text));
            let _ = el.remove_attribute("hidden");
        }
    }

    pub fn find_canvas() -> Option<HtmlCanvasElement> {
        web_sys::window()?
            .document()?
            .get_element_by_id("canvas")?
            .dyn_into::<HtmlCanvasElement>()
            .ok()
    }

    fn send(event: UserEvent) -> Result<(), JsValue> {
        PROXY.with_borrow(|proxy| {
            proxy
                .as_ref()
                .ok_or_else(|| JsValue::from_str("VectorLens is not running yet; await init() first"))?
                .send_event(event)
                .map_err(|_| JsValue::from_str("VectorLens event loop has exited"))
        })
    }

    /// Parse a Parquet file (bytes from `File.arrayBuffer()` / `FileReader`) and
    /// render it, replacing the current dataset. Returns the number of nodes
    /// loaded, or throws with a readable message if the file can't be used.
    ///
    /// JS: `load_parquet_from_web(new Uint8Array(buf), file.name)`; the name is optional.
    #[wasm_bindgen]
    pub fn load_parquet_from_web(data: Vec<u8>, file_name: Option<String>) -> Result<u32, JsValue> {
        let name = file_name.unwrap_or_else(|| "dropped.parquet".to_owned());
        let size_bytes = data.len() as u64;
        let t0 = web_time::Instant::now();
        // `Vec<u8>` is already a copy in wasm memory; `Bytes::from` reuses it.
        let result = parquet_loader::load_parquet(bytes::Bytes::from(data)).map_err(|e| format!("{e:#}"));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let outcome = match &result {
            Ok(ds) => Ok(ds.nodes.len() as u32),
            Err(err) => Err(JsValue::from_str(err)),
        };
        if let Ok(rows) = &outcome {
            log::info!("Parsed {name}: {} nodes in {elapsed_ms:.0} ms", format_thousands(*rows as u64));
        }
        send(UserEvent::ParquetParsed {
            name,
            size_bytes,
            result,
            elapsed_ms,
        })?;
        outcome
    }

    /// Hand any other dropped file (e.g. an Agent-trace `.json`) to the engine.
    #[wasm_bindgen]
    pub fn load_file_from_web(file_name: String, data: Vec<u8>) -> Result<(), JsValue> {
        send(UserEvent::FileDropped {
            name: file_name,
            size_bytes: data.len() as u64,
            bytes: data,
        })
    }

    // ---- Web Worker side (see worker.js) ------------------------------------

    /// Result of a worker-side parse. Move the nodes out with `take_nodes()`,
    /// transfer the buffer to the main thread, and pass it to `load_nodes_from_web`.
    #[wasm_bindgen]
    pub struct ParsedDataset {
        nodes: Vec<GpuNode>,
        ids: ChunkIds,
        transform: CoordTransform,
        summary: String,
        file_size: u64,
    }

    #[wasm_bindgen]
    impl ParsedDataset {
        #[wasm_bindgen(getter)]
        pub fn summary(&self) -> String {
            self.summary.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn node_count(&self) -> u32 {
            self.nodes.len() as u32
        }

        #[wasm_bindgen(getter)]
        pub fn file_size(&self) -> f64 {
            self.file_size as f64
        }

        /// Raw `GpuNode` bytes (48 per node), moved out of wasm memory.
        pub fn take_nodes(&mut self) -> js_sys::Uint8Array {
            let nodes = std::mem::take(&mut self.nodes);
            js_sys::Uint8Array::from(bytemuck::cast_slice::<GpuNode, u8>(&nodes))
        }

        /// Chunk IDs aligned with the nodes, in a compact binary form.
        pub fn take_ids(&mut self) -> js_sys::Uint8Array {
            let ids = std::mem::take(&mut self.ids);
            js_sys::Uint8Array::from(ids.to_bytes().as_slice())
        }

        /// Raw -> render coordinate transform as `[cx, cy, cz, scale]`.
        #[wasm_bindgen(getter)]
        pub fn transform(&self) -> Vec<f32> {
            self.transform.to_array().to_vec()
        }
    }

    fn parse_ranged<S: RangeSource>(source: std::io::Result<S>) -> Result<ParsedDataset, JsValue> {
        let t0 = web_time::Instant::now();
        let source = source.map_err(|e| JsValue::from_str(&e.to_string()))?;
        let file_size = source.len();
        let dataset = parquet_loader::load_parquet_ranged(source).map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(ParsedDataset {
            summary: format!("{} | parsed in {elapsed_ms:.0} ms (worker)", dataset.report.summary()),
            nodes: dataset.nodes,
            ids: dataset.ids,
            transform: dataset.transform,
            file_size,
        })
    }

    /// Worker only: parse a dropped `File` reading just the needed byte ranges
    /// (`Blob.slice` + `FileReaderSync`), so files larger than memory work.
    #[wasm_bindgen]
    pub fn parse_parquet_file(file: web_sys::Blob) -> Result<ParsedDataset, JsValue> {
        parse_ranged(BlobSource::new(file))
    }

    /// Worker only: parse a remote file via HTTP `Range` requests.
    #[wasm_bindgen]
    pub fn parse_parquet_url(url: &str) -> Result<ParsedDataset, JsValue> {
        parse_ranged(HttpSource::new(url))
    }

    // ---- Main-thread side ----------------------------------------------------

    /// Show a "parsing in background" indicator for `file_name`.
    #[wasm_bindgen]
    pub fn notify_loading(file_name: String) -> Result<(), JsValue> {
        send(UserEvent::LoadingStarted { name: file_name })
    }

    /// Render a dataset produced by the worker (`ParsedDataset.take_nodes()`,
    /// `take_ids()` and `transform`).
    #[wasm_bindgen]
    pub fn load_nodes_from_web(
        nodes: &[u8],
        ids: &[u8],
        transform: &[f32],
        file_name: String,
        file_size: f64,
        summary: String,
    ) -> Result<u32, JsValue> {
        if !nodes.len().is_multiple_of(size_of::<GpuNode>()) {
            return Err(JsValue::from_str("node buffer length is not a multiple of 48 bytes"));
        }
        // Copy into properly aligned storage (the input slice is only byte-aligned).
        let nodes: Vec<GpuNode> = bytemuck::pod_collect_to_vec(nodes);
        let ids = ChunkIds::from_bytes(ids).ok_or_else(|| JsValue::from_str("malformed chunk id buffer"))?;
        let transform = CoordTransform::from_slice(transform).ok_or_else(|| JsValue::from_str("transform must be [cx, cy, cz, scale]"))?;
        let count = nodes.len() as u32;
        send(UserEvent::DatasetLoaded {
            name: file_name,
            size_bytes: file_size as u64,
            result: Ok((LoadedData { nodes, ids, transform }, summary)),
        })?;
        Ok(count)
    }

    /// Show a worker-side parse failure in the panel.
    #[wasm_bindgen]
    pub fn report_load_error(file_name: String, file_size: f64, message: String) -> Result<(), JsValue> {
        send(UserEvent::DatasetLoaded {
            name: file_name,
            size_bytes: file_size as u64,
            result: Err(message),
        })
    }

    /// wasm entry point, run automatically when `pkg/vector_lens.js` is initialised.
    /// File drag & drop is wired up in `index.html` via the exports above.
    #[wasm_bindgen(start)]
    pub fn start_web() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
        if web_sys::window().is_none() {
            // Loaded inside the parsing Web Worker: no canvas, no event loop.
            return;
        }

        let event_loop = match EventLoop::<UserEvent>::with_user_event().build() {
            Ok(event_loop) => event_loop,
            Err(err) => {
                log::error!("failed to create event loop: {err}");
                return;
            }
        };
        PROXY.set(Some(event_loop.create_proxy()));
        let app = App::new(&event_loop);
        event_loop.spawn_app(app);
    }
}
