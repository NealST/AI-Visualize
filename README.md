# VectorLens

High-performance AI data visualization engine in Rust: renders 100k–500k RAG embedding points / Agent-trace nodes at 60 fps, natively on macOS (Metal) and in the browser (WebGPU; there is no WebGL fallback, since rendering reads instances from storage buffers and the graph layout uses compute shaders).

Stack: `wgpu` 30 · `winit` 0.30 (`ApplicationHandler`) · `egui` 0.37 · `glam` · `bytemuck`. Requires Rust ≥ 1.95.

## Run

### macOS desktop (Metal)

```bash
cargo run --release
# verbose FPS logging:
RUST_LOG=info,vector_lens=debug cargo run --release
```

### Web (WebGPU)

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack            # once
wasm-pack build --target web --release
python3 -m http.server 8080        # any static server works
# open http://localhost:8080/index.html
```

Requires a browser with WebGPU (recent Chrome / Edge / Safari / Firefox); otherwise the page shows an explanatory message.

Dropped Parquet files are parsed in a Web Worker (`worker.js`, same wasm package) with on-demand range reads: the File is read slice by slice (`Blob.slice` + `FileReaderSync`), so only the footer and the needed columns are loaded. A 2 GB file with 512-d embeddings costs ~21 MB of I/O, and rendering never stalls. Remote files work the same way via HTTP `Range` requests:

```
http://localhost:8080/index.html?data=https://example.com/embeddings.parquet
```

The server must support `Range` requests (and CORS for `HEAD`/`GET` + the `Range` header when cross-origin). Note: `python3 -m http.server` does **not** support `Range`; drag & drop works with any server.

JS API exported by `pkg/vector_lens.js`:

```js
// main thread
load_parquet_from_web(uint8Array, fileName?)     // parse on the main thread (fallback) -> node count
load_nodes_from_web(nodeBytes, name, size, summary) // render nodes produced by the worker
notify_loading(name); report_load_error(name, size, message)
load_file_from_web(fileName, uint8Array)         // other files, e.g. Agent-trace JSON
// worker (synchronous I/O, worker-only)
parse_parquet_file(file) / parse_parquet_url(url) // -> ParsedDataset { take_nodes(), summary, node_count, file_size }
```

## Parquet data

Drop a `.parquet` file onto the window (desktop) or canvas (web). Columns are detected by name (case-insensitive); only these columns are decoded, everything else (raw embeddings, text) is skipped:

| Role | Column names | Mapping |
| --- | --- | --- |
| Position (required) | `x`, `y`, optional `z` (also `umap_*`, `tsne_*`, `pca_*`, `pos_*`, `coord_*`) | any numeric type -> `f32`; 2D gets `z = 0`; re-centred and rescaled to fit the view |
| Color | `cluster`, `cluster_id`, `label`, `category`, `topic` | integer ids -> palette (negative = grey noise); strings / pandas categoricals -> palette in first-seen order |
| Size | `token_count`, `tokens`, `weight` | min-max normalised (token counts log-scaled) |
| Anomaly (`flags = 2`) | `is_error`, `is_anomaly`, `error`, `anomaly` | truthy bool / number / string; also the top 0.5 % of token counts |

Files that only contain embedding vectors must be projected to 2D/3D first (UMAP, t-SNE, PCA).

Codecs: snappy, gzip and lz4 everywhere; zstd on desktop. zstd in the browser needs a wasm-capable clang to compile its C sources, so it is opt-in:

```bash
brew install llvm
CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang \
AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar \
  wasm-pack build --target web --release -- --features web-zstd
```

Check files without the GUI:

```bash
cargo run --release --example inspect_parquet -- data.parquet
```

## RAG retrieval logs

Load the chunk-embedding Parquet first (it should have a `chunk_id` / `id` / `doc_id` column), then drop a retrieval log (`.json` or `.jsonl`). Each query becomes a ring, linked by glowing edges to the chunks it retrieved; the cloud is dimmed so retrieval patterns stand out.

```jsonl
{"query_id": "q-001", "query": "How do I rotate API keys?", "timestamp": "2026-11-29T10:00:00Z", "retrieved": [{"chunk_id": "doc42#3", "score": 0.83, "rank": 1}, {"chunk_id": "doc17#0", "score": 0.71, "rank": 2}], "latency_ms": 132, "error": null}
{"query_id": "q-002", "query": "...", "retrieved": ["doc9#1", "doc9#2"], "x": 1.52, "y": -0.3, "z": 4.1}
```

- Accepted: JSON array, `{"queries": [...]}`, or JSON Lines. Common aliases work (`question`/`input`, `results`/`contexts`/`documents`/`hits`, `id`/`doc_id`/`metadata.chunk_id`, `similarity`/`relevance_score`); hits may be bare IDs.
- Chunk IDs match the Parquet ID column (ints and strings interoperate); without an ID column they are row numbers.
- Placement: optional `x`/`y`/`z` in the chunk file's raw units; otherwise the score-weighted centroid of the query's retrieved chunks.
- Colors: gold = normal, orange = weak (top-1 score below a threshold, 10th percentile by default, adjustable), red = `error`. Edge brightness/color = relative score; rank-1 edges are thicker.
- Explore: click a ring (or a row in the query list) to focus it: the camera flies there, its edges and hits stay lit, details (text, latency, ranked hits, answer, error) appear in the panel. Left/Right arrows step through queries, Esc unfocuses, **Replay** auto-steps in log order. "Min relevance" hides weak edges.
- No log handy? **Simulate 200 queries** in the panel generates a realistic log against the current dataset, or create a matching demo pair:

```bash
cargo run --release --example gen_rag_demo -- ./demo   # demo/rag_chunks.parquet + demo/rag_retrievals.jsonl
```

## Agent trajectories

An agent trajectory is one run of an agent: a tree of steps (LLM calls, tool calls, retrievals, sub-agent hand-offs, memory, human approval) with timing, tokens, cost and errors. Drop a trace file and VectorLens switches to the **Agent flow** view (toggle views in the left panel):

- **Behavior-flow graph** of *all* runs: nodes are step types (`tool:web_search`, `llm:gpt-4o`, ...) plus START / END ok / END failed, edges are "followed by" transitions (width = frequency, red = occurring in failed runs). Nodes pulse when they are loop- or failure-hotspots. The layered force layout runs on the GPU (see below); the flow reads left to right.
- **Automatic detection** per run: loops (identical repeated calls, or 2-3 step cycles with identical tool arguments), cost / latency outliers vs. peers of the same step kind, and error chains (root-cause step and where the error propagated).
- **Drill-down**: click a node for its stats and top transitions (the run list filters to runs through it); pick a run (list, or Left / Right arrows) to highlight its path and open its timeline: a waterfall of its spans with findings outlined, hover for inputs / outputs / errors, click a span to focus its step. Esc unfocuses / closes.

GPU layout (`src/agent/gpu_layout.rs`, `src/agent/layout.wgsl`): node state stays in GPU storage buffers (ping-pong), springs read a CSR adjacency list, and a reduction + write-out pass puts normalized positions directly into the render instance buffers, so there is no per-frame CPU round trip (labels and picking use an async readback every ~150 ms). Repulsion is chosen by graph size:

- up to 4,096 nodes: exact all-pairs, tiled through workgroup memory;
- above: Barnes-Hut on a regular grid pyramid (32^3 / 64^3 / 128^3 fine grid by size). Nodes are binned with atomics (counts + fixed-point centers of mass), counting-sorted per cell via a parallel prefix scan, and summarized level by level; each node sums its 27 neighboring cells exactly and every other cell of the FMM interaction list as a point mass. Against the exact kernel the force error is ~1% (p50) and below 3% (p99).

Per iteration on an Apple M5: 5k nodes 0.4 ms, 20k 1.3 ms, 50k 3.5 ms, 100k 8 ms, 200k 24 ms (exact all-pairs would be 39 ms at 50k). Iterations per frame adapt to size (8 down to 1), so large graphs keep the UI responsive and settle over more frames.

Formats (auto-detected, `.json` or `.jsonl`):

```jsonl
{"trace_id":"run-17","span_id":"s3","parent_id":"s1","kind":"tool","name":"web_search","start_ms":1764410403120,"end_ms":1764410404310,"input":{"q":"..."},"status":"error","error":"HTTP 429","agent":"researcher"}
{"trace_id":"run-17","span_id":"s4","parent_id":"s1","kind":"llm","name":"gpt-4o","start":"2025-11-29T10:00:04Z","duration_ms":2100,"input_tokens":3200,"output_tokens":180,"cost":0.0098}
```

- Generic spans: `kind` = llm / tool / retrieval / agent / memory / human (anything else is treated as a wrapper); epoch s/ms/us/ns or ISO 8601 times; common aliases (`spanId`, `parent_span_id`, `prompt_tokens`, `usage.*`, ...). Tool `input` is hashed to recognize identical calls.
- **OpenTelemetry OTLP JSON** (`resourceSpans`, e.g. the collector's file exporter, or LangSmith / Langfuse OTel exports) using the GenAI semantic conventions (`gen_ai.operation.name`, `gen_ai.tool.name`, `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.agent.name`) or OpenInference (`openinference.span.kind`, `llm.token_count.*`).

Try it: **Simulate 300 agent runs** in the panel, or

```bash
cargo run --release --example gen_agent_demo -- ./demo   # agent_traces.jsonl + agent_traces.otlp.json
```

## Controls

| Input | Action |
| --- | --- |
| Left drag | Orbit |
| Right drag / Shift + left drag | Pan |
| Wheel / trackpad | Smooth zoom |
| `R` | Reset camera |
| Click a query ring | Focus a RAG query |
| Left / Right, Esc | Previous / next query (RAG) or run (agent flow); unfocus |
| Click a flow-graph node | Focus a step type (agent flow) |
| Drop `.json` / `.parquet` | Inspect file (name, size, summary) |

## Layout

| File | Purpose |
| --- | --- |
| `src/gpu_types.rs` | 16-byte-aligned `GpuNode`, `CameraUniform`, `RenderParams` (zero-copy via bytemuck) |
| `src/camera.rs` | Orbit camera; ignores the pointer while egui wants it |
| `src/dataset.rs` | 8 Gaussian clusters, 0.5 % anomaly nodes (`flags = 2`) |
| `src/renderer.rs` + `src/shader.wgsl` | Generic instanced pipeline (points + lines), glow points, additive alpha blending |
| `src/ui.rs` | egui control panel |
| `src/ingest.rs` | Drag-and-drop byte-stream inspection (native `DroppedFile` + DOM `drop`) |
| `src/parquet_loader.rs` | Column-pruned Parquet -> `GpuNode` loader shared by desktop (`File`) and web |
| `src/range_reader.rs` | `ChunkReader` over byte-range sources: `File.slice` and HTTP `Range` (worker) |
| `src/retrieval.rs` | RAG log parsing, query placement, overlay geometry, picking, simulator |
| `src/agent/` | Agent traces: model, parsers (JSONL / OTLP), detectors, flow graph + layout, simulator |
| `src/line.wgsl` | Screen-space anti-aliased edges with flowing pulses |
| `worker.js` | Web Worker that parses Parquet off the main thread |
| `src/lib.rs` | App state machine, native + `#[wasm_bindgen(start)]` entry points |

## Test

```bash
cargo test     # includes naga validation of both shader variants + Parquet mapping
cargo test --release -- --ignored --nocapture   # 1M-row Parquet parse + GPU layout benchmarks
```
