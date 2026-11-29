//! Agent trajectories: data model, parsers (generic JSONL, OpenTelemetry),
//! automatic problem detection, the aggregated behavior-flow graph with its
//! GPU force layout, and a simulator for demo data.

pub mod analysis;
pub mod flow;
pub mod gpu_layout;
pub mod model;
pub mod parse;
pub mod simulate;

pub use flow::{FlowGraph, FlowStyle, TraceStats};
pub use gpu_layout::GpuFlowLayout;
pub use model::{Finding, FindingKind, Span, SpanKind, Trace, TraceStatus};
pub use parse::parse_traces;

/// Parse agent traces from bytes and run the detectors.
pub fn load(bytes: &[u8]) -> anyhow::Result<Vec<Trace>> {
    let mut traces = parse_traces(bytes)?;
    analysis::analyze(&mut traces);
    Ok(traces)
}
