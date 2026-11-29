//! Write simulated agent runs in both supported trace formats.
//!
//! `cargo run --release --example gen_agent_demo -- [out_dir] [runs]`
//!
//! - `agent_traces.jsonl`: generic span JSONL
//! - `agent_traces.otlp.json`: OpenTelemetry OTLP JSON (GenAI semantic conventions)

use vector_lens::agent::parse::{to_jsonl, to_otlp};
use vector_lens::agent::simulate::simulate;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = std::path::PathBuf::from(args.next().unwrap_or_else(|| ".".into()));
    let runs: usize = args.next().map_or(Ok(500), |s| s.parse())?;
    std::fs::create_dir_all(&out_dir)?;

    let traces = simulate(runs, 2026);
    let jsonl = out_dir.join("agent_traces.jsonl");
    let otlp = out_dir.join("agent_traces.otlp.json");
    std::fs::write(&jsonl, to_jsonl(&traces))?;
    std::fs::write(&otlp, serde_json::to_string(&to_otlp(&traces))?)?;
    println!("wrote {} runs to {} and {}", traces.len(), jsonl.display(), otlp.display());
    Ok(())
}
