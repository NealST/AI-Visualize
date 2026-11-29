//! Synthetic agent runs: a multi-agent ReAct workflow with realistic timing,
//! token growth and pricing, plus injected pathologies so every detector and
//! view has something to show:
//!
//! - ~8 % research loops (the same search repeated; half of them hit the
//!   iteration limit and fail),
//! - ~6 % SQL timeouts that propagate up and fail the run,
//! - ~6 % transient rate-limit errors that are retried successfully,
//! - ~4 % context blow-ups (a huge final prompt).

use serde_json::json;

use super::analysis::analyze;
use super::model::{Span, SpanKind, Trace};
use crate::dataset::Rng;

const TOPICS: &[&str] = &[
    "EU battery regulation", "GPU spot pricing", "churn drivers Q3", "competitor launch timeline", "SOC2 gap analysis",
    "warehouse latency spike", "LLM eval benchmarks", "pricing page A/B test", "supplier risk", "carbon reporting",
];
/// USD per token (input, output).
fn price(model: &str) -> (f64, f64) {
    match model {
        "gpt-4o" => (2.5e-6, 10e-6),
        _ => (0.15e-6, 0.6e-6),
    }
}

struct Builder<'a> {
    spans: Vec<Span>,
    t: f64,
    rng: &'a mut Rng,
}

impl Builder<'_> {
    fn gap(&mut self) {
        self.t += 5.0 + 30.0 * self.rng.next_f32() as f64;
    }

    fn push(&mut self, kind: SpanKind, name: &str, parent: Option<usize>) -> usize {
        let id = format!("s{}", self.spans.len() + 1);
        let parent = parent.map(|p| self.spans[p].id.clone());
        self.spans.push(Span {
            id,
            parent,
            name: name.into(),
            kind,
            start_ms: self.t,
            end_ms: self.t,
            ..Default::default()
        });
        self.spans.len() - 1
    }

    fn open(&mut self, kind: SpanKind, name: &str, parent: Option<usize>) -> usize {
        let i = self.push(kind, name, parent);
        self.gap();
        i
    }

    fn close(&mut self, i: usize, error: Option<&str>) {
        self.gap();
        self.spans[i].end_ms = self.t;
        self.spans[i].error = error.map(Into::into);
    }

    fn llm(&mut self, model: &str, parent: usize, input_tokens: u64, prompt: &str) -> usize {
        let output_tokens = 60 + (self.rng.next_f32() * 300.0) as u64;
        let i = self.push(SpanKind::Llm, model, Some(parent));
        let ms = 250.0 + output_tokens as f64 * if model == "gpt-4o" { 14.0 } else { 7.0 } + input_tokens as f64 * 0.02;
        self.t += ms * (0.8 + 0.4 * self.rng.next_f32() as f64);
        let (pin, pout) = price(model);
        let s = &mut self.spans[i];
        s.end_ms = self.t;
        s.input_tokens = input_tokens;
        s.output_tokens = output_tokens;
        s.cost = Some(input_tokens as f64 * pin + output_tokens as f64 * pout);
        s.input = Some(prompt.into());
        s.output = Some(format!("({output_tokens} tokens of reasoning)"));
        self.gap();
        i
    }

    fn tool(&mut self, kind: SpanKind, name: &str, parent: usize, args: serde_json::Value, ms: f64, error: Option<&str>) -> usize {
        let i = self.push(kind, name, Some(parent));
        self.t += ms;
        let s = &mut self.spans[i];
        s.end_ms = self.t;
        s.input = Some(args.to_string());
        s.args_key = Some({
            use std::hash::{DefaultHasher, Hash, Hasher};
            let mut h = DefaultHasher::new();
            args.to_string().hash(&mut h);
            h.finish()
        });
        s.error = error.map(Into::into);
        s.output = error.is_none().then(|| format!("{name} result ({} items)", 3 + (ms as u64 % 7)));
        self.gap();
        i
    }
}

fn run(index: usize, rng: &mut Rng, start_ms: f64) -> Trace {
    let topic = TOPICS[(rng.next_u64() % TOPICS.len() as u64) as usize];
    let (r_loop, r_sql, r_retry, r_blowup, r_analyst, r_human, r_memory) =
        (rng.next_f32(), rng.next_f32(), rng.next_f32(), rng.next_f32(), rng.next_f32(), rng.next_f32(), rng.next_f32());
    let mut b = Builder {
        spans: Vec::new(),
        t: start_ms,
        rng,
    };
    let mut context = 900u64;
    let root = b.open(SpanKind::Agent, "orchestrator", None);
    b.llm("gpt-4o", root, context, &format!("Plan a research report on {topic}"));
    context += 350;

    // ---- Research (ReAct) ------------------------------------------------------
    let researcher = b.open(SpanKind::Agent, "researcher", Some(root));
    let looping = r_loop < 0.08;
    let iterations = if looping { 5 + (b.rng.next_u64() % 3) as usize } else { 2 + (b.rng.next_u64() % 3) as usize };
    for i in 0..iterations {
        b.llm("gpt-4o-mini", researcher, context, "Decide the next research action");
        context += 380;
        if i == 0 && !looping && r_retry < 0.06 {
            // Transient failure, retried below with the same arguments.
            b.tool(SpanKind::Tool, "web_search", researcher, json!({"q": format!("{topic} angle 0")}), 150.0, Some("HTTP 429 rate limited"));
            b.t += 1_000.0; // backoff
        }
        let pick = b.rng.next_f32();
        if looping {
            // Stuck: the same search over and over.
            let ms = 600.0 + 400.0 * b.rng.next_f32() as f64;
            b.tool(SpanKind::Tool, "web_search", researcher, json!({"q": format!("{topic} latest data")}), ms, None);
        } else if pick < 0.45 || (i == 0 && r_retry < 0.06) {
            let ms = 500.0 + 900.0 * b.rng.next_f32() as f64;
            b.tool(SpanKind::Tool, "web_search", researcher, json!({"q": format!("{topic} angle {i}")}), ms, None);
        } else if pick < 0.75 {
            let ms = 120.0 + 300.0 * b.rng.next_f32() as f64;
            b.tool(SpanKind::Retrieval, "retrieve_docs", researcher, json!({"query": format!("{topic} internal {i}"), "k": 8}), ms, None);
        } else {
            let url = json!({"url": format!("https://example.com/{}/{i}", index)});
            let ms = 400.0 + 1500.0 * b.rng.next_f32() as f64;
            b.tool(SpanKind::Tool, "read_url", researcher, url, ms, None);
        }
    }
    if looping && r_loop < 0.04 {
        b.close(researcher, Some("max iterations (5) exceeded"));
        b.close(root, Some("research did not converge"));
        return Trace::new(format!("run-{:04}", index + 1), b.spans);
    }
    b.close(researcher, None);

    // ---- Analysis ----------------------------------------------------------------
    if r_analyst < 0.6 {
        let analyst = b.open(SpanKind::Agent, "analyst", Some(root));
        b.llm("gpt-4o-mini", analyst, context, "Write SQL for the metrics needed");
        context += 300;
        if r_sql < 0.06 {
            b.tool(SpanKind::Tool, "sql_query", analyst, json!({"sql": "SELECT ... FROM events"}), 30_000.0, Some("timeout after 30 s"));
            b.close(analyst, Some("sql_query failed"));
            b.close(root, Some("analysis failed"));
            return Trace::new(format!("run-{:04}", index + 1), b.spans);
        }
        let ms = 300.0 + 1200.0 * b.rng.next_f32() as f64;
        b.tool(SpanKind::Tool, "sql_query", analyst, json!({"sql": format!("SELECT metric FROM t WHERE topic = '{topic}'")}), ms, None);
        let ms = 200.0 + 1800.0 * b.rng.next_f32() as f64;
        b.tool(SpanKind::Tool, "python_exec", analyst, json!({"code": format!("plot({index})")}), ms, None);
        b.close(analyst, None);
    }

    if r_human < 0.15 {
        let ms = 5_000.0 + 55_000.0 * b.rng.next_f32() as f64;
        b.tool(SpanKind::Human, "approval", root, json!({"draft": index}), ms, None);
    }
    let final_context = if r_blowup < 0.04 { context * 14 } else { context };
    b.llm("gpt-4o", root, final_context, "Write the final report");
    if r_memory < 0.3 {
        let ms = 40.0 + 120.0 * b.rng.next_f32() as f64;
        b.tool(SpanKind::Memory, "save_memory", root, json!({"key": format!("report-{index}")}), ms, None);
    }
    b.close(root, None);
    Trace::new(format!("run-{:04}", index + 1), b.spans)
}

/// Generate `runs` analyzed agent traces (deterministic for a given `seed`).
pub fn simulate(runs: usize, seed: u64) -> Vec<Trace> {
    let mut rng = Rng::new(seed);
    let base = 1_764_410_400_000.0; // 2025-11-29T10:00:00Z
    let mut traces: Vec<Trace> = (0..runs)
        .map(|i| {
            let start = base + i as f64 * 40_000.0 + 20_000.0 * rng.next_f32() as f64;
            run(i, &mut rng, start)
        })
        .collect();
    analyze(&mut traces);
    traces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::model::{FindingKind, TraceStatus};

    #[test]
    fn simulated_runs_exercise_every_detector() {
        let traces = simulate(400, 1);
        assert_eq!(traces.len(), 400);
        let count = |k| traces.iter().filter(|t| t.has_finding(k)).count();
        assert!(count(FindingKind::Loop) > 10, "loops {}", count(FindingKind::Loop));
        assert!(count(FindingKind::ErrorRoot) > 10);
        assert!(count(FindingKind::HighCost) > 3);
        let status = |s| traces.iter().filter(|t| t.status == s).count();
        assert!(status(TraceStatus::Failed) > 10 && status(TraceStatus::Recovered) > 3 && status(TraceStatus::Ok) > 250);
        // Children always lie within their parents.
        for t in &traces {
            for s in &t.spans {
                if let Some(p) = s.parent_index {
                    assert!(t.spans[p].start_ms <= s.start_ms && s.end_ms <= t.spans[p].end_ms, "{} in {}", s.id, t.id);
                }
            }
        }
    }
}
