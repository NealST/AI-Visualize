//! Automatic detection of problems in agent runs.
//!
//! - **Loops**: the same call repeated back-to-back (period 1) or a cycle of
//!   2-3 steps repeating (period 2-3). Tool / retrieval steps must also have
//!   identical arguments (when known); LLM steps compare by name only, since
//!   their prompts naturally differ between iterations.
//! - **High cost / slow**: steps far above their peers (same step kind) in
//!   tokens or latency.
//! - **Error roots**: the original failing step of each error chain, with
//!   the ancestors the error propagated to.

use std::collections::HashMap;

use super::model::{Finding, FindingKind, Span, SpanKind, Trace, TraceStatus};

/// Repetitions of a pattern that make a loop.
const MIN_LOOP_REPEATS: usize = 3;
/// Required repetitions when call arguments are unknown (less certain).
const MIN_LOOP_REPEATS_NO_ARGS: usize = 5;
/// Back-to-back LLM calls (plan -> critique -> refine) are often legitimate.
const MIN_LLM_REPEATS: usize = 6;
/// Outlier = above this quantile of peers AND this multiple of their median.
const OUTLIER_QUANTILE: f64 = 0.99;
const OUTLIER_MEDIAN_FACTOR: f64 = 4.0;
const MIN_HIGH_COST_TOKENS: u64 = 4_000;
const MIN_SLOW_MS: f64 = 5_000.0;

fn same_step(a: &Span, b: &Span) -> bool {
    a.kind == b.kind && a.name == b.name && (a.kind == SpanKind::Llm || a.args_key == b.args_key)
}

/// Find repeating patterns in the action sequence (indices into `trace.spans`).
fn detect_loops(trace: &Trace) -> Vec<Finding> {
    let seq: Vec<usize> = trace.actions().filter(|(_, s)| s.kind != SpanKind::Agent).map(|(i, _)| i).collect();
    let spans = &trace.spans;
    let mut findings = Vec::new();
    let mut covered = vec![false; seq.len()];

    for period in 1..=3usize {
        let mut i = 0;
        while i + period <= seq.len() {
            let window = &seq[i..i + period];
            // A period-p window made of one repeated step is a period-1 loop.
            if period > 1 && window.iter().all(|&w| same_step(&spans[w], &spans[window[0]])) {
                i += 1;
                continue;
            }
            let mut repeats = 1;
            while i + (repeats + 1) * period <= seq.len()
                && (0..period).all(|k| same_step(&spans[seq[i + repeats * period + k]], &spans[window[k]]))
            {
                repeats += 1;
            }
            let args_unknown = window.iter().any(|&w| spans[w].kind != SpanKind::Llm && spans[w].args_key.is_none());
            let needed = if period == 1 && spans[window[0]].kind == SpanKind::Llm {
                MIN_LLM_REPEATS
            } else if args_unknown {
                MIN_LOOP_REPEATS_NO_ARGS
            } else {
                MIN_LOOP_REPEATS
            };
            let range = i..i + repeats * period;
            if repeats >= needed && !covered[range.clone()].iter().any(|&c| c) {
                covered[range.clone()].iter_mut().for_each(|c| *c = true);
                let steps: Vec<_> = window.iter().map(|&w| spans[w].name.as_str()).collect();
                let detail = if args_unknown { "" } else { " with identical arguments" };
                let message = if period == 1 {
                    format!("{} called {repeats}x in a row{detail}", steps[0])
                } else {
                    format!("cycle {} repeated {repeats}x{detail}", steps.join(" -> "))
                };
                findings.push(Finding {
                    kind: FindingKind::Loop,
                    spans: range.map(|r| seq[r]).collect(),
                    message,
                });
                i += repeats * period;
            } else {
                i += 1;
            }
        }
    }
    findings
}

fn detect_error_roots(trace: &Trace) -> Vec<Finding> {
    let spans = &trace.spans;
    let mut has_failed_child = vec![false; spans.len()];
    for s in spans.iter().filter(|s| s.error.is_some()) {
        if let Some(p) = s.parent_index {
            has_failed_child[p] = true;
        }
    }
    spans
        .iter()
        .enumerate()
        .filter(|(i, s)| s.error.is_some() && !has_failed_child[*i])
        .map(|(i, s)| {
            // Walk up through failed ancestors: how far did the error propagate?
            let mut chain = vec![i];
            let mut cur = s.parent_index;
            while let Some(p) = cur.filter(|&p| spans[p].error.is_some()) {
                chain.push(p);
                cur = spans[p].parent_index;
            }
            let error = s.error.as_deref().unwrap_or("error");
            let mut message = format!("{} failed: {}", s.name, crate::ui::truncate(error, 120));
            if chain.len() > 1 {
                let path: Vec<_> = chain[1..].iter().map(|&c| spans[c].name.as_str()).collect();
                message.push_str(&format!(" -> propagated to {}", path.join(" -> ")));
            } else if trace.status != TraceStatus::Failed {
                message.push_str(" (recovered)");
            }
            Finding {
                kind: FindingKind::ErrorRoot,
                spans: chain,
                message,
            }
        })
        .collect()
}

fn quantile(mut values: Vec<f64>, q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let k = ((values.len() - 1) as f64 * q) as usize;
    Some(*values.select_nth_unstable_by(k, f64::total_cmp).1)
}

/// Per-kind outlier thresholds (tokens, ms) over every span of every trace.
fn outlier_thresholds(traces: &[Trace]) -> HashMap<SpanKind, (f64, f64)> {
    let mut by_kind: HashMap<SpanKind, (Vec<f64>, Vec<f64>)> = HashMap::new();
    for s in traces.iter().flat_map(|t| &t.spans).filter(|s| s.kind.is_action() && s.kind != SpanKind::Agent) {
        let entry = by_kind.entry(s.kind).or_default();
        entry.0.push(s.tokens() as f64);
        entry.1.push(s.duration_ms());
    }
    by_kind
        .into_iter()
        .map(|(kind, (tokens, durations))| {
            let threshold = |v: Vec<f64>, floor: f64| {
                let median = quantile(v.clone(), 0.5).unwrap_or(0.0);
                quantile(v, OUTLIER_QUANTILE).unwrap_or(f64::INFINITY).max(median * OUTLIER_MEDIAN_FACTOR).max(floor)
            };
            (kind, (threshold(tokens, MIN_HIGH_COST_TOKENS as f64), threshold(durations, MIN_SLOW_MS)))
        })
        .collect()
}

/// Fill `findings` of every trace (replacing previous results).
pub fn analyze(traces: &mut [Trace]) {
    let thresholds = outlier_thresholds(traces);
    for trace in traces.iter_mut() {
        let mut findings = detect_loops(trace);
        findings.extend(detect_error_roots(trace));
        for (i, s) in trace.spans.iter().enumerate() {
            let Some(&(max_tokens, max_ms)) = thresholds.get(&s.kind) else { continue };
            if s.tokens() as f64 > max_tokens {
                findings.push(Finding {
                    kind: FindingKind::HighCost,
                    spans: vec![i],
                    message: format!("{} used {} tokens (peers p99 {:.0})", s.name, s.tokens(), max_tokens),
                });
            }
            if s.duration_ms() > max_ms {
                findings.push(Finding {
                    kind: FindingKind::Slow,
                    spans: vec![i],
                    message: format!("{} took {:.1} s (peers p99 {:.1} s)", s.name, s.duration_ms() / 1e3, max_ms / 1e3),
                });
            }
        }
        trace.findings = findings;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::model::tests::span;

    fn tool(id: &str, name: &str, t: f64, args: Option<u64>) -> Span {
        Span {
            args_key: args,
            ..span(id, Some("root"), SpanKind::Tool, name, t, t + 1.0)
        }
    }

    fn llm(id: &str, t: f64) -> Span {
        span(id, Some("root"), SpanKind::Llm, "gpt-4o", t, t + 1.0)
    }

    fn run(mut spans: Vec<Span>) -> Trace {
        spans.push(span("root", None, SpanKind::Agent, "agent", 0.0, 100.0));
        let mut traces = vec![Trace::new("t".into(), spans)];
        analyze(&mut traces);
        traces.pop().unwrap()
    }

    #[test]
    fn detects_identical_repeats_and_cycles() {
        let t = run((0..4).map(|i| tool(&format!("s{i}"), "web_search", i as f64 * 2.0, Some(7))).collect());
        let loops: Vec<_> = t.findings.iter().filter(|f| f.kind == FindingKind::Loop).collect();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].spans.len(), 4);
        assert!(loops[0].message.contains("web_search called 4x in a row with identical arguments"), "{}", loops[0].message);

        // think -> search(same args) x3 is a cycle.
        let cycle: Vec<_> = (0..3).flat_map(|i| [llm(&format!("l{i}"), i as f64 * 4.0), tool(&format!("t{i}"), "web_search", i as f64 * 4.0 + 2.0, Some(1))]).collect();
        let t = run(cycle);
        assert!(t.findings.iter().any(|f| f.kind == FindingKind::Loop && f.message.starts_with("cycle gpt-4o -> web_search repeated 3x")));
    }

    #[test]
    fn ignores_normal_react_iterations() {
        // Same tool, different arguments each time: a healthy ReAct loop.
        let healthy: Vec<_> = (0..4).flat_map(|i| [llm(&format!("l{i}"), i as f64 * 4.0), tool(&format!("t{i}"), "web_search", i as f64 * 4.0 + 2.0, Some(i))]).collect();
        assert!(!run(healthy).has_finding(FindingKind::Loop));
        // Unknown arguments need more evidence (5 repeats).
        let unknown: Vec<_> = (0..4).map(|i| tool(&format!("s{i}"), "fetch", i as f64 * 2.0, None)).collect();
        assert!(!run(unknown).has_finding(FindingKind::Loop));
    }

    #[test]
    fn finds_error_root_and_propagation() {
        let mut sql = tool("sql", "sql_query", 5.0, Some(1));
        sql.parent = Some("analyst".into());
        sql.error = Some("timeout after 30s".into());
        let mut analyst = span("analyst", Some("root"), SpanKind::Agent, "analyst", 1.0, 50.0);
        analyst.error = Some("tool failed".into());
        let mut root = span("root", None, SpanKind::Agent, "orchestrator", 0.0, 100.0);
        root.error = Some("run failed".into());
        let mut traces = vec![Trace::new("t".into(), vec![root, analyst, sql])];
        analyze(&mut traces);
        let roots: Vec<_> = traces[0].findings.iter().filter(|f| f.kind == FindingKind::ErrorRoot).collect();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].message, "sql_query failed: timeout after 30s -> propagated to analyst -> orchestrator");
        assert_eq!(roots[0].spans.len(), 3);
    }

    #[test]
    fn flags_token_outliers_against_peers() {
        let mut traces: Vec<Trace> = (0..50)
            .map(|i| {
                let mut l = llm("l", 0.0);
                l.input_tokens = if i == 7 { 60_000 } else { 1_000 + i * 10 };
                Trace::new(format!("t{i}"), vec![span("root", None, SpanKind::Agent, "a", 0.0, 2.0), l])
            })
            .collect();
        analyze(&mut traces);
        let flagged: Vec<_> = traces.iter().filter(|t| t.has_finding(FindingKind::HighCost)).map(|t| t.id.as_str()).collect();
        assert_eq!(flagged, ["t7"]);
    }
}
