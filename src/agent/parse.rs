//! Agent trace parsing (and export) for two formats.
//!
//! # Generic span JSON / JSONL
//! One span per line (or a JSON array, or `{"trace_id": .., "spans": [..]}`
//! objects):
//!
//! ```json
//! {"trace_id": "run-17", "span_id": "s3", "parent_id": "s1", "kind": "tool", "name": "web_search",
//!  "start_ms": 1764410403120, "end_ms": 1764410404310, "input_tokens": 0, "output_tokens": 0,
//!  "cost": 0.0, "status": "ok", "error": null, "input": {"q": "..."}, "output": "...", "agent": "researcher"}
//! ```
//!
//! `kind`: llm | tool | retrieval | agent | memory | human (others are wrappers).
//! Times: epoch ms / s / us / ns numbers or ISO 8601 strings (`start`, `end`,
//! `duration_ms` also accepted). Aliases: `spanId`, `parent_span_id`,
//! `prompt_tokens`, `completion_tokens`, `usage.{input,output}_tokens`, ...
//!
//! # OpenTelemetry (OTLP JSON)
//! `{"resourceSpans": [{"scopeSpans": [{"spans": [...]}]}]}`, as written by the
//! OTel collector file exporter (one request per line also works) and by
//! LangSmith / Langfuse OTel exports. Step kinds and metrics come from the
//! GenAI semantic conventions (`gen_ai.operation.name`, `gen_ai.tool.name`,
//! `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.agent.name`) or
//! OpenInference (`openinference.span.kind`, `llm.token_count.*`).

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use anyhow::{Result, bail};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::model::{Span, SpanKind, Trace, preview};

// ---------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------

/// Epoch milliseconds from a number (auto-detecting s / ms / us / ns) or an
/// ISO 8601 / RFC 3339 string.
pub fn time_ms(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64().map(scale_epoch),
        Value::String(s) => s.trim().parse::<f64>().ok().map(scale_epoch).or_else(|| parse_iso8601(s)),
        _ => None,
    }
}

fn scale_epoch(v: f64) -> f64 {
    match v.abs() {
        a if a >= 1e17 => v / 1e6, // ns
        a if a >= 1e14 => v / 1e3, // us
        a if a >= 1e11 => v,       // ms
        _ => v * 1e3,              // s
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian date (H. Hinnant's algorithm).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `YYYY-MM-DD[T ]hh:mm[:ss[.fff]][Z|±hh[:]mm]` -> epoch ms (no zone = UTC).
pub fn parse_iso8601(s: &str) -> Option<f64> {
    let s = s.trim();
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<u32>().ok();
    let (y, mo, d) = (s.get(0..4)?.parse::<i64>().ok()?, num(5..7)?, num(8..10)?);
    if !matches!(s.as_bytes().get(10), Some(b'T' | b't' | b' ')) {
        return None;
    }
    let (h, mi) = (num(11..13)?, num(14..16)?);
    let mut rest = &s[16..];
    let mut secs = 0.0;
    if let Some(r) = rest.strip_prefix(':') {
        let end = r.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(r.len());
        secs = r[..end].parse::<f64>().ok()?;
        rest = &r[end..];
    }
    let offset_min = match rest.as_bytes().first() {
        None | Some(b'Z' | b'z') => 0i64,
        Some(&sign @ (b'+' | b'-')) => {
            let digits: String = rest[1..].chars().filter(char::is_ascii_digit).collect();
            let (oh, om) = (digits.get(0..2)?.parse::<i64>().ok()?, digits.get(2..4).map_or(Some(0), |m| m.parse().ok())?);
            let total = oh * 60 + om;
            if sign == b'+' { total } else { -total }
        }
        _ => return None,
    };
    let days = days_from_civil(y, mo, d);
    let minutes = days * 1440 + h as i64 * 60 + mi as i64 - offset_min;
    Some(minutes as f64 * 60_000.0 + secs * 1000.0)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn get<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| obj.get(*k)).filter(|v| !v.is_null())
}

fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

fn u64_of(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_f64().map(|f| f.max(0.0) as u64)).or_else(|| value.as_str()?.trim().parse().ok())
}

fn f64_of(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.trim().parse().ok())
}

fn hash_text(text: &str) -> u64 {
    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}

fn error_of(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Bool(true) => Some("error".into()),
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Object(o) => Some(get(o, &["message", "msg", "type"]).and_then(text_of).unwrap_or_else(|| Value::Object(o.clone()).to_string())),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Generic spans
// ---------------------------------------------------------------------------

fn generic_span(o: &Map<String, Value>, trace_hint: Option<&str>) -> Option<(String, Span)> {
    let id = get(o, &["span_id", "spanId", "id"]).and_then(text_of)?;
    let trace_id = get(o, &["trace_id", "traceId", "run_id"]).and_then(text_of).or_else(|| trace_hint.map(str::to_owned))?;
    let usage = o.get("usage").and_then(Value::as_object);
    let usage_get = |keys: &[&str]| get(o, keys).or_else(|| usage.and_then(|u| get(u, keys))).and_then(u64_of);

    let start = get(o, &["start_ms", "start_time", "start", "startTime", "timestamp", "startTimeUnixNano"]).and_then(time_ms)?;
    let end = get(o, &["end_ms", "end_time", "end", "endTime", "endTimeUnixNano"])
        .and_then(time_ms)
        .or_else(|| get(o, &["duration_ms", "latency_ms"]).and_then(f64_of).map(|d| start + d))
        .unwrap_or(start);

    let status_error = get(o, &["status"])
        .and_then(Value::as_str)
        .filter(|s| s.eq_ignore_ascii_case("error") || s.eq_ignore_ascii_case("failed"))
        .map(|_| get(o, &["status_message", "error_message"]).and_then(text_of).unwrap_or_else(|| "error".into()));
    let input = get(o, &["input", "inputs", "args", "arguments", "prompt"]);
    let kind = get(o, &["kind", "type", "span_kind", "run_type"]).and_then(Value::as_str).map_or(SpanKind::Other, SpanKind::parse);

    let span = Span {
        id,
        parent: get(o, &["parent_id", "parent_span_id", "parentSpanId", "parent_run_id", "parent"]).and_then(text_of).filter(|p| !p.is_empty()),
        name: get(o, &["name", "tool", "model", "operation"]).and_then(text_of).unwrap_or_else(|| kind.label().to_owned()),
        kind,
        start_ms: start,
        end_ms: end.max(start),
        input_tokens: usage_get(&["input_tokens", "prompt_tokens"]).or_else(|| usage_get(&["total_tokens"])).unwrap_or(0),
        output_tokens: usage_get(&["output_tokens", "completion_tokens"]).unwrap_or(0),
        cost: get(o, &["cost", "cost_usd", "total_cost"]).and_then(f64_of),
        error: error_of(o.get("error")).or(status_error),
        args_key: input.filter(|_| kind != SpanKind::Llm).and_then(text_of).map(|t| hash_text(&t)),
        input: input.and_then(text_of).map(|t| preview(&t)),
        output: get(o, &["output", "outputs", "result", "completion", "response"]).and_then(text_of).map(|t| preview(&t)),
        agent: get(o, &["agent", "agent_name"]).and_then(text_of),
        ..Default::default()
    };
    Some((trace_id, span))
}

// ---------------------------------------------------------------------------
// OTLP
// ---------------------------------------------------------------------------

/// OTLP `AnyValue` -> plain JSON.
fn any_value(v: &Value) -> Value {
    let Some(o) = v.as_object() else { return v.clone() };
    if let Some(s) = o.get("stringValue") {
        return s.clone();
    }
    if let Some(i) = o.get("intValue") {
        return u64_of(i).map_or(Value::Null, |n| json!(n));
    }
    if let Some(d) = o.get("doubleValue") {
        return d.clone();
    }
    if let Some(b) = o.get("boolValue") {
        return b.clone();
    }
    if let Some(a) = o.get("arrayValue").and_then(|a| a.get("values")).and_then(Value::as_array) {
        return Value::Array(a.iter().map(any_value).collect());
    }
    v.clone()
}

fn otlp_attributes(span: &Map<String, Value>) -> HashMap<String, Value> {
    span.get("attributes")
        .and_then(Value::as_array)
        .map(|attrs| {
            attrs
                .iter()
                .filter_map(|a| Some((a.get("key")?.as_str()?.to_owned(), any_value(a.get("value")?))))
                .collect()
        })
        .unwrap_or_default()
}

fn otlp_span(o: &Map<String, Value>) -> Option<(String, Span)> {
    let attrs = otlp_attributes(o);
    let attr = |keys: &[&str]| keys.iter().find_map(|k| attrs.get(*k)).filter(|v| !v.is_null());
    let attr_text = |keys: &[&str]| attr(keys).and_then(text_of);
    let span_name = o.get("name").and_then(Value::as_str).unwrap_or("span").to_owned();

    let kind = if let Some(op) = attr(&["gen_ai.operation.name"]).and_then(Value::as_str) {
        SpanKind::parse(op)
    } else if let Some(k) = attr(&["openinference.span.kind"]).and_then(Value::as_str) {
        SpanKind::parse(k)
    } else {
        let lower = span_name.to_ascii_lowercase();
        if lower.contains("retriev") {
            SpanKind::Retrieval
        } else if lower.contains("tool") {
            SpanKind::Tool
        } else if lower.contains("llm") || lower.starts_with("chat") {
            SpanKind::Llm
        } else {
            SpanKind::Other
        }
    };
    let name = match kind {
        SpanKind::Tool => attr_text(&["gen_ai.tool.name", "tool.name"]),
        SpanKind::Llm => attr_text(&["gen_ai.request.model", "gen_ai.response.model", "llm.model_name"]),
        SpanKind::Agent => attr_text(&["gen_ai.agent.name", "agent.name"]),
        _ => None,
    }
    .unwrap_or(span_name);

    let status = o.get("status").and_then(Value::as_object);
    let status_code = status.and_then(|s| s.get("code"));
    let failed = matches!(status_code, Some(Value::Number(n)) if n.as_u64() == Some(2))
        || matches!(status_code, Some(Value::String(s)) if s.contains("ERROR"));
    let error = failed
        .then(|| status.and_then(|s| s.get("message")).and_then(text_of).filter(|m| !m.is_empty()).or_else(|| attr_text(&["error.type"])).unwrap_or_else(|| "error".into()))
        .or_else(|| attr_text(&["error.type"]));

    let input = attr(&["gen_ai.tool.call.arguments", "input.value", "gen_ai.input.messages", "gen_ai.prompt"]);
    let start = o.get("startTimeUnixNano").and_then(time_ms)?;
    let end = o.get("endTimeUnixNano").and_then(time_ms).unwrap_or(start);
    let span = Span {
        id: o.get("spanId").and_then(text_of)?,
        parent: o.get("parentSpanId").and_then(text_of).filter(|p| !p.is_empty()),
        name,
        kind,
        start_ms: start,
        end_ms: end.max(start),
        input_tokens: attr(&["gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens", "llm.token_count.prompt"]).and_then(u64_of).unwrap_or(0),
        output_tokens: attr(&["gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens", "llm.token_count.completion"]).and_then(u64_of).unwrap_or(0),
        cost: attr(&["gen_ai.usage.cost", "llm.cost.total"]).and_then(f64_of),
        error,
        args_key: input.filter(|_| kind != SpanKind::Llm).and_then(text_of).map(|t| hash_text(&t)),
        input: input.and_then(text_of).map(|t| preview(&t)),
        output: attr_text(&["gen_ai.tool.call.result", "output.value", "gen_ai.output.messages", "gen_ai.completion"]).map(|t| preview(&t)),
        agent: attr_text(&["gen_ai.agent.name"]).filter(|_| kind != SpanKind::Agent),
        ..Default::default()
    };
    Some((o.get("traceId").and_then(text_of)?, span))
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn collect(value: &Value, trace_hint: Option<&str>, out: &mut Vec<(String, Span)>) {
    match value {
        Value::Array(items) => items.iter().for_each(|v| collect(v, trace_hint, out)),
        Value::Object(o) => {
            if let Some(resource_spans) = o.get("resourceSpans").and_then(Value::as_array) {
                for rs in resource_spans {
                    let scopes = rs.get("scopeSpans").or_else(|| rs.get("instrumentationLibrarySpans")).and_then(Value::as_array);
                    for scope in scopes.into_iter().flatten() {
                        for span in scope.get("spans").and_then(Value::as_array).into_iter().flatten() {
                            out.extend(span.as_object().and_then(otlp_span));
                        }
                    }
                }
            } else if let Some(spans) = get(o, &["spans", "runs", "observations"]).and_then(Value::as_array) {
                let trace = get(o, &["trace_id", "traceId", "id"]).and_then(text_of);
                spans.iter().for_each(|s| collect(s, trace.as_deref().or(trace_hint), out));
            } else if let Some(traces) = o.get("traces").and_then(Value::as_array) {
                traces.iter().for_each(|t| collect(t, trace_hint, out));
            } else if o.contains_key("span_id") || o.contains_key("spanId") || trace_hint.is_some() {
                out.extend(generic_span(o, trace_hint));
            }
        }
        _ => {}
    }
}

/// Parse agent traces from generic span JSON / JSONL or OTLP JSON.
pub fn parse_traces(bytes: &[u8]) -> Result<Vec<Trace>> {
    let mut spans = Vec::new();
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => collect(&value, None, &mut spans),
        Err(_) => {
            let text = std::str::from_utf8(bytes)?;
            for (line_no, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                match serde_json::from_str::<Value>(line) {
                    Ok(v) => collect(&v, None, &mut spans),
                    Err(e) => bail!("JSONL line {}: {e}", line_no + 1),
                }
            }
        }
    }
    if spans.is_empty() {
        bail!("no agent spans found (expected span_id/trace_id records or OTLP resourceSpans)");
    }

    // Group by trace, keeping first-seen order.
    let mut order: Vec<String> = Vec::new();
    let mut grouped: HashMap<String, Vec<Span>> = HashMap::new();
    for (trace_id, span) in spans {
        grouped
            .entry(trace_id.clone())
            .or_insert_with(|| {
                order.push(trace_id);
                Vec::new()
            })
            .push(span);
    }
    Ok(order
        .into_iter()
        .map(|id| {
            let spans = grouped.remove(&id).unwrap_or_default();
            Trace::new(id, spans)
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Export (demo data, round-trip tests)
// ---------------------------------------------------------------------------

/// One line of the generic JSONL format (the documented schema, as a type).
#[derive(Serialize)]
struct SpanRecord<'a> {
    trace_id: &'a str,
    span_id: &'a str,
    parent_id: Option<&'a str>,
    kind: &'static str,
    name: &'a str,
    start_ms: f64,
    end_ms: f64,
    input_tokens: u64,
    output_tokens: u64,
    cost: Option<f64>,
    status: &'static str,
    error: Option<&'a str>,
    input: Option<&'a str>,
    output: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent: Option<&'a str>,
}

/// Generic JSONL, one span per line.
pub fn to_jsonl(traces: &[Trace]) -> String {
    let mut out = String::new();
    for t in traces {
        for s in &t.spans {
            let record = SpanRecord {
                trace_id: &t.id,
                span_id: &s.id,
                parent_id: s.parent.as_deref(),
                kind: s.kind.label(),
                name: &s.name,
                start_ms: s.start_ms,
                end_ms: s.end_ms,
                input_tokens: s.input_tokens,
                output_tokens: s.output_tokens,
                cost: s.cost,
                status: if s.error.is_some() { "error" } else { "ok" },
                error: s.error.as_deref(),
                input: s.input.as_deref(),
                output: s.output.as_deref(),
                // Agents' own names identify them; other spans record their emitting agent.
                agent: s.agent.as_deref().filter(|_| s.kind != SpanKind::Agent),
            };
            out.push_str(&serde_json::to_string(&record).expect("span record serializes"));
            out.push('\n');
        }
    }
    out
}

/// OTLP JSON with GenAI semantic-convention attributes.
pub fn to_otlp(traces: &[Trace]) -> Value {
    let attr = |key: &str, value: Value| json!({"key": key, "value": value});
    let s = |v: &str| json!({"stringValue": v});
    let spans: Vec<Value> = traces
        .iter()
        .flat_map(|t| {
            t.spans.iter().map(move |sp| {
                let mut attrs = Vec::new();
                let op = match sp.kind {
                    SpanKind::Llm => Some("chat"),
                    SpanKind::Tool => Some("execute_tool"),
                    SpanKind::Agent => Some("invoke_agent"),
                    SpanKind::Retrieval => Some("retrieval"),
                    SpanKind::Memory => Some("memory"),
                    SpanKind::Human => Some("human"),
                    SpanKind::Other => None,
                };
                if let Some(op) = op {
                    attrs.push(attr("gen_ai.operation.name", s(op)));
                }
                match sp.kind {
                    SpanKind::Llm => attrs.push(attr("gen_ai.request.model", s(&sp.name))),
                    SpanKind::Tool => attrs.push(attr("gen_ai.tool.name", s(&sp.name))),
                    SpanKind::Agent => attrs.push(attr("gen_ai.agent.name", s(&sp.name))),
                    _ => {}
                }
                if sp.kind == SpanKind::Llm {
                    attrs.push(attr("gen_ai.usage.input_tokens", json!({"intValue": sp.input_tokens.to_string()})));
                    attrs.push(attr("gen_ai.usage.output_tokens", json!({"intValue": sp.output_tokens.to_string()})));
                }
                if let Some(c) = sp.cost {
                    attrs.push(attr("gen_ai.usage.cost", json!({"doubleValue": c})));
                }
                if let Some(input) = &sp.input {
                    let key = if sp.kind == SpanKind::Llm { "gen_ai.input.messages" } else { "gen_ai.tool.call.arguments" };
                    attrs.push(attr(key, s(input)));
                }
                if let Some(output) = &sp.output {
                    let key = if sp.kind == SpanKind::Llm { "gen_ai.output.messages" } else { "gen_ai.tool.call.result" };
                    attrs.push(attr(key, s(output)));
                }
                if let Some(agent) = sp.agent.as_ref().filter(|_| sp.kind != SpanKind::Agent) {
                    attrs.push(attr("gen_ai.agent.name", s(agent)));
                }
                let ns = |ms: f64| format!("{}", (ms * 1e6) as u128);
                json!({
                    "traceId": t.id, "spanId": sp.id, "parentSpanId": sp.parent.clone().unwrap_or_default(),
                    // GenAI conventions: "{operation} {name}" for model / tool / agent spans;
                    // other kinds have no name attribute, so the span name is the step name.
                    "name": match (sp.kind, op) {
                        (SpanKind::Llm | SpanKind::Tool | SpanKind::Agent, Some(op)) => format!("{op} {}", sp.name),
                        _ => sp.name.clone(),
                    },
                    "startTimeUnixNano": ns(sp.start_ms), "endTimeUnixNano": ns(sp.end_ms),
                    "attributes": attrs,
                    "status": match &sp.error { Some(m) => json!({"code": 2, "message": m}), None => json!({"code": 1}) },
                })
            })
        })
        .collect();
    json!({"resourceSpans": [{"resource": {"attributes": [attr("service.name", s("vector-lens-demo"))]},
        "scopeSpans": [{"scope": {"name": "vector-lens"}, "spans": spans}]}]})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::model::TraceStatus;

    #[test]
    fn parses_times() {
        let base = 1_764_410_400_000.0; // 2025-11-29T10:00:00Z
        assert_eq!(parse_iso8601("2025-11-29T10:00:00Z"), Some(base));
        assert_eq!(parse_iso8601("2025-11-29 18:00:00.250+08:00"), Some(base + 250.0));
        assert_eq!(parse_iso8601("2025-11-29T09:30-00:30"), Some(base));
        assert_eq!(parse_iso8601("not a date"), None);
        assert_eq!(time_ms(&json!(1_764_410_400)), Some(base));
        assert_eq!(time_ms(&json!("1764410400000000000")), Some(base));
        assert_eq!(time_ms(&json!(base)), Some(base));
    }

    #[test]
    fn parses_generic_spans_with_aliases() {
        let jsonl = br#"{"trace_id":"r1","span_id":"a","kind":"agent","name":"researcher","start":"2025-11-29T10:00:00Z","end":"2025-11-29T10:00:05Z"}
{"traceId":"r1","spanId":"b","parent_span_id":"a","type":"tool","tool":"web_search","start_ms":1764410401000,"duration_ms":500,"args":{"q":"x"},"status":"error","status_message":"429"}
{"trace_id":"r1","span_id":"c","parent_id":"a","kind":"chat","model":"gpt-4o","start_ms":1764410402000,"end_ms":1764410403000,"usage":{"prompt_tokens":900,"completion_tokens":100},"cost":0.004}"#;
        let traces = parse_traces(jsonl).unwrap();
        assert_eq!(traces.len(), 1);
        let t = &traces[0];
        assert_eq!(t.status, TraceStatus::Recovered);
        let tool = t.spans.iter().find(|s| s.id == "b").unwrap();
        assert_eq!((tool.kind, tool.name.as_str(), tool.duration_ms()), (SpanKind::Tool, "web_search", 500.0));
        assert_eq!(tool.error.as_deref(), Some("429"));
        assert_eq!(tool.agent.as_deref(), Some("researcher"));
        assert!(tool.args_key.is_some());
        let llm = t.spans.iter().find(|s| s.id == "c").unwrap();
        assert_eq!((llm.kind, llm.input_tokens, llm.output_tokens, llm.cost), (SpanKind::Llm, 900, 100, Some(0.004)));
        assert!(parse_traces(br#"[{"query":"rag record","retrieved":[]}]"#).is_err());
    }

    #[test]
    fn parses_otlp_genai_and_openinference() {
        let otlp = json!({"resourceSpans": [{"scopeSpans": [{"spans": [
            {"traceId": "t1", "spanId": "1", "name": "invoke_agent planner", "startTimeUnixNano": "1764410400000000000", "endTimeUnixNano": "1764410402000000000",
             "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "invoke_agent"}}, {"key": "gen_ai.agent.name", "value": {"stringValue": "planner"}}]},
            {"traceId": "t1", "spanId": "2", "parentSpanId": "1", "name": "chat", "startTimeUnixNano": "1764410400100000000", "endTimeUnixNano": "1764410401000000000",
             "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}, {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                            {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "1200"}}, {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 80}}]},
            {"traceId": "t1", "spanId": "3", "parentSpanId": "1", "name": "retrieve docs", "startTimeUnixNano": "1764410401100000000", "endTimeUnixNano": "1764410401900000000",
             "attributes": [{"key": "openinference.span.kind", "value": {"stringValue": "RETRIEVER"}}], "status": {"code": 2, "message": "index offline"}}
        ]}]}]});
        let traces = parse_traces(otlp.to_string().as_bytes()).unwrap();
        let t = &traces[0];
        assert_eq!(t.spans.len(), 3);
        assert_eq!((t.spans[0].kind, t.spans[0].name.as_str()), (SpanKind::Agent, "planner"));
        assert_eq!((t.spans[1].kind, t.spans[1].name.as_str(), t.spans[1].input_tokens, t.spans[1].output_tokens), (SpanKind::Llm, "gpt-4o", 1200, 80));
        assert_eq!((t.spans[2].kind, t.spans[2].error.as_deref()), (SpanKind::Retrieval, Some("index offline")));
        assert_eq!(t.spans[1].duration_ms(), 900.0);
    }

    #[test]
    fn exports_roundtrip_through_both_formats() {
        let traces = crate::agent::simulate::simulate(20, 4);
        for parsed in [parse_traces(to_jsonl(&traces).as_bytes()).unwrap(), parse_traces(to_otlp(&traces).to_string().as_bytes()).unwrap()] {
            assert_eq!(parsed.len(), traces.len());
            for (a, b) in parsed.iter().zip(&traces) {
                assert_eq!((a.id.as_str(), a.status, a.spans.len(), a.tokens), (b.id.as_str(), b.status, b.spans.len(), b.tokens));
                for (x, y) in a.spans.iter().zip(&b.spans) {
                    assert_eq!((x.kind, &x.name, &x.error, &x.agent, x.depth), (y.kind, &y.name, &y.error, &y.agent, y.depth));
                    assert!((x.start_ms - y.start_ms).abs() < 1e-3 && (x.end_ms - y.end_ms).abs() < 1e-3);
                }
            }
        }
    }
}
