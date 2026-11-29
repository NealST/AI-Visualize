//! Agent trajectory data model.
//!
//! A [`Trace`] is one agent run (task) made of [`Span`]s: LLM calls, tool
//! calls, retrievals, sub-agent invocations, ... Spans form a tree through
//! their parent IDs and carry timing, token, cost and error information.

use std::collections::HashMap;

/// Characters kept from span inputs / outputs (previews for the UI).
pub const PREVIEW_CHARS: usize = 2_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum SpanKind {
    Llm,
    Tool,
    Retrieval,
    /// Agent invocation / hand-off (also the usual root of a run).
    Agent,
    Memory,
    Human,
    /// Chains, wrappers and anything unrecognized (not part of the flow).
    #[default]
    Other,
}

impl SpanKind {
    /// Lenient mapping from the kind names used by common tracing formats.
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" | "chat" | "chat_model" | "completion" | "text_completion" | "generation" | "generate_content" | "model" => Self::Llm,
            "tool" | "function" | "execute_tool" | "tool_call" | "action" => Self::Tool,
            "retriever" | "retrieval" | "retrieve" | "embedding" | "embeddings" | "vectorstore" | "reranker" => Self::Retrieval,
            "agent" | "invoke_agent" | "create_agent" | "handoff" | "sub_agent" => Self::Agent,
            "memory" => Self::Memory,
            "human" | "user" | "approval" | "human_input" => Self::Human,
            _ => Self::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Tool => "tool",
            Self::Retrieval => "retrieval",
            Self::Agent => "agent",
            Self::Memory => "memory",
            Self::Human => "human",
            Self::Other => "other",
        }
    }

    /// Kinds that are steps of the agent's behavior (shown in the flow graph).
    pub fn is_action(self) -> bool {
        self != Self::Other
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Span {
    pub id: String,
    pub parent: Option<String>,
    pub name: String,
    pub kind: SpanKind,
    pub start_ms: f64,
    pub end_ms: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost: Option<f64>,
    pub error: Option<String>,
    pub input: Option<String>,
    pub output: Option<String>,
    /// Agent that emitted the span (inherited from ancestors when absent).
    pub agent: Option<String>,
    /// Hash of the call arguments (tools / retrievals) for loop detection.
    pub args_key: Option<u64>,
    /// Derived by [`Trace::new`].
    pub parent_index: Option<usize>,
    pub depth: u32,
}

impl Span {
    pub fn duration_ms(&self) -> f64 {
        (self.end_ms - self.start_ms).max(0.0)
    }

    pub fn tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    /// `kind:name`, the identity of a step in the flow graph.
    pub fn step_key(&self) -> String {
        format!("{}:{}", self.kind.label(), self.name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindingKind {
    /// Repeated identical calls or a repeating cycle of steps.
    Loop,
    /// A step consuming far more tokens than its peers.
    HighCost,
    /// A step taking far longer than its peers.
    Slow,
    /// The original failure in an error chain.
    ErrorRoot,
}

impl FindingKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Loop => "loop",
            Self::HighCost => "high cost",
            Self::Slow => "slow",
            Self::ErrorRoot => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub kind: FindingKind,
    /// Indices into `Trace::spans`.
    pub spans: Vec<usize>,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceStatus {
    Ok,
    /// Some steps failed but the run itself succeeded (retries / fallbacks).
    Recovered,
    Failed,
}

impl TraceStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Recovered => "recovered",
            Self::Failed => "failed",
        }
    }
}

/// One agent run.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    pub id: String,
    /// Sorted by start time (parents before children on ties).
    pub spans: Vec<Span>,
    pub status: TraceStatus,
    pub start_ms: f64,
    pub end_ms: f64,
    pub tokens: u64,
    pub cost: Option<f64>,
    pub findings: Vec<Finding>,
}

impl Trace {
    /// Build a trace: sort spans, link parents, compute depth, inherit agent
    /// names and derive the run status.
    pub fn new(id: String, mut spans: Vec<Span>) -> Self {
        // Parents sort before children on equal start times (ancestor count as tie-breaker).
        let parent_of: HashMap<String, String> = spans.iter().filter_map(|s| s.parent.clone().map(|p| (s.id.clone(), p))).collect();
        let ancestors = |id: &str| {
            let (mut n, mut cur) = (0u32, id);
            while let Some(p) = parent_of.get(cur) {
                n += 1;
                if n > 64 {
                    break;
                }
                cur = p;
            }
            n
        };
        let hints: HashMap<String, u32> = spans.iter().map(|s| (s.id.clone(), ancestors(&s.id))).collect();
        spans.sort_by(|a, b| a.start_ms.total_cmp(&b.start_ms).then(hints[&a.id].cmp(&hints[&b.id])));

        let index: HashMap<String, usize> = spans.iter().enumerate().map(|(i, s)| (s.id.clone(), i)).collect();
        for (i, span) in spans.iter_mut().enumerate() {
            span.parent_index = span.parent.as_ref().and_then(|p| index.get(p).copied()).filter(|&p| p != i);
        }
        // Depth + inherited agent, walking up (cycle-safe).
        for i in 0..spans.len() {
            let mut depth = 0;
            let mut agent = spans[i].agent.clone();
            let mut cur = spans[i].parent_index;
            while let Some(p) = cur {
                depth += 1;
                if agent.is_none() && spans[p].kind == SpanKind::Agent {
                    agent = Some(spans[p].name.clone());
                }
                if depth > 64 {
                    break;
                }
                cur = spans[p].parent_index;
            }
            spans[i].depth = depth;
            spans[i].agent = agent;
        }

        let start_ms = spans.iter().map(|s| s.start_ms).fold(f64::INFINITY, f64::min);
        let end_ms = spans.iter().map(|s| s.end_ms).fold(f64::NEG_INFINITY, f64::max);
        let has_error = spans.iter().any(|s| s.error.is_some());
        let root_error = spans.iter().any(|s| s.parent_index.is_none() && s.error.is_some());
        let status = match (root_error, has_error) {
            (true, _) => TraceStatus::Failed,
            (false, true) => TraceStatus::Recovered,
            _ => TraceStatus::Ok,
        };
        let costs: Vec<f64> = spans.iter().filter_map(|s| s.cost).collect();
        Self {
            id,
            status,
            start_ms: if start_ms.is_finite() { start_ms } else { 0.0 },
            end_ms: if end_ms.is_finite() { end_ms } else { 0.0 },
            tokens: spans.iter().map(Span::tokens).sum(),
            cost: (!costs.is_empty()).then(|| costs.iter().sum()),
            findings: Vec::new(),
            spans,
        }
    }

    pub fn duration_ms(&self) -> f64 {
        (self.end_ms - self.start_ms).max(0.0)
    }

    /// Behavior steps in time order.
    pub fn actions(&self) -> impl Iterator<Item = (usize, &Span)> {
        self.spans.iter().enumerate().filter(|(_, s)| s.kind.is_action())
    }

    /// Spans in depth-first tree order (children by start time), for waterfalls.
    pub fn tree_order(&self) -> Vec<usize> {
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); self.spans.len()];
        let mut roots = Vec::new();
        for (i, s) in self.spans.iter().enumerate() {
            match s.parent_index {
                Some(p) => children[p].push(i),
                None => roots.push(i),
            }
        }
        let mut order = Vec::with_capacity(self.spans.len());
        let mut visited = vec![false; self.spans.len()];
        let mut stack: Vec<usize> = roots.into_iter().rev().collect();
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut visited[i], true) {
                continue;
            }
            order.push(i);
            stack.extend(children[i].iter().rev());
        }
        // Spans unreachable from a root (parent cycles) are still listed.
        order.extend((0..self.spans.len()).filter(|&i| !visited[i]));
        order
    }

    pub fn has_finding(&self, kind: FindingKind) -> bool {
        self.findings.iter().any(|f| f.kind == kind)
    }
}

/// Truncate a preview string to [`PREVIEW_CHARS`].
pub fn preview(text: &str) -> String {
    match text.char_indices().nth(PREVIEW_CHARS) {
        Some((cut, _)) => format!("{}...", &text[..cut]),
        None => text.to_owned(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn span(id: &str, parent: Option<&str>, kind: SpanKind, name: &str, start: f64, end: f64) -> Span {
        Span {
            id: id.into(),
            parent: parent.map(Into::into),
            name: name.into(),
            kind,
            start_ms: start,
            end_ms: end,
            ..Default::default()
        }
    }

    #[test]
    fn builds_tree_depth_agent_and_status() {
        let mut failing = span("t", Some("r"), SpanKind::Tool, "sql", 10.0, 20.0);
        failing.error = Some("timeout".into());
        let spans = vec![
            failing,
            span("r", None, SpanKind::Agent, "analyst", 0.0, 30.0),
            span("l", Some("r"), SpanKind::Llm, "gpt", 0.0, 5.0),
        ];
        let trace = Trace::new("run".into(), spans.clone());
        assert_eq!(trace.spans.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["r", "l", "t"]);
        assert_eq!(trace.spans[2].depth, 1);
        assert_eq!(trace.spans[2].agent.as_deref(), Some("analyst"));
        assert_eq!(trace.status, TraceStatus::Recovered);
        assert_eq!(trace.duration_ms(), 30.0);
        assert_eq!(trace.tree_order(), [0, 1, 2]);

        let mut root_failed = spans;
        root_failed[1].error = Some("run failed".into());
        assert_eq!(Trace::new("run".into(), root_failed).status, TraceStatus::Failed);
    }
}
