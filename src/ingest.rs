//! File ingestion entry point shared by native drag-and-drop
//! (`WindowEvent::DroppedFile`) and the browser's DOM `drop` event.
//!
//! Parquet files, RAG retrieval logs and agent traces are loaded by their own
//! modules; anything else dropped is inspected here and summarized for the UI.

const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Json,
    Parquet,
    Unsupported,
}

impl FileKind {
    pub fn from_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".json") || lower.ends_with(".jsonl") {
            Self::Json
        } else if lower.ends_with(".parquet") {
            Self::Parquet
        } else {
            Self::Unsupported
        }
    }

    /// Whether the byte-stream path needs the whole file (JSON is parsed,
    /// Parquet is decoded); unsupported files only need a short header.
    pub fn needs_full_contents(self) -> bool {
        matches!(self, Self::Json | Self::Parquet)
    }
}

/// What the UI shows for a dropped file.
#[derive(Debug, Clone)]
pub struct DroppedFileInfo {
    pub name: String,
    pub size_bytes: u64,
    pub kind: FileKind,
    pub summary: String,
}

/// Inspect a dropped file. `bytes` is either the whole file or (for kinds
/// where [`FileKind::needs_full_contents`] is false) just its first bytes.
pub fn inspect(name: &str, size_bytes: u64, bytes: &[u8]) -> DroppedFileInfo {
    let kind = FileKind::from_name(name);
    let summary = match kind {
        FileKind::Json => summarize_json(bytes),
        FileKind::Parquet if bytes.starts_with(PARQUET_MAGIC) => "Parquet file (PAR1 header OK)".into(),
        FileKind::Parquet => "Not a valid Parquet file (missing PAR1 magic)".into(),
        FileKind::Unsupported => "Unsupported type (expected .json or .parquet)".into(),
    };
    DroppedFileInfo {
        name: name.to_owned(),
        size_bytes,
        kind,
        summary,
    }
}

fn summarize_json(bytes: &[u8]) -> String {
    match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(serde_json::Value::Array(items)) => format!("JSON array with {} items", items.len()),
        Ok(serde_json::Value::Object(map)) => format!("JSON object with {} keys", map.len()),
        Ok(_) => "JSON scalar value".into(),
        Err(err) => format!("Invalid JSON: {err}"),
    }
}

/// Human readable byte size, e.g. `1.50 MB`.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_plain_json() {
        let info = inspect("x.json", 9, br#"{"a":1}"#);
        assert_eq!((info.kind, info.summary.as_str()), (FileKind::Json, "JSON object with 1 keys"));
        assert_eq!(inspect("x.JSON", 7, b"[1,2,3]").summary, "JSON array with 3 items");
        assert!(inspect("x.json", 3, b"{]").summary.starts_with("Invalid JSON"));
    }

    #[test]
    fn checks_parquet_magic_and_formats_sizes() {
        assert!(inspect("e.parquet", 1 << 20, b"PAR1").summary.contains("OK"));
        assert!(inspect("e.parquet", 4, b"nope").summary.contains("Not a valid"));
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536 * 1024), "1.50 MB");
    }
}
