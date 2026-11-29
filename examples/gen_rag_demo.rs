//! Write a matching RAG demo pair: a chunk-embedding Parquet file and a JSONL
//! retrieval log that references its chunk IDs.
//!
//! `cargo run --release --example gen_rag_demo -- [out_dir] [chunks] [queries]`
//!
//! Drop `rag_chunks.parquet` first, then `rag_retrievals.jsonl`.

use std::io::Write;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float32Array, Int64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde_json::json;
use vector_lens::dataset::{ChunkIds, CoordTransform, LoadedData, generate};
use vector_lens::retrieval::simulate;

const TOPICS: [&str; 8] = ["auth", "billing", "search", "infra", "sdk", "security", "analytics", "support"];

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = std::path::PathBuf::from(args.next().unwrap_or_else(|| ".".into()));
    let chunks: u32 = args.next().map_or(Ok(50_000), |s| s.parse())?;
    let queries: usize = args.next().map_or(Ok(500), |s| s.parse())?;
    std::fs::create_dir_all(&out_dir)?;

    // Chunk cloud in arbitrary "UMAP units" (scaled + offset to prove the
    // loader's normalization and the log's raw x/y/z line up).
    let mut nodes = generate(chunks, 11);
    for n in &mut nodes {
        n.position = n.position.map(|v| v * 0.1 + 5.0);
    }
    let mut ids = ChunkIds::new_str();
    let id_strings: Vec<String> = (0..nodes.len()).map(|i| format!("doc{:05}#{}", i / 8, i % 8)).collect();
    id_strings.iter().for_each(|id| ids.push_str(id));

    let column = |f: fn(&vector_lens::gpu_types::GpuNode) -> f32| -> ArrayRef { Arc::new(Float32Array::from_iter_values(nodes.iter().map(f))) };
    let batch = RecordBatch::try_from_iter([
        ("chunk_id", Arc::new(StringArray::from_iter_values(&id_strings)) as ArrayRef),
        ("x", column(|n| n.position[0])),
        ("y", column(|n| n.position[1])),
        ("z", column(|n| n.position[2])),
        ("topic", Arc::new(StringArray::from_iter_values((0..nodes.len()).map(|i| TOPICS[i * 7 % 8])))),
        ("token_count", Arc::new(Int64Array::from_iter_values((0..nodes.len() as i64).map(|i| 120 + (i * 37) % 900)))),
        ("text", Arc::new(StringArray::from_iter_values(id_strings.iter().map(|id| format!("Chunk {id}: lorem ipsum dolor sit amet."))))),
    ])?;
    let parquet_path = out_dir.join("rag_chunks.parquet");
    let props = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
    let mut writer = ArrowWriter::try_new(std::fs::File::create(&parquet_path)?, batch.schema(), Some(props))?;
    writer.write(&batch)?;
    writer.close()?;

    // Raw coordinates == stored coordinates, so the identity transform makes
    // the simulator emit x/y/z in the same raw units as the Parquet file.
    let data = LoadedData { nodes, ids, transform: CoordTransform::IDENTITY };
    let log_path = out_dir.join("rag_retrievals.jsonl");
    let mut log = std::io::BufWriter::new(std::fs::File::create(&log_path)?);
    for (i, r) in simulate(&data, queries, 8, 7).iter().enumerate() {
        let retrieved: Vec<_> = r.hits.iter().map(|h| json!({"chunk_id": h.key.to_string(), "score": h.score, "rank": h.rank})).collect();
        let mut record = json!({
            "query_id": r.id,
            "query": r.query,
            "timestamp": format!("2026-11-29T10:{:02}:{:02}Z", i / 60 % 60, i % 60),
            "retrieved": retrieved,
            "latency_ms": r.latency_ms,
            "error": r.error,
        });
        // Half the queries carry projected coordinates; the rest are placed at their hits' centroid.
        if let (Some([x, y, z]), true) = (r.coords, i % 2 == 0) {
            record["x"] = json!(x);
            record["y"] = json!(y);
            record["z"] = json!(z);
        }
        writeln!(log, "{record}")?;
    }
    log.flush()?;
    println!("wrote {} and {}", parquet_path.display(), log_path.display());
    Ok(())
}
