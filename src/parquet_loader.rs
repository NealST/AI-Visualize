//! Parquet -> `GpuNode` loader shared by the desktop app and the browser.
//!
//! The core [`load_parquet`] is generic over parquet's [`ChunkReader`]:
//! - Desktop passes a `std::fs::File`, so column pruning skips the bytes of
//!   unused columns (e.g. 1536-d embeddings) *on disk*: they are never read.
//! - The browser worker uses [`load_parquet_ranged`] with a
//!   [`crate::range_reader::RangeSource`] (`File.slice()` or HTTP `Range`),
//!   so even GB-scale files only cost the bytes of the needed columns.
//! - [`parse_parquet_bytes`] / in-memory [`Bytes`] remain for callers that
//!   already hold the whole file.
//!
//! Column detection is name-based and case-insensitive:
//! - position: `x`, `y` (required) and optional `z` (2D data gets `z = 0`),
//!   any numeric type, cast to `f32`;
//! - color: `cluster` / `label` / `category` (integers map straight onto the
//!   palette, strings get palette slots in first-seen order, negative ids such
//!   as HDBSCAN's `-1` noise render grey);
//! - size: `token_count` / `tokens` / `weight` (token counts are log-scaled);
//! - anomaly (`flags = 2`): truthy `is_error` / `is_anomaly` / `error`, plus the
//!   top 0.5 % of token counts (runaway token usage);
//! - chunk ID: `chunk_id` / `id` / `doc_id` / `node_id` / `uuid` (int or string),
//!   used to link RAG retrieval logs to points (row index if absent).
//!
//! Positions are re-centred and uniformly rescaled into a fixed extent so any
//! projection (UMAP, t-SNE, PCA, raw coordinates) frames well in the camera.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float32Type, Float64Type, Int64Type, Schema};
use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::reader::ChunkReader;

use crate::dataset::{ANOMALY_COLOR, ANOMALY_SIZE, ChunkIds, CoordTransform, LoadedData, NODE_ALPHA, NORMAL_SIZE, PALETTE};
use crate::gpu_types::{FLAG_ANOMALY, GpuNode};
use crate::ingest::format_bytes;
use crate::range_reader::{IoStats, RangeReader, RangeSource};
use crate::ui::format_thousands;

/// Rows decoded per Arrow batch: large batches amortise per-batch overhead.
const BATCH_SIZE: usize = 64 * 1024;
/// Loaded point clouds are rescaled so their largest half-extent equals this.
pub const TARGET_HALF_EXTENT: f32 = 60.0;
/// Token counts above this quantile are flagged as anomalies.
const TOKEN_OUTLIER_QUANTILE: f64 = 0.995;
/// Below this many rows a quantile is meaningless, so no token outliers are flagged.
const MIN_ROWS_FOR_OUTLIERS: usize = 200;
/// Node count at which points keep full [`NODE_ALPHA`]; denser clouds fade
/// so additive blending doesn't burn cluster cores to white.
const ALPHA_REFERENCE_COUNT: f32 = 100_000.0;
const MIN_ALPHA_SCALE: f32 = 0.15;
/// Color for rows whose category is null or negative (noise).
const NOISE_COLOR: [f32; 3] = [0.42, 0.45, 0.55];

const X_NAMES: &[&str] = &["x", "pos_x", "umap_x", "tsne_x", "pca_x", "coord_x"];
const Y_NAMES: &[&str] = &["y", "pos_y", "umap_y", "tsne_y", "pca_y", "coord_y"];
const Z_NAMES: &[&str] = &["z", "pos_z", "umap_z", "tsne_z", "pca_z", "coord_z"];
const LABEL_NAMES: &[&str] = &["cluster", "cluster_id", "label", "category", "topic"];
const SIZE_NAMES: &[&str] = &["token_count", "tokens", "weight"];
const ERROR_NAMES: &[&str] = &["is_error", "is_anomaly", "error", "anomaly"];
const ID_NAMES: &[&str] = &["chunk_id", "id", "doc_id", "node_id", "uuid"];

/// Nodes plus a description of what was read.
#[derive(Debug, Clone)]
pub struct ParquetDataset {
    pub nodes: Vec<GpuNode>,
    /// Chunk IDs aligned with `nodes` (for linking retrieval logs).
    pub ids: ChunkIds,
    /// Raw-coordinate -> render-space mapping applied to `nodes`.
    pub transform: CoordTransform,
    pub report: LoadReport,
}

impl ParquetDataset {
    pub fn into_loaded(self) -> LoadedData {
        LoadedData {
            nodes: self.nodes,
            ids: self.ids,
            transform: self.transform,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadReport {
    /// Rows in the file.
    pub total_rows: usize,
    /// Rows dropped because a coordinate was null / NaN / infinite.
    pub skipped_rows: usize,
    /// Columns actually decoded (everything else was pruned).
    pub columns_read: Vec<String>,
    pub columns_in_file: usize,
    /// Input had no `z` column.
    pub is_2d: bool,
    pub anomalies: usize,
    /// Distinct string categories (integer ids are mapped directly and not counted).
    pub categories: Option<usize>,
    /// Bytes actually fetched, when loaded through a [`RangeReader`].
    pub io: Option<IoStats>,
}

impl LoadReport {
    pub fn loaded_rows(&self) -> usize {
        self.total_rows - self.skipped_rows
    }

    pub fn summary(&self) -> String {
        let mut s = format!(
            "{} rows | read {}/{} cols: {}",
            format_thousands(self.loaded_rows() as u64),
            self.columns_read.len(),
            self.columns_in_file,
            self.columns_read.join(", "),
        );
        if self.is_2d {
            s.push_str(" | 2D (z = 0)");
        }
        if let Some(n) = self.categories {
            s.push_str(&format!(" | {n} categories"));
        }
        s.push_str(&format!(" | {} anomalies", format_thousands(self.anomalies as u64)));
        if self.skipped_rows > 0 {
            s.push_str(&format!(" | {} rows skipped (null coords)", format_thousands(self.skipped_rows as u64)));
        }
        if let Some(io) = self.io {
            s.push_str(&format!(
                " | I/O {} of {} in {} reads",
                format_bytes(io.bytes_read),
                format_bytes(io.file_len),
                io.requests
            ));
        }
        s
    }
}

/// Parse an in-memory Parquet file into GPU nodes.
///
/// This is the platform-neutral entry point: desktop bytes from
/// `std::fs::read` and browser bytes from a dropped file's `Uint8Array` go
/// through exactly the same code. Prefer [`load_parquet`] with an owned
/// [`Bytes`] (or a `File`) to avoid the copy and to get the [`LoadReport`].
pub fn parse_parquet_bytes(data: &[u8]) -> Result<Vec<GpuNode>> {
    Ok(load_parquet(Bytes::copy_from_slice(data))?.nodes)
}

/// Desktop: read straight from disk so pruned columns are never loaded.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_parquet_file(path: &std::path::Path) -> Result<ParquetDataset> {
    let file = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    load_parquet(file)
}

/// Load through on-demand range reads: only the footer and the projected
/// column chunks are fetched from `source`. The report includes [`IoStats`].
pub fn load_parquet_ranged<S: RangeSource>(source: S) -> Result<ParquetDataset> {
    let reader = RangeReader::new(source);
    let mut dataset = load_parquet(reader.clone())?;
    dataset.report.io = Some(reader.stats());
    Ok(dataset)
}

/// Decode `reader` (a `File`, `Bytes`, ...) into nodes, reading only the
/// detected coordinate / label / size / error columns.
pub fn load_parquet<R: ChunkReader + 'static>(reader: R) -> Result<ParquetDataset> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(reader).context("not a valid Parquet file")?;
    let schema = builder.schema().clone();
    let roles = ColumnRoles::detect(&schema)?;

    // Column pruning: arrow top-level field i == parquet root column i.
    let mask = ProjectionMask::roots(builder.parquet_schema(), roles.indices());
    let total_rows = usize::try_from(builder.metadata().file_metadata().num_rows()).unwrap_or(0);
    let batches = builder
        .with_projection(mask)
        .with_batch_size(BATCH_SIZE)
        .build()
        .context("failed to build Parquet reader")?;

    let mut nodes = Vec::with_capacity(total_rows);
    // Without an ID column, IDs are original file row numbers (they differ from
    // node indices once null-coordinate rows are skipped).
    let mut ids = match &roles.id {
        None => ChunkIds::Int(Vec::with_capacity(total_rows)),
        Some(c) if is_integer_column(schema.field(c.index).data_type()) => ChunkIds::Int(Vec::with_capacity(total_rows)),
        Some(_) => ChunkIds::new_str(),
    };
    let mut labels = Labeler::default();
    let mut skipped_rows = 0;
    let mut row_offset = 0;
    for batch in batches {
        let batch = batch.map_err(|err| {
            let msg = err.to_string();
            if msg.contains("Disabled feature at compile time") {
                anyhow::anyhow!(
                    "{msg}. This build can't decode that compression codec: rebuild the web package with \
                     `--features web-zstd` (see README) or re-export the file with snappy / gzip / lz4."
                )
            } else {
                anyhow::Error::new(err).context("failed to decode Parquet row group")
            }
        })?;
        skipped_rows += decode_batch(&batch, &roles, &mut labels, &mut nodes, &mut ids, row_offset)?;
        row_offset += batch.num_rows();
    }
    if nodes.is_empty() {
        bail!("file contains no rows with valid x/y coordinates");
    }

    if roles.id.is_none() && skipped_rows == 0 {
        ids = ChunkIds::RowIndex;
    }
    let transform = normalize_positions(&mut nodes);
    let token_like = roles.size.as_ref().is_some_and(|c| c.name.to_ascii_lowercase().contains("token"));
    apply_sizes(&mut nodes, roles.size.is_some(), token_like);
    let anomalies = finalize_flags_and_colors(&mut nodes);

    Ok(ParquetDataset {
        report: LoadReport {
            total_rows: nodes.len() + skipped_rows,
            skipped_rows,
            columns_read: roles.names(),
            columns_in_file: schema.fields().len(),
            is_2d: roles.z.is_none(),
            anomalies,
            categories: labels.distinct_strings(),
            io: None,
        },
        nodes,
        ids,
        transform,
    })
}

// ---------------------------------------------------------------------------
// Column detection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Column {
    index: usize,
    name: String,
}

#[derive(Debug)]
struct ColumnRoles {
    x: Column,
    y: Column,
    z: Option<Column>,
    label: Option<Column>,
    size: Option<Column>,
    error: Option<Column>,
    id: Option<Column>,
}

fn is_string(dt: &DataType) -> bool {
    matches!(dt, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
}

fn is_label_type(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, value) => value.is_integer() || is_string(value),
        dt => dt.is_integer() || is_string(dt),
    }
}

fn is_integer_column(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, value) => value.is_integer(),
        dt => dt.is_integer(),
    }
}

fn is_error_type(dt: &DataType) -> bool {
    matches!(dt, DataType::Boolean) || dt.is_numeric() || is_string(dt)
}

fn find_column(schema: &Schema, candidates: &[&str], accept: fn(&DataType) -> bool) -> Option<Column> {
    candidates.iter().find_map(|candidate| {
        schema.fields().iter().enumerate().find_map(|(index, field)| {
            (field.name().eq_ignore_ascii_case(candidate) && accept(field.data_type())).then(|| Column {
                index,
                name: field.name().clone(),
            })
        })
    })
}

impl ColumnRoles {
    fn detect(schema: &Schema) -> Result<Self> {
        let numeric = |dt: &DataType| dt.is_numeric();
        let (Some(x), Some(y)) = (find_column(schema, X_NAMES, numeric), find_column(schema, Y_NAMES, numeric)) else {
            let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            let has_embedding = schema
                .fields()
                .iter()
                .any(|f| matches!(f.data_type(), DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..)));
            let hint = if has_embedding {
                " The file has vector (list) columns; project them to 2D/3D first (UMAP / t-SNE / PCA) and store x, y[, z]."
            } else {
                ""
            };
            bail!("no numeric x/y coordinate columns found. Columns: [{}].{hint}", names.join(", "));
        };
        Ok(Self {
            x,
            y,
            z: find_column(schema, Z_NAMES, numeric),
            label: find_column(schema, LABEL_NAMES, is_label_type),
            size: find_column(schema, SIZE_NAMES, numeric),
            error: find_column(schema, ERROR_NAMES, is_error_type),
            id: find_column(schema, ID_NAMES, is_label_type),
        })
    }

    fn all(&self) -> impl Iterator<Item = &Column> {
        [
            Some(&self.x),
            Some(&self.y),
            self.z.as_ref(),
            self.label.as_ref(),
            self.size.as_ref(),
            self.error.as_ref(),
            self.id.as_ref(),
        ]
            .into_iter()
            .flatten()
    }

    fn indices(&self) -> Vec<usize> {
        self.all().map(|c| c.index).collect()
    }

    fn names(&self) -> Vec<String> {
        self.all().map(|c| c.name.clone()).collect()
    }
}

// ---------------------------------------------------------------------------
// Batch decoding
// ---------------------------------------------------------------------------

fn column<'a>(batch: &'a RecordBatch, col: &Column) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(&col.name)
        .with_context(|| format!("column {} missing from projected batch", col.name))
}

/// Cast any numeric column to `f32` (a no-op clone for `Float32`).
fn to_f32(array: &ArrayRef) -> Result<ArrayRef> {
    Ok(cast(array, &DataType::Float32)?)
}

/// Assigns stable palette slots to category values.
#[derive(Default)]
struct Labeler {
    strings: HashMap<String, usize>,
}

impl Labeler {
    /// Palette slot for a category; `None` = noise / missing.
    fn slot_for_int(value: i64) -> Option<usize> {
        (value >= 0).then(|| (value as u64 % PALETTE.len() as u64) as usize)
    }

    fn slot_for_str(&mut self, value: &str) -> usize {
        let next = self.strings.len();
        *self.strings.entry(value.to_owned()).or_insert(next) % PALETTE.len()
    }

    fn distinct_strings(&self) -> Option<usize> {
        (!self.strings.is_empty()).then_some(self.strings.len())
    }
}

/// Per-row truthiness of an error column (bool, non-zero number, or non-empty
/// string other than "false"/"0"/"no"/...).
fn error_mask(array: &ArrayRef) -> Result<Vec<bool>> {
    let dt = array.data_type();
    if matches!(dt, DataType::Boolean) {
        let a = array.as_boolean();
        return Ok((0..a.len()).map(|i| a.is_valid(i) && a.value(i)).collect());
    }
    if dt.is_numeric() {
        let casted = cast(array, &DataType::Float64)?;
        let a = casted.as_primitive::<Float64Type>();
        return Ok((0..a.len()).map(|i| a.is_valid(i) && a.value(i) != 0.0).collect());
    }
    let casted = cast(array, &DataType::Utf8)?;
    let a = casted.as_string::<i32>();
    Ok((0..a.len())
        .map(|i| {
            a.is_valid(i) && {
                let v = a.value(i).trim();
                !v.is_empty() && !["false", "0", "no", "none", "null", "ok"].iter().any(|f| v.eq_ignore_ascii_case(f))
            }
        })
        .collect())
}

/// Append one batch to `nodes`. Returns the number of skipped rows.
///
/// After this pass `size` holds the raw size-column value (NaN if absent) and
/// `flags` holds explicit errors; [`apply_sizes`] / [`finalize_flags_and_colors`]
/// finish the mapping once global statistics are known.
fn decode_batch(
    batch: &RecordBatch,
    roles: &ColumnRoles,
    labels: &mut Labeler,
    nodes: &mut Vec<GpuNode>,
    ids: &mut ChunkIds,
    row_offset: usize,
) -> Result<usize> {
    let xs = to_f32(column(batch, &roles.x)?)?;
    let ys = to_f32(column(batch, &roles.y)?)?;
    let zs = roles.z.as_ref().map(|c| column(batch, c).and_then(to_f32)).transpose()?;
    let (xs, ys) = (xs.as_primitive::<Float32Type>(), ys.as_primitive::<Float32Type>());
    let zs = zs.as_ref().map(|z| z.as_primitive::<Float32Type>());

    let label_array = match &roles.label {
        Some(c) => {
            let raw = column(batch, c)?;
            let value_type = match raw.data_type() {
                DataType::Dictionary(_, value) => value.as_ref(),
                dt => dt,
            };
            let target = if value_type.is_integer() { DataType::Int64 } else { DataType::Utf8 };
            Some(cast(raw, &target)?)
        }
        None => None,
    };
    let sizes = roles.size.as_ref().map(|c| column(batch, c).and_then(|a| Ok(cast(a, &DataType::Float64)?))).transpose()?;
    let sizes = sizes.as_ref().map(|s| s.as_primitive::<Float64Type>());
    let errors = roles.error.as_ref().map(|c| column(batch, c).and_then(error_mask)).transpose()?;
    let id_array = match (&roles.id, &*ids) {
        (Some(c), ChunkIds::Int(_)) => Some(cast(column(batch, c)?, &DataType::Int64)?),
        (Some(c), ChunkIds::Str { .. }) => Some(cast(column(batch, c)?, &DataType::Utf8)?),
        _ => None,
    };

    let mut skipped = 0;
    for i in 0..batch.num_rows() {
        let z_valid = zs.is_none_or(|z| z.is_valid(i));
        if !(xs.is_valid(i) && ys.is_valid(i) && z_valid) {
            skipped += 1;
            continue;
        }
        let position = [xs.value(i), ys.value(i), zs.map_or(0.0, |z| z.value(i))];
        if !position.iter().all(|v| v.is_finite()) {
            skipped += 1;
            continue;
        }

        let color = match &label_array {
            None => PALETTE[0],
            Some(a) if a.is_null(i) => NOISE_COLOR,
            Some(a) => match a.data_type() {
                DataType::Int64 => Labeler::slot_for_int(a.as_primitive::<Int64Type>().value(i)).map_or(NOISE_COLOR, |s| PALETTE[s]),
                _ => PALETTE[labels.slot_for_str(a.as_string::<i32>().value(i))],
            },
        };
        let size = match sizes {
            Some(s) if s.is_valid(i) => s.value(i) as f32,
            _ => f32::NAN,
        };
        let is_error = errors.as_ref().is_some_and(|e| e[i]);
        if id_array.is_none()
            && let ChunkIds::Int(v) = ids
        {
            v.push((row_offset + i) as i64);
        }
        if let Some(a) = &id_array {
            match ids {
                ChunkIds::Int(v) => {
                    let a = a.as_primitive::<Int64Type>();
                    // Null IDs can't be linked; use a value no log will reference.
                    v.push(if a.is_valid(i) { a.value(i) } else { i64::MIN });
                }
                ChunkIds::Str { .. } => {
                    let a = a.as_string::<i32>();
                    ids.push_str(if a.is_valid(i) { a.value(i) } else { "" });
                }
                ChunkIds::RowIndex => {}
            }
        }

        nodes.push(GpuNode {
            position,
            size,
            color: [color[0], color[1], color[2], NODE_ALPHA],
            velocity: [0.0; 3],
            flags: if is_error { FLAG_ANOMALY } else { 0 },
        });
    }
    Ok(skipped)
}

// ---------------------------------------------------------------------------
// Post-processing
// ---------------------------------------------------------------------------

/// Center the cloud and scale it uniformly (aspect preserved) into
/// [`TARGET_HALF_EXTENT`]. Returns the applied transform.
fn normalize_positions(nodes: &mut [GpuNode]) -> CoordTransform {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for n in nodes.iter() {
        for a in 0..3 {
            min[a] = min[a].min(n.position[a]);
            max[a] = max[a].max(n.position[a]);
        }
    }
    let center: [f32; 3] = std::array::from_fn(|a| (min[a] + max[a]) * 0.5);
    let half_extent = (0..3).map(|a| (max[a] - min[a]) * 0.5).fold(0.0f32, f32::max);
    let scale = if half_extent > f32::EPSILON { TARGET_HALF_EXTENT / half_extent } else { 1.0 };
    let transform = CoordTransform { center, scale };
    for n in nodes.iter_mut() {
        n.position = transform.apply(n.position);
    }
    transform
}

/// Map raw size values (stored in `size`) to billboard radii, and flag the top
/// token consumers as anomalies.
fn apply_sizes(nodes: &mut [GpuNode], has_size_column: bool, token_like: bool) {
    if !has_size_column {
        nodes.iter_mut().for_each(|n| n.size = NORMAL_SIZE);
        return;
    }
    let transform = |v: f32| if token_like { v.max(0.0).ln_1p() } else { v };
    let mut values: Vec<f32> = nodes.iter().map(|n| n.size).filter(|v| v.is_finite()).map(transform).collect();
    let (lo, hi) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let range = hi - lo;

    let outlier_threshold = (token_like && values.len() >= MIN_ROWS_FOR_OUTLIERS).then(|| {
        let k = ((values.len() - 1) as f64 * TOKEN_OUTLIER_QUANTILE) as usize;
        *values.select_nth_unstable_by(k, f32::total_cmp).1
    });

    for n in nodes.iter_mut() {
        if !n.size.is_finite() {
            n.size = NORMAL_SIZE;
            continue;
        }
        let t = transform(n.size);
        if outlier_threshold.is_some_and(|threshold| t > threshold) {
            n.flags |= FLAG_ANOMALY;
        }
        let norm = if range > f32::EPSILON { (t - lo) / range } else { 0.5 };
        n.size = NORMAL_SIZE * (0.6 + 1.8 * norm);
    }
}

/// Give anomalies their highlight color/size and fade normal points by
/// density. Returns the anomaly count.
fn finalize_flags_and_colors(nodes: &mut [GpuNode]) -> usize {
    let alpha = NODE_ALPHA * (ALPHA_REFERENCE_COUNT / nodes.len() as f32).sqrt().clamp(MIN_ALPHA_SCALE, 1.0);
    let mut anomalies = 0;
    for n in nodes.iter_mut() {
        if n.is_anomaly() {
            n.color = ANOMALY_COLOR;
            n.size = n.size.max(ANOMALY_SIZE);
            anomalies += 1;
        } else {
            n.color[3] = alpha;
        }
    }
    anomalies
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::Field;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, GzipLevel};
    use parquet::file::properties::WriterProperties;

    use super::*;

    fn write_parquet(columns: Vec<(&str, ArrayRef)>, compression: Compression) -> Vec<u8> {
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let props = WriterProperties::builder().set_compression(compression).build();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        buf
    }

    fn embeddings(rows: usize, dims: i32) -> ArrayRef {
        let values = Float32Array::from_iter_values((0..rows * dims as usize).map(|i| i as f32));
        let field = Arc::new(Field::new("item", DataType::Float32, false));
        Arc::new(FixedSizeListArray::try_new(field, dims, Arc::new(values), None).unwrap())
    }

    #[test]
    fn maps_columns_and_prunes_embeddings() {
        let rows = 1_000;
        let f = |k: f32| -> ArrayRef { Arc::new(Float32Array::from_iter_values((0..rows).map(|i| i as f32 * k))) };
        let data = write_parquet(
            vec![
                ("id", Arc::new(Int64Array::from_iter_values(0..rows as i64))),
                ("text", Arc::new(StringArray::from_iter_values((0..rows).map(|i| format!("chunk {i} lorem ipsum"))))),
                ("embedding", embeddings(rows, 1536)),
                ("X", f(1.0)),
                ("y", f(2.0)),
                ("z", f(-1.0)),
                ("label", Arc::new(StringArray::from_iter_values((0..rows).map(|i| ["rag", "tool", "plan"][i % 3])))),
                ("token_count", Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|i| 100 + i)))),
                ("is_error", Arc::new(BooleanArray::from_iter((0..rows).map(|i| Some(i == 7))))),
            ],
            Compression::SNAPPY,
        );

        let ds = load_parquet(Bytes::from(data)).unwrap();
        let r = &ds.report;
        assert_eq!(ds.nodes.len(), rows);
        assert_eq!(r.columns_read, ["X", "y", "z", "label", "token_count", "is_error", "id"]);
        assert_eq!(ds.ids, ChunkIds::Int((0..rows as i64).collect()));
        // Raw (999, 1998, -999) maps through the returned transform to the stored position.
        assert_eq!(ds.transform.apply([999.0, 1998.0, -999.0]), ds.nodes[999].position);
        assert_eq!(r.columns_in_file, 9);
        assert_eq!(r.categories, Some(3));
        assert!(!r.is_2d);

        // Rescaled into the target extent (largest axis spans exactly +-TARGET).
        let max_abs = ds.nodes.iter().flat_map(|n| n.position).fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((max_abs - TARGET_HALF_EXTENT).abs() < 1e-3, "{max_abs}");

        // Explicit error + top 0.5 % token counts are anomalies.
        assert!(ds.nodes[7].is_anomaly());
        assert_eq!(ds.nodes[7].color, ANOMALY_COLOR);
        assert!(ds.nodes[rows - 1].is_anomaly());
        assert!(!ds.nodes[0].is_anomaly());
        assert_eq!(r.anomalies, ds.nodes.iter().filter(|n| n.is_anomaly()).count());
        assert!((5..=7).contains(&r.anomalies), "{}", r.anomalies);

        // Distinct string labels get distinct palette colors; bigger token count -> bigger point.
        assert_ne!(ds.nodes[0].color, ds.nodes[1].color);
        assert_eq!(ds.nodes[0].color, ds.nodes[3].color);
        assert!(ds.nodes[900].size > ds.nodes[1].size);
    }

    #[test]
    fn ranged_load_matches_and_skips_pruned_columns() {
        let rows = 2_000;
        let data = Bytes::from(write_parquet(
            vec![
                ("embedding", embeddings(rows, 1536)),
                ("x", Arc::new(Float32Array::from_iter_values((0..rows).map(|i| i as f32)))),
                ("y", Arc::new(Float32Array::from_iter_values((0..rows).map(|i| (i % 7) as f32)))),
                ("cluster", Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|i| i % 5)))),
            ],
            Compression::SNAPPY,
        ));

        let ranged = load_parquet_ranged(crate::range_reader::MemorySource(data.clone())).unwrap();
        let in_memory = load_parquet(data.clone()).unwrap();
        assert_eq!(ranged.nodes, in_memory.nodes);

        // ~12 MB file, but only the footer + three small columns are fetched.
        let io = ranged.report.io.unwrap();
        assert_eq!(io.file_len, data.len() as u64);
        assert!(io.bytes_read * 20 < io.file_len, "{io:?}");
        assert!(ranged.report.summary().contains("I/O"));
    }

    #[test]
    fn handles_2d_f64_int_clusters_nulls_and_noise() {
        let data = write_parquet(
            vec![
                ("x", Arc::new(Float64Array::from(vec![Some(0.0), Some(10.0), None, Some(f64::NAN), Some(5.0)]))),
                ("y", Arc::new(Float64Array::from(vec![0.0, 20.0, 1.0, 1.0, 10.0]))),
                ("cluster", Arc::new(Int64Array::from(vec![Some(0), Some(9), Some(2), Some(3), Some(-1)]))),
            ],
            Compression::UNCOMPRESSED,
        );
        let ds = load_parquet(Bytes::from(data)).unwrap();
        assert_eq!(ds.report.total_rows, 5);
        assert_eq!(ds.report.skipped_rows, 2);
        // Original row numbers of the kept rows.
        assert_eq!(ds.ids, ChunkIds::Int(vec![0, 1, 4]));
        assert!(ds.report.is_2d);
        assert!(ds.nodes.iter().all(|n| n.position[2] == 0.0 && n.size == NORMAL_SIZE));
        // Integer ids wrap onto the palette; negative ids are noise.
        assert_eq!(&ds.nodes[0].color[..3], &PALETTE[0]);
        assert_eq!(&ds.nodes[1].color[..3], &PALETTE[9 % PALETTE.len()]);
        assert_eq!(&ds.nodes[2].color[..3], &NOISE_COLOR);
    }

    #[test]
    fn reports_missing_coordinates_with_hint() {
        let data = write_parquet(vec![("embedding", embeddings(4, 8))], Compression::UNCOMPRESSED);
        let err = parse_parquet_bytes(&data).unwrap_err().to_string();
        assert!(err.contains("no numeric x/y") && err.contains("embedding") && err.contains("UMAP"), "{err}");
        assert!(parse_parquet_bytes(b"definitely not parquet").is_err());
    }

    #[test]
    fn decodes_every_enabled_codec() {
        let mut codecs = vec![Compression::SNAPPY, Compression::GZIP(GzipLevel::default()), Compression::LZ4_RAW];
        if cfg!(any(not(target_arch = "wasm32"), feature = "web-zstd")) {
            codecs.push(Compression::ZSTD(Default::default()));
        }
        for codec in codecs {
            let data = write_parquet(
                vec![
                    ("x", Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0]))),
                    ("y", Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0]))),
                ],
                codec,
            );
            assert_eq!(parse_parquet_bytes(&data).unwrap().len(), 3, "{codec:?}");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reads_from_file_on_desktop() {
        let data = write_parquet(
            vec![
                ("x", Arc::new(Float32Array::from(vec![0.0, 1.0]))),
                ("y", Arc::new(Float32Array::from(vec![0.0, 1.0]))),
                ("is_error", Arc::new(StringArray::from(vec![Some("timeout"), Some("false")]))),
            ],
            Compression::SNAPPY,
        );
        let path = std::env::temp_dir().join(format!("vector-lens-test-{}.parquet", std::process::id()));
        std::fs::write(&path, data).unwrap();
        let ds = load_parquet_file(&path);
        std::fs::remove_file(&path).unwrap();
        let ds = ds.unwrap();
        assert!(ds.nodes[0].is_anomaly() && !ds.nodes[1].is_anomaly());
    }

    /// `cargo test --release -- --ignored --nocapture`
    #[test]
    #[ignore = "performance benchmark; run in release mode"]
    fn bench_one_million_rows() {
        let rows = 1_000_000;
        let mut rng = crate::dataset::Rng::new(1);
        let mut floats = |scale: f32| -> ArrayRef { Arc::new(Float32Array::from_iter_values((0..rows).map(|_| rng.gaussian() * scale))) };
        let (x, y, z) = (floats(10.0), floats(10.0), floats(10.0));
        let data = write_parquet(
            vec![
                ("x", x),
                ("y", y),
                ("z", z),
                ("cluster", Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|i| i % 12)))),
                ("token_count", Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|i| (i * 7919) % 50_000)))),
                ("is_error", Arc::new(BooleanArray::from_iter((0..rows).map(|i| Some(i % 997 == 0))))),
                ("text", Arc::new(StringArray::from_iter_values((0..rows).map(|i| format!("document chunk number {i} with some text"))))),
                ("embedding", embeddings(rows, 32)),
            ],
            Compression::SNAPPY,
        );
        println!("file size: {:.1} MB", data.len() as f64 / 1e6);
        let bytes = Bytes::from(data);
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let ds = load_parquet(bytes.clone()).unwrap();
            println!("parsed {} rows in {:?}: {}", ds.nodes.len(), t0.elapsed(), ds.report.summary());
        }
    }
}
