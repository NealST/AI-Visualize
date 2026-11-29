// VectorLens parsing worker.
//
// Loads the same wasm package as the page (its start hook detects that there
// is no window and skips the renderer) and parses Parquet off the main thread
// with on-demand range reads, so the 3D view keeps rendering at full frame rate
// and files larger than memory only cost the bytes of the columns we need.
import init, { parse_parquet_file, parse_parquet_url } from "./pkg/vector_lens.js";

const ready = init();

self.onmessage = async ({ data }) => {
  const { id, file, url } = data;
  try {
    await ready;
    const parsed = url ? parse_parquet_url(url) : parse_parquet_file(file);
    const nodes = parsed.take_nodes();
    const ids = parsed.take_ids();
    const reply = { id, ok: true, nodes, ids, transform: parsed.transform, summary: parsed.summary, fileSize: parsed.file_size };
    parsed.free();
    // Transfer the buffers instead of copying them.
    self.postMessage(reply, [nodes.buffer, ids.buffer]);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message ?? err) });
  }
};
