//! On-demand byte-range access for Parquet files that are too big (or too
//! remote) to load into memory.
//!
//! [`RangeReader`] adapts any [`RangeSource`] ("give me bytes `start..start+len`")
//! to parquet's synchronous [`ChunkReader`], so it plugs straight into
//! [`crate::parquet_loader::load_parquet`]. Parquet then only requests the
//! footer and the column chunks of the projected columns: a multi-GB file with
//! raw embedding / text columns costs a few MB of I/O and memory.
//!
//! Browser sources (synchronous APIs, so they must run inside a Web Worker):
//! - [`web::BlobSource`]: a dropped `File` via `Blob.slice()` + `FileReaderSync`;
//! - [`web::HttpSource`]: a URL via synchronous XHR with `Range` headers.

use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::{Buf, Bytes};
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, Length};

/// Read-ahead used for page headers (whose length is unknown up front). Page
/// data usually follows its header, so small pages are served from this
/// window without another request; large pages cost one exact-size read.
pub const HEADER_WINDOW: usize = 16 * 1024;

/// Random-access byte source (local blob, HTTP server, in-memory buffer, ...).
pub trait RangeSource: Send + Sync + 'static {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Return exactly `len` bytes starting at `start`.
    fn read_range(&self, start: u64, len: usize) -> io::Result<Bytes>;
}

/// I/O performed by a [`RangeReader`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoStats {
    pub file_len: u64,
    pub bytes_read: u64,
    pub requests: u64,
}

struct Inner<S> {
    source: S,
    /// Most recent fetch; consecutive header/page reads often hit it.
    cache: Mutex<Option<(u64, Bytes)>>,
    bytes_read: AtomicU64,
    requests: AtomicU64,
}

impl<S: RangeSource> Inner<S> {
    fn fetch(&self, start: u64, len: usize) -> io::Result<Bytes> {
        let end = start
            .checked_add(len as u64)
            .filter(|&end| end <= self.source.len())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("range {start}+{len} exceeds file length {}", self.source.len()),
                )
            })?;

        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        // Reuse the cached window: fully (no I/O) or as a prefix, fetching only
        // the uncached tail (a page body usually starts inside its header's window).
        let mut prefix = Bytes::new();
        if let Some((cached_start, cached)) = cache.as_ref() {
            let cached_end = cached_start + cached.len() as u64;
            if start >= *cached_start && start < cached_end {
                let offset = (start - cached_start) as usize;
                if end <= cached_end {
                    return Ok(cached.slice(offset..offset + len));
                }
                prefix = cached.slice(offset..);
            }
        }

        let fetch_start = start + prefix.len() as u64;
        let fetch_len = len - prefix.len();
        let tail = self.source.read_range(fetch_start, fetch_len)?;
        if tail.len() != fetch_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short read at {fetch_start}: wanted {fetch_len} bytes, got {}", tail.len()),
            ));
        }
        self.bytes_read.fetch_add(fetch_len as u64, Ordering::Relaxed);
        self.requests.fetch_add(1, Ordering::Relaxed);
        let bytes = if prefix.is_empty() {
            tail
        } else {
            let mut joined = Vec::with_capacity(len);
            joined.extend_from_slice(&prefix);
            joined.extend_from_slice(&tail);
            Bytes::from(joined)
        };
        *cache = Some((start, bytes.clone()));
        Ok(bytes)
    }
}

/// [`ChunkReader`] over a [`RangeSource`]. Cheap to clone (shared state), so
/// keep a clone to query [`RangeReader::stats`] after handing one to parquet.
pub struct RangeReader<S> {
    inner: Arc<Inner<S>>,
}

impl<S> Clone for RangeReader<S> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<S: RangeSource> RangeReader<S> {
    pub fn new(source: S) -> Self {
        Self {
            inner: Arc::new(Inner {
                source,
                cache: Mutex::new(None),
                bytes_read: AtomicU64::new(0),
                requests: AtomicU64::new(0),
            }),
        }
    }

    pub fn stats(&self) -> IoStats {
        IoStats {
            file_len: self.inner.source.len(),
            bytes_read: self.inner.bytes_read.load(Ordering::Relaxed),
            requests: self.inner.requests.load(Ordering::Relaxed),
        }
    }
}

impl<S: RangeSource> Length for RangeReader<S> {
    fn len(&self) -> u64 {
        self.inner.source.len()
    }
}

impl<S: RangeSource> ChunkReader for RangeReader<S> {
    type T = WindowedRead<S>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(WindowedRead {
            inner: self.inner.clone(),
            pos: start,
            buf: Bytes::new(),
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        self.inner
            .fetch(start, length)
            .map_err(|e| ParquetError::External(Box::new(e)))
    }
}

/// Sequential reader returned by [`ChunkReader::get_read`]: fetches windows of
/// at least [`HEADER_WINDOW`] bytes (or the caller's buffer size) on demand.
pub struct WindowedRead<S> {
    inner: Arc<Inner<S>>,
    pos: u64,
    buf: Bytes,
}

impl<S: RangeSource> Read for WindowedRead<S> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.buf.is_empty() {
            let remaining = self.inner.source.len().saturating_sub(self.pos);
            if remaining == 0 || out.is_empty() {
                return Ok(0);
            }
            let want = (out.len().max(HEADER_WINDOW) as u64).min(remaining) as usize;
            self.buf = self.inner.fetch(self.pos, want)?;
            self.pos += want as u64;
        }
        let n = out.len().min(self.buf.len());
        out[..n].copy_from_slice(&self.buf[..n]);
        self.buf.advance(n);
        Ok(n)
    }
}

/// In-memory source; useful for tests and for embedders that already hold bytes.
pub struct MemorySource(pub Bytes);

impl RangeSource for MemorySource {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_range(&self, start: u64, len: usize) -> io::Result<Bytes> {
        let start = start as usize;
        Ok(self.0.slice(start..start + len))
    }
}

#[cfg(target_arch = "wasm32")]
pub mod web {
    //! Browser range sources. Both use synchronous browser APIs that are only
    //! available (or only sensible) inside a Web Worker.

    use std::io;

    use bytes::Bytes;
    use js_sys::{ArrayBuffer, Uint8Array};
    use wasm_bindgen::{JsCast, JsValue};
    use web_sys::{Blob, FileReaderSync, XmlHttpRequest, XmlHttpRequestResponseType};

    use super::RangeSource;

    fn js_err(context: &str, err: JsValue) -> io::Error {
        let msg = err
            .dyn_ref::<js_sys::Error>()
            .map(|e| String::from(e.message()))
            .unwrap_or_else(|| format!("{err:?}"));
        io::Error::other(format!("{context}: {msg}"))
    }

    fn array_buffer_to_bytes(value: JsValue) -> io::Result<Bytes> {
        let buffer: ArrayBuffer = value
            .dyn_into()
            .map_err(|v| js_err("expected an ArrayBuffer", v))?;
        Ok(Bytes::from(Uint8Array::new(&buffer).to_vec()))
    }

    /// A `File` / `Blob`, read slice by slice. Slicing is lazy, so only the
    /// requested ranges are ever read from disk.
    pub struct BlobSource {
        blob: Blob,
        reader: FileReaderSync,
        len: u64,
    }

    // SAFETY: without the `atomics` target feature, wasm32 is single-threaded:
    // the JS handles can never actually be shared across threads.
    #[cfg(not(target_feature = "atomics"))]
    unsafe impl Send for BlobSource {}
    #[cfg(not(target_feature = "atomics"))]
    unsafe impl Sync for BlobSource {}

    impl BlobSource {
        /// Must be called inside a Web Worker (`FileReaderSync` is worker-only).
        pub fn new(blob: Blob) -> io::Result<Self> {
            let reader = FileReaderSync::new()
                .map_err(|e| js_err("FileReaderSync unavailable (are we in a Web Worker?)", e))?;
            let len = blob.size() as u64;
            Ok(Self { blob, reader, len })
        }
    }

    impl RangeSource for BlobSource {
        fn len(&self) -> u64 {
            self.len
        }

        fn read_range(&self, start: u64, len: usize) -> io::Result<Bytes> {
            let slice = self
                .blob
                .slice_with_f64_and_f64(start as f64, (start + len as u64) as f64)
                .map_err(|e| js_err("Blob.slice failed", e))?;
            let buffer = self
                .reader
                .read_as_array_buffer(&slice)
                .map_err(|e| js_err("FileReaderSync.readAsArrayBuffer failed", e))?;
            array_buffer_to_bytes(buffer.into())
        }
    }

    /// A remote file fetched with HTTP `Range` requests (synchronous XHR,
    /// which browsers only allow with binary responses inside workers).
    /// Cross-origin servers must allow CORS for `GET`/`HEAD` and the `Range` header.
    pub struct HttpSource {
        url: String,
        len: u64,
    }

    // SAFETY: see `BlobSource`; this holds only a String, but is kept wasm-only.
    #[cfg(not(target_feature = "atomics"))]
    unsafe impl Send for HttpSource {}
    #[cfg(not(target_feature = "atomics"))]
    unsafe impl Sync for HttpSource {}

    fn sync_request(method: &str, url: &str, range: Option<(u64, u64)>) -> io::Result<XmlHttpRequest> {
        let xhr = XmlHttpRequest::new().map_err(|e| js_err("XMLHttpRequest unavailable", e))?;
        xhr.open_with_async(method, url, false)
            .map_err(|e| js_err("XHR open failed", e))?;
        if let Some((start, end_inclusive)) = range {
            xhr.set_request_header("Range", &format!("bytes={start}-{end_inclusive}"))
                .map_err(|e| js_err("cannot set Range header", e))?;
            xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
        }
        xhr.send().map_err(|e| js_err(&format!("{method} {url} failed"), e))?;
        Ok(xhr)
    }

    impl HttpSource {
        /// Probe the file size with a `HEAD` request.
        pub fn new(url: &str) -> io::Result<Self> {
            let xhr = sync_request("HEAD", url, None)?;
            let status = xhr.status().unwrap_or(0);
            if !(200..300).contains(&status) {
                return Err(io::Error::other(format!("HEAD {url} returned HTTP {status}")));
            }
            let len = xhr
                .get_response_header("Content-Length")
                .ok()
                .flatten()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .ok_or_else(|| io::Error::other(format!("{url}: server did not report Content-Length")))?;
            Ok(Self { url: url.to_owned(), len })
        }
    }

    impl RangeSource for HttpSource {
        fn len(&self) -> u64 {
            self.len
        }

        fn read_range(&self, start: u64, len: usize) -> io::Result<Bytes> {
            if len == 0 {
                return Ok(Bytes::new());
            }
            let xhr = sync_request("GET", &self.url, Some((start, start + len as u64 - 1)))?;
            match xhr.status().unwrap_or(0) {
                206 => array_buffer_to_bytes(xhr.response().map_err(|e| js_err("no response body", e))?),
                200 => Err(io::Error::other(format!(
                    "{}: server ignored the Range header (HTTP 200); range requests are required",
                    self.url
                ))),
                status => Err(io::Error::other(format!("GET {} (range) returned HTTP {status}", self.url))),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_reads_and_cache_match_source() {
        let data = Bytes::from((0..100_000u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let reader = RangeReader::new(MemorySource(data.clone()));

        let mut out = vec![0u8; 300];
        reader.get_read(1_000).unwrap().read_exact(&mut out).unwrap();
        assert_eq!(out, data[1_000..1_300]);
        assert_eq!(reader.stats().requests, 1);

        // Inside the header window just fetched: served from cache, no new request.
        assert_eq!(reader.get_bytes(1_300, 4_000).unwrap(), data.slice(1_300..5_300));
        assert_eq!(reader.stats().requests, 1);

        // Overlapping the cached window: only the uncached tail is fetched.
        let window_end = 1_000 + HEADER_WINDOW;
        assert_eq!(reader.get_bytes(10_000, 20_000).unwrap(), data.slice(10_000..30_000));
        assert_eq!(reader.stats().bytes_read, (30_000 - 1_000) as u64);

        // Large read elsewhere: one exact-size request.
        assert_eq!(reader.get_bytes(50_000, 40_000).unwrap(), data.slice(50_000..90_000));
        assert_eq!(
            reader.stats(),
            IoStats { file_len: 100_000, bytes_read: (HEADER_WINDOW + (30_000 - window_end) + 40_000) as u64, requests: 3 }
        );

        // Window is clipped at EOF; reading past the end is an error.
        let mut tail = Vec::new();
        reader.get_read(99_990).unwrap().read_to_end(&mut tail).unwrap();
        assert_eq!(tail, data[99_990..]);
        assert!(reader.get_bytes(99_999, 2).is_err());
    }
}
