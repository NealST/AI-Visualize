//! Run the desktop Parquet loader on files without opening a window:
//! `cargo run --release --example inspect_parquet -- data.parquet [more.parquet ...]`

fn main() {
    let paths: Vec<_> = std::env::args_os().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: inspect_parquet <file.parquet>...");
        std::process::exit(2);
    }
    for path in paths {
        let path = std::path::Path::new(&path);
        let t0 = std::time::Instant::now();
        match vector_lens::parquet_loader::load_parquet_file(path) {
            Ok(ds) => println!("{}: {} | {:?}", path.display(), ds.report.summary(), t0.elapsed()),
            Err(err) => println!("{}: ERROR {err:#}", path.display()),
        }
    }
}
