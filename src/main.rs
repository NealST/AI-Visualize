//! Native desktop launcher. All logic lives in the library (`src/lib.rs`) so the
//! same code also compiles to WebAssembly via `wasm-pack`.

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    if let Err(err) = vector_lens::run_native() {
        eprintln!("VectorLens exited with error: {err}");
        std::process::exit(1);
    }
}
