//! `scan_benchmark` as a static library for the iOS app host.
//!
//! `scripts/apple_device_host.swift` owns the application loop and calls `rustnn_example_main`
//! on its own thread; `scripts/apple_device_app.py` builds, signs and runs the app. Arguments
//! are those of the command line, and `--receipt` is a file name in the app's caches.

#[path = "scan_benchmark.rs"]
mod benchmark;

#[unsafe(no_mangle)]
pub extern "C" fn rustnn_example_main() {
    if let Err(error) = benchmark::entry() {
        eprintln!("{error}");
    }
}
