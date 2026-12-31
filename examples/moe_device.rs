//! `moe_routed_layer` and `moe_granite` as one static library for the iOS app host.
//!
//! `scripts/apple_device_host.swift` owns the application loop and calls
//! `rustnn_example_main` on its own thread. The first launch argument selects the example
//! (`layer` or `granite`), the rest are that example's command line. Input paths are relative
//! to the app bundle and `--json` to the app's caches. See
//! `docs/user-guide/moe-on-apple-devices.md`.

// Both examples are complete on their own, so each includes the modules they share.
#![allow(clippy::duplicate_mod)]

#[path = "moe_granite/cli.rs"]
mod granite;
#[path = "moe_routed_layer/cli.rs"]
mod layer;

#[unsafe(no_mangle)]
pub extern "C" fn rustnn_example_main() {
    let mut arguments = std::env::args_os();
    let program = arguments.next().unwrap_or_default();
    let example = arguments.next().unwrap_or_default();
    let command_line = std::iter::once(program).chain(arguments);
    match example.to_str() {
        Some("layer") => layer::entry(command_line),
        Some("granite") => granite::entry(command_line),
        _ => eprintln!("the first argument must be `layer` or `granite`, not {example:?}"),
    }
}
