//! Command line of the routed mixture-of-experts layer; see `moe_routed_layer/cli.rs`.

#[path = "moe_routed_layer/cli.rs"]
mod cli;

fn main() {
    cli::entry(std::env::args_os());
}
