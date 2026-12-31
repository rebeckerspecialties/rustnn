//! Command line of the GraniteMoe checkpoint example; see `moe_granite/cli.rs`.

#[path = "moe_granite/cli.rs"]
mod cli;

fn main() {
    cli::entry(std::env::args_os());
}
