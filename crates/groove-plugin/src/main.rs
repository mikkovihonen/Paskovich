//! Standalone executable entry point (`cargo truce run`).

use groove_plugin::Plugin;

fn main() {
    truce_standalone::run::<Plugin>();
}
