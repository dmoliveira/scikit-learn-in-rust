#[path = "src/source.rs"]
mod source;

use std::{env, fs, io, path::Path};

fn main() -> io::Result<()> {
    println!("cargo::rerun-if-changed=Cargo.toml");
    println!("cargo::rerun-if-changed=src");
    let out = env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR");
    fs::write(
        Path::new(&out).join("source.sha256"),
        source::digest(Path::new("."))?,
    )
}
