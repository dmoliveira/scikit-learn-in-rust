//! The two MNIST datasets use the same big-endian, unsigned-byte IDX format.
use crate::cache::Dataset;
use anyhow::{Result, ensure};
use flate2::read::MultiGzDecoder;
use sklearn_rust::{Matrix, Vector};
use std::io::Read;

pub const PIXELS: usize = 28 * 28;

fn word(input: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_be_bytes(bytes))
}

pub fn decode(
    mut images: impl Read,
    mut labels: impl Read,
    rows: usize,
    take: usize,
) -> Result<(Matrix, Vector)> {
    ensure!(
        take > 0 && take <= rows && rows <= 60_000,
        "invalid image prefix"
    );
    ensure!(
        word(&mut images)? == 2051 && word(&mut labels)? == 2049,
        "expected unsigned-byte IDX images and labels"
    );
    ensure!(
        word(&mut images)? as usize == rows && word(&mut labels)? as usize == rows,
        "incorrect IDX image or label count"
    );
    ensure!(
        word(&mut images)? == 28 && word(&mut images)? == 28,
        "expected 28 × 28 images"
    );
    // Allocate from the known split size, never a dimension from the archive.
    // Check skipped rows and both stream endings before expanding any pixels.
    let mut classes = vec![0; rows];
    labels.read_exact(&mut classes)?;
    ensure!(labels.read(&mut [0])? == 0, "extra IDX labels");
    ensure!(classes.iter().all(|&c| c < 10), "invalid IDX class");
    let mut pixels = vec![0; rows * PIXELS];
    images.read_exact(&mut pixels)?;
    ensure!(images.read(&mut [0])? == 0, "extra IDX pixels");
    let x = pixels[..take * PIXELS].iter().map(|&v| f64::from(v) / 255.);
    Ok((
        Matrix::from_shape_vec((take, PIXELS), x.collect())?,
        Vector::from_iter(classes[..take].iter().copied().map(f64::from)),
    ))
}

/// Read a prefix after the coordinator has verified all four cached files.
pub fn load(source: &Dataset, training: bool, take: usize) -> Result<(Matrix, Vector)> {
    let (start, rows) = if training { (0, 60_000) } else { (2, 10_000) };
    let open = |i| source.open(i).map(MultiGzDecoder::new);
    decode(open(start)?, open(start + 1)?, rows, take)
}
