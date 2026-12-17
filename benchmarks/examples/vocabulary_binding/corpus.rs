//! The same training and held-out notes for the fit and dense query studies.
use anyhow::Result;
use pyo3::{prelude::*, types::PyList};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};

pub const SEED: u64 = 552;
pub const TRAIN: usize = 32_768;
pub const QUERY: usize = 8_193;
pub const TERMS: usize = 8;

pub fn documents<'py>(
    py: Python<'py>,
    width: usize,
    train: bool,
    digest: &mut Sha256,
) -> Result<Bound<'py, PyList>> {
    let mut rng = StdRng::seed_from_u64(SEED + u64::from(!train));
    let letter = |i: usize| char::from(b'a' + (i % 26) as u8);
    let terms = (0..width)
        .map(|i| format!("word{}{}{}", letter(i / 676), letter(i / 26), letter(i)))
        .collect::<Vec<_>>();
    let data = PyList::empty(py);
    let mut seen = 0;
    let mut doc = String::new();
    for i in 0..if train { TRAIN } else { QUERY } {
        doc.clear();
        if i % 17 != 0 {
            // Cover every training column even at the largest width.
            let j = if train && seen < width {
                seen
            } else {
                rng.random_range(0..width)
            };
            seen += 1;
            doc.push_str(&terms[j]);
            doc.push(' ');
            doc.push_str(&terms[j]);
            for k in 2..TERMS {
                doc.push(' ');
                if !train && k == TERMS - 1 && i % 3 == 0 {
                    doc.push_str("unknown");
                } else {
                    doc.push_str(&terms[rng.random_range(0..width)]);
                }
            }
        }
        digest.update((doc.len() as u64).to_le_bytes());
        digest.update(doc.as_bytes());
        data.append(&doc)?;
    }
    Ok(data)
}
