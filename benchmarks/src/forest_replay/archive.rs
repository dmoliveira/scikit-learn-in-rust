//! Only the two published numeric snapshots. Verify the compressed bytes
//! before opening a ZIP; this is deliberately not a general NumPy reader.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sklearn_bench::builds::{hash_values, hex};
use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
};
use zip::ZipArchive;

pub(super) const TREES: usize = 16;
const TRAIN: usize = 10_000;
pub(super) const TEST: usize = 2_000;
const SPLIT: &str = "03a6691f634a770f47993d178195fff4a109fac4c954045f9c89398869b8288f";
const RUNNER: &str = "05bb337b8ec10a6f3cda6f627359ea9f7790ce16dd128ea20caaa470821120e0";
// Folder, raw arrays, then the report (including seeds without snapshots).
const CAPTURES: [(&str, &str, &str); 2] = [
    (
        "linux",
        "8422c11c16645f039368dd362c379d71feb51400f9cef6a6327b2151de4b663b",
        "54fb4d51a6882eda05e946d811976a1d8cc2ee76ab18b7f16c7cee788d0ef567",
    ),
    (
        "apple",
        "4b074e0874cc4398796d2e76e538f554a63aea5f91d428058fa77c363dcd2cac",
        "992741f14842eb972c21b76733bfd6d604861a70abaeead0166c4d79c0a18561",
    ),
];

fn verified(path: &Path, sha: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| path.display().to_string())?
        .take(1 << 20)
        .read_to_end(&mut bytes)?;
    ensure!(
        hex(Sha256::new().chain_update(&bytes)) == sha,
        "wrong SHA-256: {}",
        path.display()
    );
    Ok(bytes)
}

pub(super) type Row = [f64; 8];
pub(super) struct Housing {
    pub x: Vec<Row>,
    pub y: Vec<f64>,
    pub q: Vec<Row>,
    pub truth: Vec<f64>,
}

impl Housing {
    pub fn load(root: &Path) -> Result<Self> {
        let bytes = verified(&root.join("x86_64/forest.f64le"), SPLIT)?;
        let (raw, tail) = bytes.as_chunks::<8>();
        ensure!(tail.is_empty());
        let values: Vec<_> = raw.iter().copied().map(f64::from_le_bytes).collect();
        ensure!(values.len() == 9 * (TRAIN + TEST) && values.iter().all(|x| x.is_finite()));
        // The reference casts features, but never thresholds or targets.
        let features = |slice: &[f64]| {
            slice
                .as_chunks::<8>()
                .0
                .iter()
                .map(|r| r.map(|x| x as f32 as f64))
                .collect()
        };
        let (train, test) = values.split_at(9 * TRAIN);
        Ok(Self {
            x: features(&train[..8 * TRAIN]),
            y: train[8 * TRAIN..].to_vec(),
            q: features(&test[..8 * TEST]),
            truth: test[8 * TEST..].to_vec(),
        })
    }
}

#[derive(Deserialize)]
pub(super) struct Trial {
    seed: usize,
    draws_sha256: String,
    pub structure_sha256: String,
    pub predictions_sha256: String,
    pub rmse: f64,
}

#[derive(Deserialize)]
struct Section {
    targets_sha256: String,
    max_change: f64,
    trials: [Trial; 8],
}

#[derive(Deserialize)]
struct Summary {
    revision: String,
    split_sha256: String,
    runner_sha256: String,
    sklearn: String,
    numpy: String,
    scipy: String,
    original: Section,
    rounded: Section,
}

impl Summary {
    fn check(&self, y: &[f64]) -> Result<()> {
        ensure!(
            self.revision == "e41f274ba22eb0dfd6501d7f0470b5288bd50f20"
                && self.split_sha256 == SPLIT
                && self.runner_sha256 == RUNNER
                && self.sklearn == "1.10.0"
                && self.numpy == "2.3.5"
                && self.scipy == "1.18.1",
            "wrong trace version or inputs"
        );
        let rounded = y.iter().map(|&v| v as f32 as f64);
        ensure!(
            self.original.targets_sha256 == hash_values(y.iter().copied())
                && self.rounded.targets_sha256 == hash_values(rounded.clone())
                && self.original.max_change == 0.
                && self.rounded.max_change
                    == rounded
                        .zip(y)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f64::max),
            "wrong training targets"
        );
        for section in [&self.original, &self.rounded] {
            for (i, trial) in section.trials.iter().enumerate() {
                ensure!(
                    trial.seed == 42 + i && trial.rmse >= 0.,
                    "invalid seed or error"
                );
                for sha in [
                    &trial.draws_sha256,
                    &trial.structure_sha256,
                    &trial.predictions_sha256,
                ] {
                    ensure!(
                        sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                        "invalid fingerprint"
                    );
                }
            }
        }
        Ok(())
    }
}

pub(super) struct Node {
    pub split: Option<(usize, f64)>,
    pub children: [usize; 2],
    pub value: f64,
}

pub(super) struct Capture {
    pub trees: Vec<Vec<Node>>,
    pub counts: Vec<Vec<u32>>,
    pub original: [Trial; 8],
    pub rounded: [Trial; 8],
}

struct Arrays(ZipArchive<Cursor<Vec<u8>>>);

impl Arrays {
    /// Both files use little-endian, C-order NPY v1 arrays. Require the
    /// actual header to describe precisely the bytes read for this field.
    fn field<T, const N: usize>(
        &mut self,
        name: &str,
        dtype: &str,
        parse: fn([u8; N]) -> T,
        hash: Option<&mut Sha256>,
    ) -> Result<Vec<T>> {
        let mut bytes = Vec::new();
        self.0
            .by_name(&format!("{name}.npy"))?
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() >= 10 && bytes.starts_with(b"\x93NUMPY\x01\x00"));
        let offset = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let data = bytes.get(offset..).context("truncated array")?;
        let (values, tail) = data.as_chunks::<N>();
        let shape = if name == "draws" {
            ensure!(values.len() == TREES * TRAIN);
            format!("({TREES}, {TRAIN})")
        } else {
            ensure!((1..=2047).contains(&values.len()));
            format!("({},)", values.len())
        };
        let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
        ensure!(
            tail.is_empty() && std::str::from_utf8(&bytes[10..offset])?.trim_end() == header,
            "unexpected array layout: {name}"
        );
        if let Some(hash) = hash {
            hash.update(data);
        }
        Ok(values.iter().copied().map(parse).collect())
    }

    fn tree(&mut self, i: usize, hash: &mut Sha256) -> Result<Vec<Node>> {
        let f = self.field(
            &format!("{i}_feature"),
            "<i4",
            i32::from_le_bytes,
            Some(hash),
        )?;
        let t = self.field(
            &format!("{i}_threshold"),
            "<f8",
            f64::from_le_bytes,
            Some(hash),
        )?;
        let l = self.field(
            &format!("{i}_children_left"),
            "<i4",
            i32::from_le_bytes,
            Some(hash),
        )?;
        let r = self.field(
            &format!("{i}_children_right"),
            "<i4",
            i32::from_le_bytes,
            Some(hash),
        )?;
        let v = self.field(&format!("{i}_value"), "<f8", f64::from_le_bytes, None)?;
        ensure!(
            [t.len(), l.len(), r.len(), v.len()]
                .into_iter()
                .all(|n| n == f.len())
        );
        (0..f.len())
            .map(|j| {
                ensure!(t[j].is_finite() && v[j].is_finite());
                let split = if f[j] == -2 {
                    ensure!(l[j] == -1 && r[j] == -1);
                    None
                } else {
                    ensure!((0..8).contains(&f[j]) && l[j] > 0 && r[j] > 0);
                    Some((f[j] as usize, t[j]))
                };
                Ok(Node {
                    split,
                    children: [l[j] as usize, r[j] as usize],
                    value: v[j],
                })
            })
            .collect()
    }
}

fn load(folder: &Path, sha: &str, report: &str, y: &[f64]) -> Result<Capture> {
    let summary: Summary =
        serde_json::from_slice(&verified(&folder.join("summary.json"), report)?)?;
    summary.check(y)?;
    let bytes = verified(&folder.join("seed42.npz"), sha)?;
    let mut arrays = Arrays(ZipArchive::new(Cursor::new(bytes))?);
    let first = &summary.original.trials[0];
    let mut hash = Sha256::new();
    let draws = arrays.field("draws", "<u4", u32::from_le_bytes, Some(&mut hash))?;
    ensure!(hex(hash) == first.draws_sha256, "wrong bootstrap samples");
    let mut counts = Vec::new();
    for draw in draws.as_chunks::<TRAIN>().0 {
        let mut weight = vec![0; TRAIN];
        for &row in draw {
            *weight
                .get_mut(row as usize)
                .context("invalid sample index")? += 1;
        }
        counts.push(weight);
    }
    let mut hash = Sha256::new();
    let trees = (0..TREES)
        .map(|i| arrays.tree(i, &mut hash))
        .collect::<Result<_>>()?;
    ensure!(hex(hash) == first.structure_sha256, "wrong tree structure");
    Ok(Capture {
        trees,
        counts,
        original: summary.original.trials,
        rounded: summary.rounded.trials,
    })
}

pub(super) fn captures(root: &Path, y: &[f64]) -> Result<[Capture; 2]> {
    let [linux, apple] = CAPTURES
        .map(|(folder, sha, report)| load(&root.join(folder), sha, report, y).context(folder));
    let pair = [linux?, apple?];
    for host in &pair {
        for section in [&host.original, &host.rounded] {
            for (a, b) in section.iter().zip(&pair[0].original) {
                ensure!(
                    a.draws_sha256 == b.draws_sha256,
                    "different draws for seed {}",
                    a.seed
                );
            }
        }
    }
    Ok(pair)
}
