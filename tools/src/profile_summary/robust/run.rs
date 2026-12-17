//! Two independent changes on the same input, answer and scheduling grid.
use super::{super::frozen, hex, summarize};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{fmt::Write, fs};

pub(super) const SEEDS: [u32; 2] = [167, 731];

struct Study {
    labels: [&'static str; 2],
    revisions: [&'static str; 2],
    changes: &'static [u8],
    recordings: &'static [(&'static str, &'static str)],
}

const RANKS: Study = Study {
    labels: ["Full sort", "shared ranks"],
    revisions: [
        "a982d77f8b84d32cff9ed5d82cba3b78d6cf9b23",
        "7a7c13b214dbd37dfd5d824adc4fddea79413498",
    ],
    changes: b"Cargo.lock\nsrc/preprocessing.rs\nsrc/preprocessing/scaling.rs\n\
        src/preprocessing/scaling/checkpoint.rs\nsrc/preprocessing/scaling/robust.rs\n",
    recordings: &[
        (
            "robust-linux",
            "ec5c48519355e90729702bfe7b120a4ab248288e5e46cfa4baf85abe8cd975d4",
        ),
        (
            "robust-macos",
            "d5f19550cf36c37db14605e981f65dc01c1196bd8bb1a1932886fb30934791b9",
        ),
        (
            "robust-m5",
            "4e55ca3f652df6307431bfb7ced0e072d99f096726884524c03394c852a12ec3",
        ),
    ],
};

const PACKED: Study = Study {
    labels: ["Two query passes", "one packed row pass"],
    revisions: [
        "e2f907ec2054f7bb0e4e9424337a0598d7abb014",
        "fca8e4d8a2000c4526520469cc53f39a13b62070",
    ],
    changes: b"src/preprocessing/scaling/robust.rs\n",
    recordings: &[
        (
            "robust-packed-linux",
            "65af919f541f1a7d4614feae09e0d6325726bd7b8cb692fbd332a2a90f624139",
        ),
        (
            "robust-packed-macos",
            "fbefe455a7b51e415a6d312e119484cdb7b3f962f06857d59f12391253da7b39",
        ),
        (
            "robust-packed-m5",
            "941ecaae8d596b9d6a2c342a5caf9c15dd9aee5d65361a1b55317db877629969",
        ),
    ],
};

impl Study {
    fn heading(&self) -> String {
        let [a, b] = self.labels;
        let [before, after] = self.revisions;
        format!("{a} `{before}` → {b} `{after}`\n\n")
    }

    fn replay(&self) -> Result<String> {
        let mut text = self.heading();
        for &(prefix, digest) in self.recordings {
            text.push_str(&frozen::archive(prefix, SEEDS, digest, summarize)?);
        }
        Ok(text)
    }
}

pub fn run(output: &str, packed: bool) -> Result<()> {
    let study = if packed { &PACKED } else { &RANKS };
    let logs = frozen::record(output, "robust", study.revisions, study.changes, SEEDS)?;
    let summary = frozen::pair(
        "robust",
        logs.files.each_ref().map(Vec::as_slice),
        SEEDS,
        Some(logs.hashes.each_ref().map(String::as_str)),
        summarize,
    )?;
    println!("{}{summary}", study.heading());
    Ok(())
}

pub fn archive() -> Result<String> {
    let mut results = RANKS.replay()?;
    results.push_str("## Earlier local comparisons\n\n");
    let root = crate::root()?.join("docs/profiles");
    let mut hash = Sha256::new();
    for (name, revisions) in [
        ("separate-167", "a982d77f → fae7122b"),
        ("partition-167", "a982d77f → daab855c"),
        ("copy-731", "daab855c → 7a7c13b2"),
    ] {
        let bytes = fs::read(root.join(format!("robust-{name}.json")))?;
        hash.update(&bytes);
        let text = summarize(&serde_json::from_slice(&bytes)?)?;
        writeln!(results, "## robust-{name}.json · {revisions}\n\n{text}")?;
    }
    ensure!(
        hex(hash) == "8c562e796101e79902e964acd1d1f0d63e5186a35f460dbedb56c51a5aaaf04f",
        "changed RobustScaler pilots"
    );
    results.push_str(&PACKED.replay()?);
    for (prefix, revision, digest) in [
        (
            "robust-reserve-m5",
            "20d85cd5",
            "c29c649b61b5c8eecd0b06b5b9edfa66456ef13044842e61061b569c4320f963",
        ),
        (
            "robust-first-m5",
            "fde30bdd",
            "ced472aa40895823e23bfbce4d83e74dcd78e900b78902f3a4541bf2f3758407",
        ),
    ] {
        writeln!(results, "Rejected fit buffer: `e2f907ec` → `{revision}`\n")?;
        results.push_str(&frozen::archive(prefix, SEEDS, digest, summarize)?);
    }
    Ok(results)
}
