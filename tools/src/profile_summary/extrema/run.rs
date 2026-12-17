//! Export immutable source trees without switching the caller's checkout.
//! Every revision uses the same example, paired runner and clock.
use super::{super::frozen, render};
use anyhow::Result;

const SEEDS: [u32; 2] = [497, 167];
const AFFINE: &str = "baa874659231b50f3d2f73e828dd5df1c4c547899d2adb43bed79b80887ccb2d";

pub(super) struct Study {
    pub label: &'static str,
    pub revisions: [&'static str; 2],
    pub scalers: [&'static str; 2],
    changes: &'static [u8],
}

pub(super) const LAYOUT: Study = Study {
    label: "MinMaxScaler layouts",
    revisions: [
        "7947be428c621926291adf25a0a84bc769539bfe",
        "c1db66d764d7c43c3a1217ee80d71d83ed93a7cd",
    ],
    scalers: [
        "b9f7f8bf8d26c69fd8b88818aa4853a73a8982c1cf10048bc29f7baeccf9cc7b",
        AFFINE,
    ],
    changes: b"src/preprocessing/scaling.rs\nsrc/preprocessing/scaling/checkpoint.rs\n",
};

pub(super) const PACKED: Study = Study {
    label: "MinMaxScaler packed row clipping",
    revisions: [
        "b0720b1afdc14a4b7d343fdb69a41fa6c3595946",
        "9f7941d9a504f4d069e253b6c836d46f716265f7",
    ],
    scalers: [
        AFFINE,
        "ca42283c77d1e356366e289ee98eb6fc77f5564606f92d0dc6d05eb288ecc90b",
    ],
    changes: b"src/preprocessing/scaling.rs\n",
};

const RECORDINGS: &[(&Study, &str, &str)] = &[
    (
        &LAYOUT,
        "linux",
        "3180438dc9796db0f2fd40100409a2dd5db638f5b34cf7896d58b61ec617f2d6",
    ),
    (
        &LAYOUT,
        "macos",
        "79d1c1703d4357addf5f9453e100d2132c6a130d168dcea14fb0501fb43bd478",
    ),
    (
        &LAYOUT,
        "m5",
        "d5a935dcc65920cac0f173cc837501138f2cc658df0c4f9676d63a79641aadc4",
    ),
    (
        &PACKED,
        "packed-linux",
        "3adefb018c344d83b44f99f64d0ae95cb04e8d17e310bb1389b0da852c0cbdd8",
    ),
    (
        &PACKED,
        "packed-macos",
        "73daf2b5713e5cb79c16b6e89aa5707ef756a641ad059a7870695b75f93d596b",
    ),
    (
        &PACKED,
        "packed-m5",
        "dabacfeb8f9dd0e421e03b958ab5dc23535dcfa3bca73f4ab2fe72e9bf4e5bb8",
    ),
];

pub fn archive() -> Result<String> {
    let mut results = String::new();
    for &(study, host, digest) in RECORDINGS {
        results.push_str(&frozen::archive(
            &format!("extrema-{host}"),
            SEEDS,
            digest,
            |r| render(r, study),
        )?);
    }
    Ok(results)
}

pub fn run(output: &str, packed: bool) -> Result<()> {
    let study = if packed { &PACKED } else { &LAYOUT };
    let recordings = frozen::record(output, "extrema", study.revisions, study.changes, SEEDS)?;
    println!(
        "{}",
        frozen::pair(
            "extrema",
            recordings.files.each_ref().map(Vec::as_slice),
            SEEDS,
            Some(recordings.hashes.each_ref().map(String::as_str)),
            |r| render(r, study),
        )?
    );
    Ok(())
}
