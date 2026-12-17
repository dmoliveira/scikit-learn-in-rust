//! Five-engine binding studies use five rotations, their reverses and a separate RSS pass.
//! Keep the actual process order when comparing a new run with its archive.
use super::{fingerprint::hex, ratios, sha256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Deserializer, de};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

mod timing;
pub(super) use timing::{Comparison, Table, Worker};

pub(super) type Orders = [[String; 5]; 10];

pub(super) fn pinned(path: &Path, digest: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        hex(Sha256::new().chain_update(&bytes)) == digest,
        "changed archive: {}",
        path.display()
    );
    Ok(bytes)
}

// The runner writes object members in execution order. Reading via
// serde_json::Value would sort the keys and silently fold duplicates.
pub(super) struct Recorded<T>(pub Vec<(String, T)>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Recorded<T> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Entries<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> de::Visitor<'de> for Entries<T> {
            type Value = Recorded<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map in measurement order")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Recorded(entries))
            }
        }
        input.deserialize_map(Entries(std::marker::PhantomData))
    }
}

#[derive(Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Pool {
    internal_api: String,
    num_threads: usize,
    version: Option<String>,
    architecture: Option<String>,
}

// Source files can appear in any order, but a repeated path would let
// a second digest silently replace the first one in a BTreeMap.
pub(super) fn sources<'de, D: Deserializer<'de>>(
    input: D,
) -> Result<BTreeMap<String, String>, D::Error> {
    let Recorded(entries) = Recorded::<String>::deserialize(input)?;
    let mut files = BTreeMap::new();
    for (name, digest) in entries {
        if files.insert(name, digest).is_some() {
            return Err(de::Error::custom("duplicate source path"));
        }
    }
    Ok(files)
}

#[derive(Deserialize)]
pub(super) struct Report<T> {
    pub revision: String,
    #[serde(deserialize_with = "sources")]
    pub files: BTreeMap<String, String>,
    threads: usize,
    pub pools: Vec<Pool>,
    pub platform: String,
    python: String,
    numpy: String,
    scipy: String,
    sklearn: String,
    pub results: T,
}

impl<T> Report<T> {
    pub fn check_environment(&self, archive: &Self, before: &Value, after: &Value) -> Result<()> {
        ensure!(
            self.revision == archive.revision && self.files == archive.files,
            "different study revisions or sources"
        );
        ensure!(
            self.python.starts_with("3.12.")
                && self.numpy == archive.numpy
                && self.scipy == archive.scipy
                && self.sklearn == archive.sklearn,
            "different reference environment"
        );
        ensure!(
            self.threads == 1
                && !self.pools.is_empty()
                && self.pools.iter().all(|p| p.num_threads == 1),
            "expected one thread per pool"
        );
        ensure!(
            before != after
                && [before, after].into_iter().all(|id| {
                    sha256(id).is_ok_and(|s| !s.bytes().any(|b| b.is_ascii_uppercase()))
                }),
            "expected distinct extension SHA-256 digests"
        );
        Ok(())
    }
}

pub(super) fn rotations(orders: &Orders, pinned: &Orders, engines: [&str; 5]) -> Result<()> {
    ratios::check_orders(orders, engines, true)?;
    ensure!(orders == pinned, "different seed-42 schedule");
    // Each forward round is a distinct rotation of the first one.
    // With the reversals this places each engine twice in each slot.
    let mut first = orders[0].clone();
    for _ in engines {
        ensure!(
            orders.iter().step_by(2).any(|order| *order == first),
            "incomplete set of launch rotations"
        );
        first.rotate_left(1);
    }
    Ok(())
}
