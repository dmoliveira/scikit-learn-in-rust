//! Compare the optional independent log one record at a time. A rehashed
//! log still has to match the forecasts, features, clocks and subgroup flags.
use super::answers::{Answer, object};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

pub(super) struct Log {
    file: BufReader<File>,
    line: Vec<u8>,
    hash: Sha256,
    answered: usize,
}

#[derive(Serialize)]
pub(super) struct Checked {
    pub answered: usize,
    pub sha256: String,
}

impl Log {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| path.display().to_string())?;
        Ok(Self {
            file: BufReader::new(file),
            line: Vec::new(),
            hash: Sha256::new(),
            answered: 0,
        })
    }

    pub fn check(&mut self, answer: &Answer) -> Result<()> {
        self.line.clear();
        let bytes = self
            .file
            .by_ref()
            .take(4097)
            .read_until(b'\n', &mut self.line)?;
        ensure!(
            (1..=4096).contains(&bytes),
            "missing or oversized answer at {}",
            answer.issued_ms
        );
        let mut parser = serde_json::Deserializer::from_slice(&self.line);
        let saved: Answer = object(&mut parser)
            .with_context(|| format!("invalid answer at line {}", self.answered + 1))?;
        parser.end().context("trailing data after answer")?;
        ensure!(
            &saved == answer,
            "different answer at line {} (issue {})",
            self.answered + 1,
            answer.issued_ms
        );
        self.hash.update(&self.line);
        self.answered += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Checked> {
        ensure!(self.file.fill_buf()?.is_empty(), "unexpected extra answer");
        let sha256 = self
            .hash
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok(Checked {
            answered: self.answered,
            sha256,
        })
    }
}
