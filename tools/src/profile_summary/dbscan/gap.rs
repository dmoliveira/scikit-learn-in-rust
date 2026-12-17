//! The follow-up has different revisions, a fourth control and a decision
//! requiring two specific hosts. Never pool them or substitute a later run.
use super::{Pool, Report, graph, hex, show_repeats};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fmt::Write, fs, path::Path};

pub(super) const REVISION: &str = "9808ff5e4c8989f3743152e0ace7c6cc726ee723";
const BASELINE: &str = "e3d55e0aea668782f3a76e1b47048d9f916f6948";
const ARCHIVES: &str = "docs/research/dbscan-9808ff5e";

struct Host {
    arch: &'static str,
    target: &'static str,
    report: &'static str,
    libraries: &'static str,
    compiler: &'static str,
}

const LINUX: Host = Host {
    arch: "x86_64",
    target: "x86_64-unknown-linux-gnu",
    report: "9064d6cf02b4fcd17d59ba3546c3b43d04855649c42fa966a1caad440881d652",
    libraries: "a8bf6122a5b240c7fdcfa2b38a5b1b843dc934cdcd2b6d240fd5c25f69247fd3",
    compiler: "fe42589528a60ccc76afa988855ba06100ffea2da4b0ca92661d100f42268b1d",
};

const MACOS: Host = Host {
    arch: "arm64",
    target: "aarch64-apple-darwin",
    report: "6f83a96c377e6118e217f04b0dd858012dde6c53fd2dd39c31e896a612dcd7a2",
    libraries: "869042bb69c5fdc6beba2a7aa2d3e98c150f3126400b8c8bb45a65889c3f09da",
    compiler: "560a443562bbd60f8588d0bb45d84b3285d5220af16662132598475837c88c1d",
};

impl Host {
    fn load(&self, dir: &Path, original: &Report) -> Result<Report> {
        let read = |file: &str, digest: &str| -> Result<Vec<u8>> {
            let path = dir.join(self.arch).join(file);
            let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                hex(Sha256::new().chain_update(&bytes)) == digest,
                "changed archive: {}",
                path.display()
            );
            Ok(bytes)
        };
        let report: Report = serde_json::from_slice(&read("dbscan.json", self.report)?)?;
        let pools: Vec<Pool> = serde_json::from_slice(&read("libraries.json", self.libraries)?)?;
        let compiler = String::from_utf8(read("toolchain.txt", self.compiler)?)?;
        let run = &report.results;
        ensure!(
            report.revision == REVISION
                && run.baseline.revision == BASELINE
                && run.baseline.density_sha256 == original.files["src/cluster/density.rs"]
                && run.orders == original.results.orders,
            "expected the earlier filter and the original launch schedule"
        );
        let target = format!("host: {}", self.target);
        ensure!(
            report.platform.contains(self.arch)
                && pools == report.pools
                && compiler.lines().next() == Some(&run.rustc)
                && compiler.lines().any(|line| line == target),
            "inconsistent {} host, library pools or compiler",
            self.arch
        );
        Ok(report)
    }
}

fn screening() -> Result<String> {
    let mut text = String::from(
        "### Candidate pairs before measuring distances\n\n\
         | Layout | Projection | Zero-only | Strict gap | Edges lost if equality allowed | Core flags changed |\n\
         |---|---:|---:|---:|---:|---:|\n",
    );
    for (layout, graph) in graph::layouts(true) {
        let [projection, zero, strict, unsafe_cut]: &[graph::Screen; 4] = &graph.screens;
        ensure!(
            [projection, zero, strict]
                .iter()
                .all(|s| s.lost == 0 && s.changed == 0),
            "{layout}: a legal cut changed the graph"
        );
        if layout == "chain" {
            ensure!(
                (unsafe_cut.lost, unsafe_cut.changed) == (2, 1),
                "missing unit-gap counterexample"
            );
        }
        writeln!(
            text,
            "| {layout} | {} | {} | {} | {} | {} |",
            projection.pairs, zero.pairs, strict.pairs, unsafe_cut.lost, unsafe_cut.changed
        )?;
    }
    Ok(text)
}

fn decision(linux: f64, macos: f64) -> &'static str {
    if linux > 1. && macos > 1. {
        "pass"
    } else {
        "stop"
    }
}

pub(super) fn show(original: &Report, paths: &[&str]) -> Result<()> {
    let dir = Path::new(ARCHIVES);
    let linux = LINUX.load(dir, original)?;
    let candidates = screening()?;
    if !paths.is_empty() {
        println!("{candidates}");
        return show_repeats(&linux, paths);
    }
    let macos = MACOS.load(dir, original)?;
    // Both measured hosts must match the same revision and source manifest.
    let x86 = linux.summary(&linux)?;
    let arm = macos.summary(&linux)?;
    println!(
        "{}\n## Linux · x86-64\n\n{}\n## macOS · arm64\n\n{}\n\
         Boundary CSR: both lower bounds must exceed 1. Linux {:.4}, macOS {:.4} — **{}**.",
        candidates,
        x86.text,
        arm.text,
        x86.boundary_lower,
        arm.boundary_lower,
        decision(x86.boundary_lower, arm.boundary_lower)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures() -> Result<(Report, Report, Report)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let original = super::super::parse_archive(&fs::read(root.join(super::super::ARCHIVE))?)?;
        let dir = root.join(ARCHIVES);
        let linux = LINUX.load(&dir, &original)?;
        let macos = MACOS.load(&dir, &original)?;
        Ok((original, linux, macos))
    }

    #[test]
    fn equality_changes_the_chain_even_when_the_strict_cut_saves_no_pairs() -> Result<()> {
        let text = screening()?;
        assert!(text.contains("axis | 4800 | 4800 | 4800 | 384 | 192"));
        assert!(text.contains("one_hot | 912050 | 4800 | 4800 | 0 | 0"));
        assert!(text.contains("boundary | 912050 | 912050 | 4800 | 0 | 0"));
        assert!(text.contains("chain | 908238 | 908238 | 908238 | 2 | 1"));
        Ok(())
    }

    #[test]
    fn different_builds_or_a_reused_chain_buffer_cannot_stand_in_for_the_follow_up() -> Result<()> {
        let (original, linux, mut macos) = fixtures()?;
        assert!(original.check(&linux).is_err());
        assert!(linux.check(&original).is_err());
        macos.check(&linux)?;
        let cases = &mut macos.results.cases.0;
        cases[3].1.buffers.csr.components = cases[1].1.buffers.csr.components.clone();
        assert!(macos.check(&linux).is_err());
        Ok(())
    }

    #[test]
    fn both_hosts_must_pass_on_boundary_csr_even_if_another_layout_wins() -> Result<()> {
        let (_, linux, mut macos) = fixtures()?;
        let x86 = linux.summary(&linux)?;
        let arm = macos.summary(&linux)?;
        assert!(
            x86.text
                .contains("boundary | old_csr / new_csr | 10 / 0 / 0 | 46.969 [42.476, 47.739]")
        );
        assert!(
            arm.text
                .contains("boundary | old_csr / new_csr | 10 / 0 / 0 | 52.591 [50.627, 54.565]")
        );
        assert!(
            arm.text
                .contains("axis | old_csr / new_csr | 2 / 0 / 8 | 0.967")
        );
        assert_eq!(decision(x86.boundary_lower, arm.boundary_lower), "pass");
        // Give boundary the axis timings and vice versa on just one host.
        // Both reports are still internally consistent, but the rule fails.
        let [(_, axis), _, (_, boundary), _] = macos.results.cases.0.as_mut_slice() else {
            unreachable!()
        };
        std::mem::swap(&mut axis.trials, &mut boundary.trials);
        std::mem::swap(&mut axis.ratios, &mut boundary.ratios);
        let slower = macos.summary(&linux)?;
        assert_eq!(decision(x86.boundary_lower, slower.boundary_lower), "stop");
        assert_eq!(decision(1., arm.boundary_lower), "stop");
        Ok(())
    }
}
