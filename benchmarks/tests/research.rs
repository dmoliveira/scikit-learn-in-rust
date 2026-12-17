//! Exercise the offline boundary without downloading data or starting a fitter.
use std::{fs, path::Path, process::Command};

fn reject(root: &Path, args: &[&str], reason: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"))
        .current_dir(root)
        .env("PATH", "")
        .args(args)
        .output()
        .unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && message.contains(reason),
        "{message}"
    );
}

#[test]
fn a_study_cannot_replace_a_report_or_fit_with_a_damaged_cache() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let report = root.join("study.json");
    fs::write(&report, "saved").unwrap();
    for (study, dataset, file) in [
        ("permutation", "adult", "adult.data"),
        ("masked-nmf", "movielens", "ml-25m.zip"),
    ] {
        reject(
            root,
            &[study, "--output", "study.json"],
            "choose a new report",
        );
        let cache = root.join("target/datasets").join(dataset);
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join(file), "truncated").unwrap();
        for (flag, name) in [("--check", "study.json"), ("--output", "new.json")] {
            reject(
                root,
                &[study, flag, name],
                &format!("cargo xtask dataset fetch {dataset}"),
            );
        }
        assert_eq!(fs::read_to_string(cache.join(file)).unwrap(), "truncated");
    }
    assert_eq!(fs::read_to_string(report).unwrap(), "saved");
    assert!(!root.join("new.json").exists());
}

#[test]
fn bundled_replays_reject_ambiguous_or_unsafe_paths_before_setup() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join("study.json"), "original").unwrap();
    for study in ["rotations", "intervals", "resume"] {
        reject(root, &[study, "--check", "missing.json"], "missing study");
        reject(
            root,
            &[study, "--output", "study.json"],
            "choose a new report",
        );
        reject(
            root,
            &[study, "--check", "study.json", "--output", "new.json"],
            "cannot be used with",
        );
    }
    assert_eq!(
        fs::read_to_string(root.join("study.json")).unwrap(),
        "original"
    );
    assert!(!root.join("new.json").exists());
}

#[test]
fn invalid_search_stops_never_reach_the_checkpoint_writer() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let saved = "fit 17.json";
    fs::write(root.join(saved), "previous results").unwrap();
    reject(
        root,
        &["resume", "--stop-after", "17"],
        "--checkpoint <FILE>",
    );
    reject(
        root,
        &["resume", "--checkpoint", "."],
        "expected a checkpoint file",
    );
    for n in ["0", "41"] {
        reject(
            root,
            &["resume", "--checkpoint", saved, "--stop-after", n],
            "invalid value",
        );
    }
    for flag in ["--uninterrupted", "--output", "--check"] {
        let mut args = vec!["resume", "--checkpoint", saved, flag];
        if flag != "--uninterrupted" {
            args.push("study.json");
        }
        reject(root, &args, "cannot be used with");
    }
    assert_eq!(
        fs::read_to_string(root.join(saved)).unwrap(),
        "previous results"
    );
    assert!(!root.join("study.json").exists());
}

#[test]
fn a_single_notebook_cannot_replace_the_archive() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::create_dir_all(root.join("target/notebooks")).unwrap();
    fs::write(root.join("target/notebooks/ridge-cv.json"), "{}").unwrap();
    reject(
        root,
        &["notebook-check", "ridge-cv", "--record"],
        "cannot be used with",
    );
    reject(
        root,
        &["notebook-check", "../notebooks/ridge-cv"],
        "unknown or unstaged",
    );
}
