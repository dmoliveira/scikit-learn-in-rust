//! Select checks from the actual PR merge tree. Compile with rustc alone:
//! the planner's sparse checkout has neither the workspace nor a Cargo cache.
use std::{collections::BTreeSet, env, process::Command};

// This order is also used for the observed results in the protected job.
const JOBS: [&str; 5] = ["native", "python", "benchmarks", "lean", "playbook"];
const REFERENCES: &[(&str, &[&str])] = &[
    (
        "svm_reference",
        &[
            "src/svm.",
            "src/svm/",
            "bindings/src/svm.rs",
            "bindings/src/svm/",
            "bindings/src/kernel_svc.rs",
            "bindings/src/kernel_svr.rs",
            "bindings/src/one_class.rs",
            "bindings/src/kernels.rs",
            "tests/svm_",
        ],
    ),
    (
        "seed_reference",
        &[
            "src/mt19937",
            "src/cluster/centroid.rs",
            "src/linear_model/robust.rs",
        ],
    ),
    (
        "selection_reference",
        &["src/compose.", "src/compose/", "src/model_selection"],
    ),
    (
        "continuation_reference",
        &[
            "src/impute.rs",
            "src/impute/sparse.rs",
            "src/impute/checkpoint.rs",
        ],
    ),
    (
        "ridge_classifier_reference",
        &[
            "src/linear_model/ridge.rs",
            "benchmarks/fixtures/ridge-classifier.json",
        ],
    ),
    (
        "histogram_reference",
        &["src/ensemble/histogram.rs", "src/ensemble/histogram/"],
    ),
    (
        "dictionary_reference",
        &[
            "src/feature_extraction.rs",
            "src/feature_extraction/dictionary.rs",
            "tests/dict_vectorizer.rs",
        ],
    ),
    (
        "hashing_reference",
        &[
            "src/feature_extraction.rs",
            "src/feature_extraction/hashing.rs",
            "src/feature_extraction/hashed_text.rs",
        ],
    ),
    (
        "patch_reference",
        &["src/feature_extraction/patches.rs", "tests/patches.rs"],
    ),
    (
        "text_restart_reference",
        &[
            "src/feature_extraction.rs",
            "src/feature_extraction/hashed_text.rs",
            "src/feature_extraction/text.rs",
            "src/feature_extraction/text/",
            "src/feature_extraction/vocabulary.rs",
            "tests/text_state.rs",
            "tests/vocabulary.rs",
        ],
    ),
    (
        "ordinal_reference",
        &[
            "src/preprocessing/categorical.rs",
            "src/preprocessing/categorical/",
            "src/preprocessing/labels.rs",
            "tests/encoding.rs",
            "tests/category_frequency.rs",
        ],
    ),
    (
        "preprocessing_reference",
        &[
            "src/preprocessing.rs",
            "src/preprocessing/labels.rs",
            "src/preprocessing/multilabel.rs",
            "src/preprocessing/scaling.rs",
            "src/preprocessing/scaling/",
            "src/preprocessing/standard.rs",
            "src/preprocessing/standard/",
            "benchmarks/examples/robust/input.rs",
            "tests/encoding.rs",
            "tests/robust_scaling.rs",
            "tests/row_transforms.rs",
        ],
    ),
];

// Accept one filename only. Unknown paths, including odd bytes and newlines,
// take the full route. No filename ever becomes a workflow output.
fn single_file(path: &str, dir: &str, ext: &str, hyphen: bool) -> bool {
    path.strip_prefix(dir)
        .and_then(|s| s.strip_suffix(ext))
        .is_some_and(|stem| {
            !stem.is_empty()
                && stem
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || hyphen && b == b'-')
        })
}

fn checks(path: &str) -> &'static [&'static str] {
    match path {
        // The catalog reads __all__. Rust includes the SVM guide.
        "python/sklearn_rust/__init__.py" | "bindings/src/lib.rs" | "docs/svm.md" => &JOBS,
        "docs/playbook.js" => &["python", "playbook"],
        "CHANGELOG.md" | "README.md" | "CONTRIBUTING.md" => &["playbook"],
        _ if single_file(path, "python/sklearn_rust/", ".py", false)
            || single_file(path, "tests/test_", ".py", false)
            || single_file(path, "bindings/src/encoders/", ".rs", false)
            || single_file(path, "bindings/src/svm/", ".rs", false)
            || single_file(path, "bindings/src/", ".rs", false) =>
        {
            &["python"]
        }
        _ if single_file(path, "tests/", ".rs", false) => &["native"],
        _ if single_file(path, "proofs/", ".lean", false) => &["lean", "playbook"],
        _ if [".md", ".html", ".css", ".js"]
            .iter()
            .any(|ext| single_file(path, "docs/", ext, true))
            || single_file(path, "notebooks/", ".ipynb", true) =>
        {
            &["playbook"]
        }
        // Benchmarks include nested docs/streams/ and docs/benchmarks/ files.
        _ => &JOBS,
    }
}

fn plan(diff: &[u8]) -> (BTreeSet<&'static str>, BTreeSet<&'static str>) {
    let mut jobs = BTreeSet::new();
    let mut references = BTreeSet::new();
    let Some(files) = diff.strip_suffix(&[0]) else {
        return (JOBS.into(), references);
    };
    for file in files.split(|b| *b == 0) {
        let path = std::str::from_utf8(file).unwrap_or_default();
        jobs.extend(checks(path));
        // A full route still needs the focused comparisons from later files.
        for &(suite, prefixes) in REFERENCES {
            if prefixes.iter().any(|p| path.starts_with(p))
                || path
                    .strip_prefix("benchmarks/tests/")
                    .is_some_and(|test| test.starts_with(suite))
            {
                jobs.insert("benchmarks");
                references.insert(suite);
            }
        }
    }
    (jobs, references)
}

fn git(args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new("git")
        .arg("--no-pager")
        .args(args)
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

fn changed_files() -> Option<Vec<u8>> {
    if env::var("GITHUB_EVENT_NAME").ok()? != "pull_request" {
        return None;
    }
    // Never diff arbitrary input revisions. Both parents must match the
    // event, including on re-runs after a base branch moved.
    let parents = git(&["rev-parse", "HEAD^1", "HEAD^2"])?;
    let base = env::var("BASE_SHA").ok()?;
    let head = env::var("HEAD_SHA").ok()?;
    if parents != format!("{base}\n{head}\n").as_bytes() {
        return None;
    }
    git(&[
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        "HEAD^1",
        "HEAD",
        "--",
    ])
}

fn expected(jobs: &BTreeSet<&str>) -> String {
    JOBS.map(|name| {
        let result = if jobs.contains(name) {
            "success"
        } else {
            "skipped"
        };
        format!("{name}:{result}")
    })
    .join(" ")
}

fn main() {
    let (jobs, references) = plan(&changed_files().unwrap_or_default());
    println!("jobs={}", expected(&jobs));
    println!(
        "references={}",
        references.into_iter().collect::<Vec<_>>().join(" ")
    );
}

#[cfg(test)]
#[path = "test_ci.rs"]
mod tests;
