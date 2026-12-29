use super::*;

fn route(paths: &[&str], jobs: &[&str], references: &[&str]) {
    let files = paths
        .iter()
        .flat_map(|s| s.bytes().chain([0]))
        .collect::<Vec<_>>();
    let (selected, targets) = plan(&files);
    assert_eq!(selected, jobs.iter().copied().collect(), "{paths:?}");
    assert_eq!(targets, references.iter().copied().collect(), "{paths:?}");
}

#[test]
fn independent_changes_combine() {
    route(
        &[
            "python/sklearn_rust/compose.py",
            "tests/test_full_coverage.py",
        ],
        &["python"],
        &[],
    );
    route(&["docs/playbook.js"], &["python", "playbook"], &[]);
    route(&["proofs/Streaming.lean"], &["lean", "playbook"], &[]);
    route(&["notebooks/batch-loss.ipynb"], &["playbook"], &[]);
    route(
        &[
            "bindings/src/encoders.rs",
            "bindings/src/encoders/multilabel.rs",
            "tests/test_full_coverage.py",
        ],
        &["python"],
        &[],
    );
    route(&["tests/ridge.rs"], &["native"], &[]);
    route(
        &["bindings/src/encoders.rs", "tests/ridge.rs"],
        &["native", "python"],
        &[],
    );
    route(&["CHANGELOG.md"], &["playbook"], &[]);
    route(
        &["CHANGELOG.md", "python/sklearn_rust/model_selection.py"],
        &["playbook", "python"],
        &[],
    );
}

#[test]
fn shared_inputs_and_uncertain_diffs_keep_the_full_matrix() {
    for path in [
        "python/sklearn_rust/__init__.py",
        "bindings/src/lib.rs",
        "docs/svm.md",
        "docs/streams/app.js",
        "docs/benchmarks/index.html",
        "bindings/Cargo.toml",
        "bindings/src/nested/new.rs",
        "tests/fixtures/example.rs",
        ".github/workflows/ci.yml",
        "Cargo.lock",
        "pyproject.toml",
        "tests/test_name.py\njobs=python",
        "unknown",
        "tools/src/release_notes.rs",
    ] {
        route(&["CHANGELOG.md", "tests/test_robust.py", path], &JOBS, &[]);
    }
    for bytes in [b"".as_slice(), b"tests/ridge.rs", b"tests/\xff.rs\0"] {
        assert_eq!(plan(bytes).0, JOBS.into());
    }
}

#[test]
fn focused_solvers_add_benchmarks_even_for_a_single_change() {
    route(
        &["tests/svm_one_class.rs"],
        &["native", "benchmarks"],
        &["svm_reference"],
    );
    route(
        &["bindings/src/svm.rs"],
        &["python", "benchmarks"],
        &["svm_reference"],
    );
    for path in [
        "bindings/src/svm/weighted.rs",
        "bindings/src/kernel_svc.rs",
        "bindings/src/kernel_svr.rs",
        "bindings/src/one_class.rs",
        "bindings/src/kernels.rs",
    ] {
        route(&[path], &["python", "benchmarks"], &["svm_reference"]);
    }
    route(
        &["CHANGELOG.md", "tests/svm_kernel.rs"],
        &["native", "benchmarks", "playbook"],
        &["svm_reference"],
    );
    route(&["src/mt19937/sampling.rs"], &JOBS, &["seed_reference"]);
    for path in [
        "src/impute.rs",
        "src/impute/sparse.rs",
        "src/impute/checkpoint.rs",
        "benchmarks/tests/continuation_reference/numeric.rs",
    ] {
        route(&[path], &JOBS, &["continuation_reference"]);
    }
    for path in [
        "src/linear_model/ridge.rs",
        "benchmarks/fixtures/ridge-classifier.json",
        "benchmarks/tests/ridge_classifier_reference.rs",
    ] {
        route(&[path], &JOBS, &["ridge_classifier_reference"]);
    }
    for path in [
        "src/ensemble/histogram.rs",
        "src/ensemble/histogram/features/pcg.rs",
        "benchmarks/tests/histogram_reference/features.rs",
    ] {
        route(&[path], &JOBS, &["histogram_reference"]);
    }
    route(
        &["src/feature_extraction.rs"],
        &JOBS,
        &[
            "dictionary_reference",
            "hashing_reference",
            "text_restart_reference",
        ],
    );
    route(
        &["src/feature_extraction/hashed_text.rs"],
        &JOBS,
        &["hashing_reference", "text_restart_reference"],
    );
    for path in [
        "src/feature_extraction/dictionary.rs",
        "benchmarks/tests/dictionary_reference.rs",
    ] {
        route(&[path], &JOBS, &["dictionary_reference"]);
    }
    route(
        &["tests/dict_vectorizer.rs"],
        &["native", "benchmarks"],
        &["dictionary_reference"],
    );
    for path in [
        "src/feature_extraction/patches.rs",
        "benchmarks/tests/patch_reference.rs",
    ] {
        route(&[path], &JOBS, &["patch_reference"]);
    }
    route(
        &["tests/patches.rs"],
        &["native", "benchmarks"],
        &["patch_reference"],
    );
    for path in [
        "src/feature_extraction/hashing.rs",
        "benchmarks/tests/hashing_reference.rs",
    ] {
        route(&[path], &JOBS, &["hashing_reference"]);
    }
    for path in [
        "src/feature_extraction/text.rs",
        "src/feature_extraction/text/checkpoint.rs",
        "src/feature_extraction/vocabulary.rs",
        "benchmarks/tests/text_restart_reference.rs",
    ] {
        route(&[path], &JOBS, &["text_restart_reference"]);
    }
    for path in [
        "src/preprocessing/categorical.rs",
        "src/preprocessing/categorical/checkpoint.rs",
        "benchmarks/tests/ordinal_reference/declared.rs",
    ] {
        route(&[path], &JOBS, &["ordinal_reference"]);
    }
    route(
        &["src/preprocessing/labels.rs"],
        &JOBS,
        &["ordinal_reference", "preprocessing_reference"],
    );
    route(
        &["tests/category_frequency.rs"],
        &["native", "benchmarks"],
        &["ordinal_reference"],
    );
    route(
        &["tests/encoding.rs"],
        &["native", "benchmarks"],
        &["ordinal_reference", "preprocessing_reference"],
    );
    for path in [
        "src/preprocessing.rs",
        "src/preprocessing/multilabel.rs",
        "src/preprocessing/scaling.rs",
        "src/preprocessing/scaling/robust.rs",
        "src/preprocessing/standard.rs",
        "src/preprocessing/standard/moments.rs",
        "src/preprocessing/standard/matrix.rs",
        "src/preprocessing/standard/observed.rs",
        "benchmarks/examples/robust/input.rs",
        "benchmarks/tests/preprocessing_reference.rs",
        "benchmarks/tests/preprocessing_reference/multilabel.rs",
        "benchmarks/tests/preprocessing_reference/robust.rs",
    ] {
        route(&[path], &JOBS, &["preprocessing_reference"]);
    }
    route(
        &[
            "src/preprocessing/standard.rs",
            "src/preprocessing/standard/matrix.rs",
            "src/preprocessing/standard/moments.rs",
        ],
        &JOBS,
        &["preprocessing_reference"],
    );
    route(&["src/preprocessing/standardize.rs"], &JOBS, &[]);
    for path in ["tests/row_transforms.rs", "tests/robust_scaling.rs"] {
        route(
            &[path],
            &["native", "benchmarks"],
            &["preprocessing_reference"],
        );
    }
    route(
        &[
            "Cargo.toml",
            "src/svm/smo/reference.rs",
            "tests/svm_one_class.rs",
            "src/cluster/centroid.rs",
            "benchmarks/tests/selection_reference.rs",
            "benchmarks/tests/untrusted_reference.rs",
        ],
        &JOBS,
        &["seed_reference", "selection_reference", "svm_reference"],
    );
}

#[test]
fn the_gate_recognizes_exactly_one_result_vector_per_plan() {
    for mask in 1..1 << JOBS.len() {
        let mut observed = ["skipped"; 5];
        let mut jobs = BTreeSet::new();
        for (i, name) in JOBS.iter().enumerate() {
            if mask & (1 << i) != 0 {
                observed[i] = "success";
                jobs.insert(*name);
            }
        }
        let gate = |[n, p, b, l, g]: [&str; 5]| {
            format!("native:{n} python:{p} benchmarks:{b} lean:{l} playbook:{g}")
        };
        assert_eq!(expected(&jobs), gate(observed));
        for i in 0..5 {
            for result in ["failure", "cancelled", "", "skipped", "success"] {
                let mut mutated = observed;
                mutated[i] = result;
                assert_eq!(gate(mutated) == expected(&jobs), result == observed[i]);
            }
        }
    }
}
