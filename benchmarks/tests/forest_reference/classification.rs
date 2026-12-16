//! Cross the two bootstrap samples with both splitters on a tiny forest.
//! Every leaf is pure here, so each probability is an exact count / 7.
use super::{ReferenceTree, SEED, counts};
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sklearn_bench::builds::hex;
use sklearn_rust::{
    Axis, Labels, Matrix, Vector,
    ensemble::RandomForestClassifier,
    tree::{DecisionTreeClassifier, MaxFeatures, Node, Tree},
};
use std::{fs::File, io::Write};

const N: usize = 7;
const FIXTURE: &str = "e10142a97792ae42c60bc1d78d8d191bdac44685263625f6f3e355c2f297e159";

fn votes(p: &Matrix) -> [usize; 3] {
    assert_eq!(p.dim(), (3, 2));
    std::array::from_fn(|i| {
        let positive = p[[i, 1]];
        assert!(positive == 0. || positive == 1.);
        assert_eq!(p[[i, 0]], 1. - positive);
        positive as usize
    })
}

// Replay the *chosen* feature at each scikit-learn split as a one-feature
// Rust stump. Restore that node's bootstrap mass, excluding absent rows.
// This tests cut selection conditional on the feature, not the RNG policy.
fn check_cuts(
    x: &Matrix,
    y: &Labels,
    counts: &Vector,
    reference: &ReferenceTree,
) -> Result<Vec<Value>> {
    let mut stack = vec![(0, counts.clone())];
    let mut cuts = Vec::new();
    while let Some((id, weights)) = stack.pop() {
        if reference.left[id] < 0 {
            continue;
        }
        let feature = usize::try_from(reference.feature[id])?;
        let cut = reference.threshold[id];
        let stump = DecisionTreeClassifier::new()
            .with_max_depth(Some(1))
            .fit_with_sample_weight(&x.select(Axis(1), &[feature]), y, &weights)
            .map_err(Error::msg)?;
        let Node::Split { threshold, .. } = stump.nodes()[0] else {
            anyhow::bail!("no Rust split for reference node {id}")
        };
        assert_eq!(threshold, cut, "conditional split changed at node {id}");
        cuts.push(json!({
            "node": id, "feature": feature, "sklearn": cut, "rust": threshold,
        }));
        let mut left = weights;
        let mut right = Vector::zeros(x.nrows());
        for (i, w) in left.iter_mut().enumerate() {
            if x[[i, feature]] > cut {
                right[i] = std::mem::take(w);
            }
        }
        stack.push((usize::try_from(reference.right[id])?, right));
        stack.push((usize::try_from(reference.left[id])?, left));
    }
    Ok(cuts)
}

fn root(tree: &Tree) -> [f64; 2] {
    let Node::Split {
        feature, threshold, ..
    } = tree.nodes()[0]
    else {
        panic!("expected both classes in this bootstrap")
    };
    [feature as f64, threshold]
}

// Compare training-row membership rather than leaf numbers across engines.
// Repeated IDs retain their mass in counts. Each reached leaf is pure here.
fn leaf_rows(
    train: &[usize],
    queries: &[usize],
    counts: &Vector,
    y: &Labels,
    votes: [usize; 3],
) -> Vec<Vec<usize>> {
    assert_eq!(queries.len(), votes.len());
    queries
        .iter()
        .zip(votes)
        .map(|(&leaf, vote)| {
            let ids: Vec<_> = (0..y.len())
                .filter(|&i| train[i] == leaf && counts[i] > 0.)
                .collect();
            assert!(!ids.is_empty() && ids.iter().all(|&i| y[i] == [3, 41][vote]));
            ids
        })
        .collect()
}

fn study(py: Python<'_>) -> Result<Value> {
    let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
    assert_eq!(version, "1.10.0");
    let rows: Vec<_> = (0..12).map(|i| [i, i % 3]).collect();
    let targets = [3, 3, 41, 3, 3, 41, 41, 3, 41, 3, 41, 41];
    let queries = [[2, 1], [5, 1], [8, 2]];
    let fixture = json!({
        "options": {"n_estimators": N, "random_state": SEED},
        "query": queries, "x": rows, "y": targets
    });
    let hash = hex(Sha256::new().chain_update(serde_json::to_vec(&fixture)?));
    assert_eq!(hash, FIXTURE);
    let x = Matrix::from_shape_fn((rows.len(), 2), |(i, j)| f64::from(rows[i][j]));
    let q = Matrix::from_shape_fn((queries.len(), 2), |(i, j)| f64::from(queries[i][j]));
    let y = Labels::from_vec(targets.to_vec());
    let rust = RandomForestClassifier::new()
        .with_random_state(SEED.into())
        .with_n_estimators(N)
        .fit(&x, &y)
        .map_err(Error::msg)?;
    let opts = PyDict::new(py);
    opts.set_item("n_estimators", N)?;
    opts.set_item("random_state", SEED)?;
    opts.set_item("n_jobs", 1)?;
    let (xp, yp, qp) = (x.to_pyarray(py), y.to_pyarray(py), q.to_pyarray(py));
    let forest = py
        .import("sklearn.ensemble")?
        .getattr("RandomForestClassifier")?
        .call((), Some(&opts))?
        .call_method1("fit", (&xp, &yp))?;
    let proba = |m: &Bound<'_, PyAny>| -> PyResult<Matrix> {
        Ok(m.call_method1("predict_proba", (&qp,))?
            .extract::<PyReadonlyArray2<'_, f64>>()?
            .as_array()
            .to_owned())
    };
    let classes: Vec<usize> = forest.getattr("classes_")?.extract()?;
    assert_eq!(rust.classes(), classes);
    assert_eq!(classes, [3, 41]);
    let labels: Vec<usize> = forest.call_method1("predict", (&qp,))?.extract()?;
    assert_eq!(rust.predict(&q).unwrap().to_vec(), labels);
    assert_eq!(labels, [3, 3, 41]);
    let samples = forest.getattr("estimators_samples_")?;
    let members = forest.getattr("estimators_")?;
    let decision_tree = py
        .import("sklearn.tree")?
        .getattr("DecisionTreeClassifier")?;
    let mut rng = StdRng::seed_from_u64(SEED.into());
    let mut totals = [[0; 3]; 4];
    let mut n_cuts = 0;
    let mut trees = Vec::new();
    for index in 0..N {
        let (draw, split) = rng.random::<(u64, u64)>();
        let mut sample = StdRng::seed_from_u64(draw);
        let n = x.nrows();
        let native = counts(n, (0..n).map(|_| sample.random_range(0..n)));
        let shared = counts(n, samples.get_item(index)?.extract::<Vec<usize>>()?);
        let member = members.get_item(index)?;
        let seed: u32 = member.getattr("random_state")?.extract()?;
        let opts = PyDict::new(py);
        opts.set_item("random_state", seed)?;
        opts.set_item("max_features", "sqrt")?;
        let sklearn_fit = |w: &Vector| {
            decision_tree
                .call((), Some(&opts))?
                .call_method1("fit", (&xp, &yp, w.to_pyarray(py)))
        };
        let rust_fit = |w: &Vector| {
            DecisionTreeClassifier::new()
                .with_max_features(MaxFeatures::Sqrt)
                .with_random_state(split)
                .fit_with_sample_weight(&x, &y, w)
                .map_err(Error::msg)
        };
        let rr = rust_fit(&native)?;
        let rs = rust_fit(&shared)?;
        let sr = sklearn_fit(&native)?;
        let ss = sklearn_fit(&shared)?;
        // Verify both factual cells against the real forests before attributing
        // any difference to the splitters or to the exchanged bootstrap counts.
        let apply = |m: &Bound<'_, PyAny>, data: &Matrix| {
            m.call_method1("apply", (data.to_pyarray(py),))?
                .extract::<Vec<usize>>()
        };
        for data in [&x, &q] {
            assert_eq!(
                rr.apply(data).unwrap(),
                rust.trees()[index].apply(data).unwrap()
            );
            assert_eq!(apply(&ss, data)?, apply(&member, data)?);
        }
        assert_eq!(proba(&ss)?, proba(&member)?);
        let table = [
            votes(&rr.predict_proba(&q).unwrap()),
            votes(&rs.predict_proba(&q).unwrap()),
            votes(&proba(&sr)?),
            votes(&proba(&ss)?),
        ];
        for (total, row) in totals.iter_mut().zip(table) {
            for (v, add) in total.iter_mut().zip(row) {
                *v += add;
            }
        }
        let reference = ReferenceTree::read(&member)?;
        let cuts = check_cuts(&x, &y, &shared, &reference)?;
        n_cuts += cuts.len();
        let rs_leaves = leaf_rows(
            &rs.apply(&x).unwrap().to_vec(),
            &rs.apply(&q).unwrap().to_vec(),
            &shared,
            &y,
            table[1],
        );
        let ss_leaves = leaf_rows(&apply(&ss, &x)?, &apply(&ss, &q)?, &shared, &y, table[3]);
        trees.push(json!({
            "index": index, "rust_draw_seed": draw.to_string(), "rust_split_seed": split.to_string(),
            "sklearn_seed": seed, "rust_counts": native.to_vec(), "sklearn_counts": shared.to_vec(),
            "votes": table, "rust_root": root(&rr), "rust_root_on_sklearn_counts": root(&rs),
            "replayed_sklearn_nodes": cuts,
            "leaf_rows_on_sklearn_counts": {"rust": rs_leaves, "sklearn": ss_leaves},
        }));
    }
    for (p, positive) in [
        (rust.predict_proba(&q).unwrap(), totals[0]),
        (proba(&forest)?, totals[3]),
    ] {
        for (i, v) in positive.into_iter().enumerate() {
            assert_eq!(p[[i, 0]], (N - v) as f64 / N as f64);
            assert_eq!(p[[i, 1]], v as f64 / N as f64);
        }
    }
    assert_eq!(totals, [[1, 2, 7], [0, 3, 6], [2, 2, 7], [1, 3, 6]]);
    assert_eq!(n_cuts, 28);
    Ok(json!({
        "fixture": fixture, "fixture_sha256": hash, "sklearn": version,
        "classes": classes, "labels": labels, "positive": 41,
        "splitter_then_counts": ["rust/rust", "rust/sklearn", "sklearn/rust", "sklearn/sklearn"],
        "positive_votes": totals, "trees": trees,
    }))
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn cross_bootstrap_counts_and_replay_the_selected_classification_features() -> Result<()> {
    Python::initialize();
    let report = Python::attach(study)?;
    if let Some(path) = std::env::var_os("SKLEARN_FOREST_VOTES_REPORT") {
        let mut out = File::create_new(path)?;
        serde_json::to_writer_pretty(&mut out, &report)?;
        writeln!(out)?;
    }
    Ok(())
}
