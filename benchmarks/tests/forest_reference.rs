#![cfg(feature = "reference")]

//! Change only the bootstrap rows of the published Rust forest. Trace the
//! remaining prediction gaps on the *actual* scikit-learn bootstrap draws.
use anyhow::{Error, Result, ensure};
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use sklearn_bench::{Case, Job, builds::hash_values};
use sklearn_rust::{
    Matrix, Vector,
    ensemble::RandomForestRegressor,
    tree::{DecisionTreeRegressor, Node, Tree},
};
use std::{collections::BTreeMap, fs::File, io::Write};

#[path = "forest_reference/classification.rs"]
mod classification;

const TREES: usize = 16;
const DEPTH: usize = 10;
const SEED: u32 = 42;
const TOLERANCE: f64 = 1e-10;

fn rmse(a: &Vector, b: &Vector) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

// A repeated row contributes mass but counts as just one row for splitting.
fn counts(n: usize, draws: impl IntoIterator<Item = usize>) -> Vector {
    let mut weights = Vector::zeros(n);
    for i in draws {
        weights[i] += 1.;
    }
    assert_eq!(weights.sum(), n as f64);
    weights
}

struct ReferenceTree {
    feature: Vec<i64>,
    threshold: Vec<f64>,
    left: Vec<i64>,
    right: Vec<i64>,
}

impl ReferenceTree {
    fn read(tree: &Bound<'_, PyAny>) -> PyResult<Self> {
        let nodes = tree.getattr("tree_")?;
        Ok(Self {
            feature: nodes.getattr("feature")?.extract()?,
            threshold: nodes.getattr("threshold")?.extract()?,
            left: nodes.getattr("children_left")?.extract()?,
            right: nodes.getattr("children_right")?.extract()?,
        })
    }
}

#[derive(Default)]
struct Audit {
    routes: BTreeMap<&'static str, usize>,
    sizes: BTreeMap<usize, usize>,
    example: Option<Value>,
}

struct Pair<'a> {
    native: &'a Tree,
    reference: &'a ReferenceTree,
    x: &'a Matrix,
    y: &'a Vector,
    weights: &'a Vector,
    query: &'a Matrix,
}

impl Pair<'_> {
    // Follow a disagreeing query while both nodes still represent exactly
    // the same training rows. Node IDs and left/right orientation need not
    // match. Both engines route these dense features at float32 precision.
    fn trace(
        &self,
        audit: &mut Audit,
        tree: usize,
        row: usize,
        predictions: [f64; 2],
    ) -> Result<()> {
        let mut rows: Vec<_> = (0..self.x.nrows())
            .filter(|&i| self.weights[i] > 0.)
            .collect();
        let (mut a, mut b) = (0, 0);
        let reference = self.reference;
        for depth in 0..=DEPTH {
            let node = &self.native.nodes()[a];
            let leaf = reference.left[b] < 0;
            if leaf || matches!(node, Node::Leaf(_)) {
                ensure!(
                    !(leaf && matches!(node, Node::Leaf(_))),
                    "different predictions in leaves with identical training rows"
                );
                *audit.routes.entry("leaf_vs_split").or_default() += 1;
                return Ok(());
            }
            let Node::Split {
                feature,
                threshold,
                right,
                ..
            } = *node
            else {
                unreachable!()
            };
            let other = usize::try_from(reference.feature[b])?;
            let cut = reference.threshold[b];
            let sides = |x: &Matrix, i: usize| {
                (
                    x[[i, feature]] as f32 as f64 <= threshold,
                    x[[i, other]] as f32 as f64 <= cut,
                )
            };
            let (first, second) = sides(self.x, rows[0]);
            let reversed = first != second;
            if rows.iter().any(|&i| {
                let (u, v) = sides(self.x, i);
                (u != v) != reversed
            }) {
                *audit
                    .routes
                    .entry("different_training_partition")
                    .or_default() += 1;
                return Ok(());
            }
            let (u, v) = sides(self.query, row);
            if (u != v) != reversed {
                *audit.routes.entry("same_partition_new_route").or_default() += 1;
                *audit.sizes.entry(rows.len()).or_default() += 1;
                if rows.len() == 2 && audit.example.is_none() {
                    // Each child has one distinct row. Recover both predictions
                    // just from the cuts and the two observed target values.
                    let native_id = rows[usize::from(first != u)];
                    let reference_id = rows[usize::from(second != v)];
                    ensure!(native_id != reference_id);
                    ensure!((self.y[native_id] - predictions[0]).abs() <= TOLERANCE);
                    ensure!((self.y[reference_id] - predictions[1]).abs() <= TOLERANCE);
                    let pair =
                        |x: &Matrix, i: usize| [x[[i, feature]] as f32, x[[i, other]] as f32];
                    audit.example = Some(json!({
                        "tree": tree, "query_row": row, "depth": depth,
                        "columns": [feature, other], "query": pair(self.query, row),
                        "training_rows": rows.iter().map(|&i| json!({
                            "id": i, "values": pair(self.x, i), "target": self.y[i],
                            "multiplicity": self.weights[i],
                        })).collect::<Vec<_>>(),
                        "rust": {"node": a, "feature": feature, "threshold": threshold, "left": u,
                                 "selected_row": native_id, "prediction": predictions[0]},
                        "sklearn": {"node": b, "feature": other, "threshold": cut, "left": v,
                                    "selected_row": reference_id, "prediction": predictions[1]},
                        "reversed": reversed,
                    }));
                }
                return Ok(());
            }
            rows.retain(|&i| sides(self.x, i).0 == u);
            ensure!(!rows.is_empty(), "empty child in matched trace");
            a = if u { a + 1 } else { right };
            b = usize::try_from(if v {
                reference.left[b]
            } else {
                reference.right[b]
            })?;
        }
        anyhow::bail!("exceeded configured depth")
    }
}

fn study(py: Python<'_>) -> Result<Value> {
    let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
    assert_eq!(version, "1.10.0");
    let (_, _, _, train, test, features) = Case::Forest.spec();
    let job = Job {
        case: Case::Forest,
        train,
        test,
        features,
        seed: SEED,
        threads: 1,
        repeats: 1,
        batch_rows: None,
        average: None,
    };
    let (x, y) = job.split(true)?;
    let (query, truth) = job.split(false)?;
    let rust = RandomForestRegressor::new()
        .with_random_state(SEED.into())
        .with_n_estimators(TREES)
        .with_max_depth(Some(DEPTH))
        .fit(&x, &y)
        .map_err(Error::msg)?;
    let original = rust.predict(&query).map_err(Error::msg)?;
    let opts = PyDict::new(py);
    opts.set_item("n_estimators", TREES)?;
    opts.set_item("max_depth", DEPTH)?;
    opts.set_item("random_state", SEED)?;
    opts.set_item("n_jobs", 1)?;
    opts.set_item("max_features", 1.)?;
    let forest = py
        .import("sklearn.ensemble")?
        .getattr("RandomForestRegressor")?
        .call((), Some(&opts))?
        .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
    let q = query.to_pyarray(py);
    let predict = |model: &Bound<'_, PyAny>| -> PyResult<Vector> {
        Ok(Vector::from(
            model
                .call_method1("predict", (&q,))?
                .extract::<Vec<f64>>()?,
        ))
    };
    let reference = predict(&forest)?;
    let samples = forest.getattr("estimators_samples_")?;
    let members = forest.getattr("estimators_")?;
    let mut seeds = StdRng::seed_from_u64(SEED.into());
    let mut replay = Vector::zeros(test);
    let mut reference_replay = Vector::zeros(test);
    let mut matched = Vector::zeros(test);
    let mut audit = Audit::default();
    let mut trees = vec![];
    for t in 0..TREES {
        let (draw, split) = seeds.random::<(u64, u64)>();
        let mut rng = StdRng::seed_from_u64(draw);
        let own = counts(train, (0..train).map(|_| rng.random_range(0..train)));
        let shared = counts(train, samples.get_item(t)?.extract::<Vec<usize>>()?);
        let config = DecisionTreeRegressor::new()
            .with_random_state(split)
            .with_max_depth(Some(DEPTH));
        let control = config
            .fit_with_sample_weight(&x, &y, &own)
            .map_err(Error::msg)?;
        // Check the regenerated draws against the actual production search,
        // including estimator order, before making any counterfactual claim.
        assert_eq!(
            control.apply(&query).unwrap(),
            rust.trees()[t].apply(&query).unwrap()
        );
        replay += &control.predict(&query).unwrap();
        let tree = config
            .fit_with_sample_weight(&x, &y, &shared)
            .map_err(Error::msg)?;
        let actual = tree.predict(&query).map_err(Error::msg)?;
        matched += &actual;
        let member = members.get_item(t)?;
        let expected = predict(&member)?;
        reference_replay += &expected;
        let reference_tree = ReferenceTree::read(&member)?;
        let pair = Pair {
            native: &tree,
            reference: &reference_tree,
            x: &x,
            y: &y,
            weights: &shared,
            query: &query,
        };
        // Prices are in the hundreds. Ignore roundoff in sums of leaf targets.
        let mut different = 0;
        for i in 0..test {
            if (actual[i] - expected[i]).abs() > TOLERANCE {
                different += 1;
                pair.trace(&mut audit, t, i, [actual[i], expected[i]])?;
            }
        }
        trees.push(json!({
            "tree": t, "draw_seed": draw.to_string(), "split_seed": split.to_string(),
            "sklearn_seed": member.getattr("random_state")?.extract::<u32>()?,
            "native_counts_sha256": hash_values(own),
            "matched_counts_sha256": hash_values(shared),
            "different_predictions": different, "matched_gap_rmse": rmse(&actual, &expected),
        }));
    }
    replay /= TREES as f64;
    reference_replay /= TREES as f64;
    matched /= TREES as f64;
    assert_eq!(replay, original);
    assert_eq!(reference_replay, reference);
    let gap = rmse(&matched, &reference);
    ensure!(
        audit.example.is_some(),
        "no two-row routing example on this fixture"
    );
    ensure!(
        gap.is_finite() && gap < rmse(&original, &reference),
        "replacing the bootstrap rows did not narrow the gap on this fixed fixture"
    );
    Ok(json!({
        "job": job, "sklearn": version, "trees": trees, "max_depth": DEPTH,
        "split_sha256": hash_values(x.iter().chain(&y).chain(&query).chain(&truth).copied()),
        "test_rmse": {"rust": rmse(&original, &truth), "matched_rust": rmse(&matched, &truth),
                      "sklearn": rmse(&reference, &truth)},
        "prediction_gap_rmse": {"original": rmse(&original, &reference), "matched": gap},
        "absolute_tolerance": TOLERANCE, "first_differences": audit.routes,
        "same_partition_by_distinct_rows": audit.sizes, "two_row_example": audit.example,
    }))
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn replay_production_draws_then_substitute_the_reference_counts() -> Result<()> {
    Python::initialize();
    let report = Python::attach(study)?;
    if let Some(path) = std::env::var_os("SKLEARN_FOREST_REPORT") {
        let mut out = File::create_new(path)?;
        serde_json::to_writer_pretty(&mut out, &report)?;
        writeln!(out)?;
    }
    Ok(())
}
