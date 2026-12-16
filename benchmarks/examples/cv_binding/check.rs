//! Compare the row order and outcomes, including across equivalent CV sources.
use super::{ALPHAS, GAP, HOLDOUT, Job, Pass, Plan, SEED, Trial, builds, data};
use anyhow::{Result, ensure};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::{prelude::*, types::PyList};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub input_sha256: String,
    pub indices_sha256: String,
    pub means: Vec<f64>,
    pub alpha: f64,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub enum Detail {
    Splits {
        scores_sha256: String,
    },
    Search {
        holdout_sha256: String,
        predictions_sha256: String,
        r2: f64,
        training_mean_r2: f64,
    },
}

pub fn versions(py: Python<'_>) -> Result<String> {
    for name in [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ] {
        ensure!(std::env::var(name).as_deref() == Ok("1"), "set {name}=1");
    }
    let mut version = format!(
        "CPython {}",
        py.import("platform")?.call_method0("python_version")?
    );
    for name in ["sklearn", "numpy", "scipy"] {
        let value: String = py.import(name)?.getattr("__version__")?.extract()?;
        ensure!(
            name != "sklearn" || value == "1.10.0",
            "unexpected scikit-learn {value}"
        );
        version.push_str(&format!(" · {name} {value}"));
    }
    Ok(version)
}

// Check against the definition, independently of both splitter implementations.
// A time split excludes the gap AND every row after the training prefix.
fn verify(
    rows: usize,
    folds: usize,
    f: usize,
    gap: bool,
    train: &[isize],
    test: &[isize],
) -> Result<()> {
    let (begin, end) = if gap {
        let size = rows / (folds + 1);
        let begin = rows - (folds - f) * size;
        (begin, begin + size)
    } else {
        let edge = |i: usize| i * (rows / folds) + i.min(rows % folds);
        (edge(f), edge(f + 1))
    };
    let prefix = if gap { begin - GAP } else { begin };
    let suffix = if gap { rows } else { end };
    ensure!(
        train
            .iter()
            .copied()
            .eq((0..prefix).chain(suffix..rows).map(|i| i as isize)),
        "wrong training rows in fold {f}"
    );
    ensure!(
        test.iter().copied().eq((begin..end).map(|i| i as isize)),
        "wrong test rows in fold {f}"
    );
    Ok(())
}

pub fn indices(job: &Job, plan: &Bound<'_, PyAny>) -> Result<(String, usize)> {
    let mut hash = Sha256::new();
    let mut bytes = 0;
    let mut iter = plan.try_iter()?;
    for f in 0..job.folds {
        let pair = iter
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing fold {f}"))??;
        let (train, test): (PyReadonlyArray1<'_, isize>, PyReadonlyArray1<'_, isize>) =
            pair.extract()?;
        let (train, test) = (train.as_slice()?, test.as_slice()?);
        verify(job.rows, job.folds, f, job.plan == Plan::Gap, train, test)?;
        for side in [train, test] {
            hash.update(side.len().to_le_bytes());
            hash.update(bytemuck::cast_slice::<isize, u8>(side));
            bytes += size_of_val(side);
        }
    }
    ensure!(
        iter.next().is_none() && plan.len()? == job.folds,
        "unexpected number of folds"
    );
    Ok((builds::hex(hash), bytes))
}

pub fn retained(plan: &Bound<'_, PyAny>) -> Result<usize> {
    if !plan.is_instance_of::<PyList>() {
        return Ok(plan.getattr("index_bytes")?.extract()?);
    }
    let mut total = 0;
    for pair in plan.try_iter()? {
        for side in pair?.try_iter()? {
            total += side?.getattr("nbytes")?.extract::<usize>()?;
        }
    }
    Ok(total)
}

pub fn scores(py: Python<'_>, scores: Vec<f64>, folds: usize) -> Result<(Vec<f64>, f64, Detail)> {
    ensure!(scores.len() == ALPHAS.len() * folds && scores.iter().all(|s| s.is_finite()));
    let np = py.import("numpy")?;
    let mut means = Vec::new();
    for group in scores.chunks_exact(folds) {
        means.push(
            np.call_method1("mean", (group.to_vec(),))?
                .extract::<f64>()?,
        );
    }
    let best = np.call_method1("argmax", (&means,))?.extract::<usize>()?;
    Ok((
        means,
        ALPHAS[best],
        Detail::Splits {
            scores_sha256: builds::hash_values(scores),
        },
    ))
}

// GridSearchCV returns one column per fold. Read across each candidate's
// row to match the order of independent fits in the other process.
pub fn reported_scores(model: &Bound<'_, PyAny>, folds: usize, alpha: f64) -> Result<String> {
    ensure!(model.getattr("n_splits_")?.extract::<usize>()? == folds);
    let best = model.getattr("best_index_")?.extract::<usize>()?;
    ensure!(ALPHAS.get(best) == Some(&alpha), "wrong winning row");
    let results = model.getattr("cv_results_")?;
    let mut scores = vec![0.; folds * ALPHAS.len()];
    for fold in 0..folds {
        let column: Vec<f64> = results
            .get_item(format!("split{fold}_test_score"))?
            .extract()?;
        ensure!(column.len() == ALPHAS.len());
        for (i, value) in column.into_iter().enumerate() {
            scores[i * folds + fold] = value;
        }
    }
    Ok(builds::hash_values(scores))
}

pub fn held_out(
    y: &Bound<'_, PyAny>,
    search: &Bound<'_, PyAny>,
    refit: &Bound<'_, PyAny>,
) -> Result<Detail> {
    let (query, truth) = data(HOLDOUT, SEED + 1);
    let holdout_sha256 = builds::hash_values(query.iter().chain(&truth).copied());
    let q = query.into_pyarray(y.py());
    let predict = |model: &Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
        model.call_method1("predict", (&q,))?.extract()
    };
    let predictions = predict(search)?;
    ensure!(predictions.len() == HOLDOUT && predictions.iter().all(|v| v.is_finite()));
    let predictions_sha256 = builds::hash_values(predictions.iter().copied());
    ensure!(
        predictions_sha256 == builds::hash_values(predict(refit)?),
        "refit disagrees with search"
    );
    let mean = y.call_method0("mean")?.extract::<f64>()?;
    let total = truth.var(0.) * HOLDOUT as f64;
    let loss = truth
        .iter()
        .zip(predictions)
        .map(|(t, p)| (t - p).powi(2))
        .sum::<f64>();
    let r2 = 1. - loss / total;
    let training_mean_r2 = 1. - truth.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / total;
    ensure!(r2.is_finite() && training_mean_r2.is_finite() && r2 > training_mean_r2);
    Ok(Detail::Search {
        holdout_sha256,
        predictions_sha256,
        r2,
        training_mean_r2,
    })
}

#[derive(Default)]
pub struct Controls {
    common: Option<(String, String, String)>,
    wrappers: BTreeMap<String, String>,
    outcomes: BTreeMap<bool, Outcome>,
    details: BTreeMap<(bool, bool), Detail>,
    fold_hashes: BTreeMap<bool, String>,
}

impl Controls {
    pub fn record(&mut self, build: &str, round: usize, job: &Job, trial: &Trial) -> Result<()> {
        let common = (
            trial.package_sha256.clone(),
            trial.versions.clone(),
            trial.outcome.input_sha256.clone(),
        );
        ensure!(
            *self.common.get_or_insert_with(|| common.clone()) == common,
            "shared package, runtime or input changed"
        );
        let wrapper = self
            .wrappers
            .entry(build.to_owned())
            .or_insert_with(|| trial.wrapper_sha256.clone());
        ensure!(*wrapper == trial.wrapper_sha256);
        if let (Some(a), Some(b)) = (self.wrappers.get("baseline"), self.wrappers.get("current")) {
            ensure!(a != b, "identical model selection wrappers");
        }
        let gap = job.plan == Plan::Gap;
        let hash = match &trial.detail {
            Detail::Splits { scores_sha256 } => Some(scores_sha256),
            Detail::Search { .. } => {
                ensure!(
                    build == "baseline" || trial.reported_scores_sha256.is_some(),
                    "search did not report fold scores"
                );
                trial.reported_scores_sha256.as_ref()
            }
        };
        if let Some(hash) = hash {
            ensure!(
                self.fold_hashes.entry(gap).or_insert_with(|| hash.clone()) == hash,
                "reported fold scores disagree with independent fits"
            );
        }
        let control = self
            .outcomes
            .entry(gap)
            .or_insert_with(|| trial.outcome.clone());
        ensure!(
            *control == trial.outcome,
            "indices, mean scores or winning alpha changed"
        );
        let detail = self
            .details
            .entry((gap, job.pass == Pass::Search))
            .or_insert_with(|| trial.detail.clone());
        ensure!(
            *detail == trial.detail,
            "fold scores or held-out results changed"
        );
        let key = match job.pass {
            Pass::Splits => "prepare",
            Pass::Search => "search",
        };
        let phase = &trial.phases[key];
        println!(
            "{build} round {round} {:?}: {key} {:.4} ms, {:.2} MiB peak, {:.2} MiB extra; {} B retained",
            job.plan, phase.median_ms, phase.peak_mib, phase.extra_mib, trial.retained_bytes
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_folds_check_order_and_explicit_omissions() -> Result<()> {
        verify(11, 3, 1, false, &[0, 1, 2, 3, 8, 9, 10], &[4, 5, 6, 7])?;
        assert!(verify(11, 3, 1, false, &[1, 0, 2, 3, 8, 9, 10], &[4, 5, 6, 7]).is_err());
        verify(17, 3, 0, true, &[0, 1], &[5, 6, 7, 8])?;
        for extra in [2, 9] {
            assert!(verify(17, 3, 0, true, &[0, 1, extra], &[5, 6, 7, 8]).is_err());
        }
        Ok(())
    }
}
