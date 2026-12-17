//! Private worker for benchmarks/workload_curve.py. Inputs are prepared by the
//! parent; CSV parsing, input transfer and correctness probes are never timed.
use anyhow::{Error, Result, ensure};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use sklearn_bench::measure;
use sklearn_rust::{
    Labels, Matrix, Vector,
    linear_model::{LogisticRegression, Ridge},
    neighbors::KNeighborsClassifier,
};
use std::io::{Read, Write};

fn read(len: usize) -> Result<Vec<f64>> {
    let mut values = vec![0.; len];
    std::io::stdin().read_exact(bytemuck::cast_slice_mut(&mut values))?;
    Ok(values)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["forest"] {
        let job = sklearn_bench::Job {
            case: sklearn_bench::Case::Forest,
            train: 10_000,
            test: 2_000,
            features: 8,
            seed: 42,
            repeats: 1,
            threads: 1,
            batch_rows: None,
            average: None,
        };
        let mut output = std::io::stdout().lock();
        for training in [true, false] {
            let (x, y) = job.split(training)?;
            output.write_all(bytemuck::cast_slice(x.as_slice().unwrap()))?;
            output.write_all(bytemuck::cast_slice(y.as_slice().unwrap()))?;
        }
        return Ok(());
    }
    if args == ["permutation"] {
        // Same generator and shuffle as sklearn_bench::Job::split.
        let mut ids: Vec<usize> = (0..1797).collect();
        ids.shuffle(&mut StdRng::seed_from_u64(42));
        println!("{}", json!(ids));
        return Ok(());
    }
    ensure!(
        args.len() == 5,
        "expected model rows features queries repeats"
    );
    let (n, p, m, repeats): (usize, usize, usize, usize) = (
        args[1].parse()?,
        args[2].parse()?,
        args[3].parse()?,
        args[4].parse()?,
    );
    ensure!(
        (5..=60_000).contains(&n)
            && (1..=784).contains(&p)
            && (1..=4096).contains(&m)
            && (1..=100).contains(&repeats),
        "unexpected workload"
    );
    let x = Matrix::from_shape_vec((n, p), read(n * p)?)?;
    let y = Vector::from(read(n)?);
    let q = Matrix::from_shape_vec((m, p), read(m * p)?)?;
    let labels = || Labels::from_iter(y.iter().map(|&a| a as usize));
    let report: Value = match args[0].as_str() {
        "knn" => {
            let labels = labels();
            let (fit, model) = measure(n, repeats, || {
                KNeighborsClassifier::new()
                    .fit(&x, &labels)
                    .map_err(Error::msg)
            })?;
            let (predict, predictions) =
                measure(m, repeats, || model.predict(&q).map_err(Error::msg))?;
            let graph = model.kneighbors(&q).map_err(Error::msg)?;
            json!({"fit":fit,"predict":predict,"predictions":predictions.to_vec(),"graph":graph})
        }
        "ridge" => {
            let (fit, model) = measure(n, repeats, || {
                Ridge::new(1.).fit(&x, &y).map_err(Error::msg)
            })?;
            let (predict, predictions) =
                measure(m, repeats, || model.predict(&q).map_err(Error::msg))?;
            json!({"fit":fit,"predict":predict,"predictions":predictions.to_vec(),
                "coef":model.coef.to_vec(),"intercept":model.intercept,"steps":null})
        }
        "logistic" => {
            let labels = labels();
            let config = LogisticRegression::new().with_tol(1e-8).with_max_iter(500);
            let (fit, model) = measure(n, repeats, || config.fit(&x, &labels).map_err(Error::msg))?;
            let (predict, predictions) =
                measure(m, repeats, || model.predict_proba(&q).map_err(Error::msg))?;
            ensure!(model.converged, "logistic solver stopped early");
            json!({"fit":fit,"predict":predict,"predictions":predictions.column(1).to_vec(),
                "coef":model.weight_matrix().row(0).to_vec(),"intercept":model.intercept_vec()[0],
                "steps":model.n_iter})
        }
        _ => anyhow::bail!("unknown model"),
    };
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    std::io::stdout().flush()?;
    Ok(())
}
