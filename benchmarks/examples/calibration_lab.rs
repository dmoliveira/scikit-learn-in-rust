//! Metric and calibration bridge for benchmarks/calibration_lab.py.
use anyhow::{Error, Result};
use serde::Deserialize;
use serde_json::{Value, json};
use sklearn_rust::{
    Labels, Matrix, Vector,
    calibration::{CalibrationInput, CalibrationMap, CalibrationMethod},
    metrics::{CalibrationBins::*, binary_log_loss, brier_score_loss, expected_calibration_error},
};

#[derive(Deserialize)]
struct Sample {
    y: Vec<usize>,
    score: Vec<f64>,
}

#[derive(Deserialize)]
struct Experiment {
    calibration: Sample,
    test: Sample,
}

fn metrics(y: &Labels, p: &Vector) -> sklearn_rust::Result<Value> {
    let mut widths = Vec::new();
    let mut frequencies = Vec::new();
    for k in [1, 2, 5, 10, 20] {
        widths.push(expected_calibration_error(y, p, Uniform(k))?);
        frequencies.push(expected_calibration_error(y, p, EqualFrequency(k))?);
    }
    Ok(
        json!({"p":p.to_vec(),"width":widths,"frequency":frequencies,
        "brier":brier_score_loss(y,p)?,"log_loss":binary_log_loss(y,p)?}),
    )
}

fn main() -> Result<()> {
    let data: Experiment = serde_json::from_reader(std::io::stdin().lock())?;
    let train_y = Labels::from(data.calibration.y);
    let test_y = Labels::from(data.test.y);
    let matrix = |v: Vec<f64>| Matrix::from_shape_vec((v.len(), 1), v);
    let calibration = matrix(data.calibration.score)?;
    let test = matrix(data.test.score)?;
    let mut report = json!({});
    let mut record = |name: &str, y: &Labels, p: Vector| -> Result<()> {
        report[name] = metrics(y, &p).map_err(Error::msg)?;
        Ok(())
    };
    let toy = Labels::from(vec![1, 0]);
    record("opposite", &toy, Vector::from(vec![0.1, 0.9]))?;
    record("perfect", &toy, Vector::from(vec![1., 0.]))?;
    record("constant", &toy, Vector::from(vec![0.25, 0.25]))?;
    record(
        "raw",
        &test_y,
        test.column(0).mapv(|v| 1. / (1. + (-v).exp())),
    )?;
    for (name, method) in [
        ("sigmoid", CalibrationMethod::Sigmoid),
        ("isotonic", CalibrationMethod::Isotonic),
    ] {
        let map = CalibrationMap::fit(
            method,
            CalibrationInput::DecisionScores,
            calibration.clone(),
            &train_y,
            &[0, 1],
        )
        .map_err(Error::msg)?;
        let p = map.predict_proba(test.clone()).map_err(Error::msg)?;
        record(name, &test_y, p.column(1).to_owned())?;
    }
    println!("{report}");
    Ok(())
}
