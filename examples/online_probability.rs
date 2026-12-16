//! `cargo run --offline --locked --release --example online_probability`
//! Compare forecasts with identical decisions, then time scalar and batched
//! updates. Replay a fixed input buffer so memory does not grow with the run.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Result, Vector, array,
    metrics::native::{BinaryCalibration, accuracy_score, brier_score_loss},
};
use std::{hint::black_box, time::Instant};

const BINS: usize = 20;
const REPLAYS: usize = 64;

fn confidence_demo() -> Result<()> {
    let actual = array![0, 0, 0, 1, 0, 1, 1, 1];
    let decisions = array![0, 0, 0, 0, 1, 1, 1, 1];
    for confidence in [0.75, 0.99] {
        let p = decisions.mapv(|d| if d == 1 { confidence } else { 1. - confidence });
        assert_eq!(p.mapv(|v| usize::from(v > 0.5)), decisions);
        let state = BinaryCalibration::from_batch(&actual, &p, 2)?;
        println!(
            "confidence {confidence:.0}%: accuracy {:.2}, Brier {:.4}",
            accuracy_score(&actual, &decisions)?,
            state.brier_score_loss()?,
            confidence = confidence * 100.
        );
        for bin in state.bins() {
            if let (Some(mean), Some(observed)) = (bin.mean_prediction, bin.observed_fraction) {
                println!(
                    "  n={}: predicted {mean:.2}, observed {observed:.2}",
                    bin.count
                );
            }
        }
    }
    Ok(())
}

fn pooling_demo() -> Result<()> {
    let actual = array![0, 1, 0, 1];
    let p = array![0.25, 0.25, 0.75, 0.75];
    for bins in [2, 1] {
        let state = BinaryCalibration::from_batch(&actual, &p, bins)?;
        println!(
            "bins={bins}: mean absolute gap {:.4}, squared reliability {:.4}, Brier {:.4}",
            state.mean_absolute_gap()?,
            state.decomposition()?.reliability,
            state.brier_score_loss()?,
        );
    }
    Ok(())
}

fn measure(
    once: &BinaryCalibration,
    update: impl Fn(&mut BinaryCalibration) -> Result<()>,
) -> Result<f64> {
    let mut state = BinaryCalibration::new(BINS)?;
    let start = Instant::now();
    for _ in 0..REPLAYS {
        update(black_box(&mut state))?;
    }
    let elapsed = start.elapsed();
    assert_eq!(state.count(), REPLAYS * once.count());
    assert_eq!(state.brier_score_loss()?, once.brier_score_loss()?);
    assert_eq!(state.mean_absolute_gap()?, once.mean_absolute_gap()?);
    for (bin, mut expected) in state.bins().zip(once.bins()) {
        expected.count *= REPLAYS;
        assert_eq!(bin, expected);
    }
    Ok(elapsed.as_secs_f64() * 1e9 / state.count() as f64)
}

fn main() -> Result<()> {
    confidence_demo()?;
    pooling_demo()?;
    let mut rng = StdRng::seed_from_u64(83);
    // Skew toward rare events. Multiples of 2^-12 keep even the repeated
    // sums of squares exactly representable, so all checks can use equality.
    let p = Vector::from_shape_fn(4096, |_| {
        (4096. * rng.random::<f64>().powi(3)).round() / 4096.
    });
    let y = p.mapv(|v| usize::from(rng.random_bool(v)));
    let once = BinaryCalibration::from_batch(&y, &p, BINS)?;
    assert_eq!(once.brier_score_loss()?, brier_score_loss(&y, &p)?);
    println!(
        "seed 83, {REPLAYS} × {} rows, {BINS} bins, one warm-up per path",
        once.count()
    );
    let one = |state: &mut BinaryCalibration| {
        for (&label, &probability) in y.iter().zip(&p) {
            state.partial_fit_one(label, probability)?;
        }
        Ok(())
    };
    let batch = |state: &mut BinaryCalibration| state.partial_fit(&y, &p);
    measure(&once, one)?;
    measure(&once, batch)?;
    online_profile::paired("partial_fit_one", "partial_fit", |many| {
        if many {
            measure(&once, batch)
        } else {
            measure(&once, one)
        }
    })
}
