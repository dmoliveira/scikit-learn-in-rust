//! Optional within-fit timer for the two slowest histogram cases in v9.
use super::{HistGradientBoostingClassifier, Matrix, Result};
use crate::Labels;
use std::{
    cell::Cell,
    time::{Duration, Instant},
};

thread_local! {
    pub(super) static BIN_TIME: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

#[test]
#[ignore = "local BenchAtlas training data; run benchmarks/benchatlas_phases.py"]
fn profile_histogram_fit() -> Result<()> {
    let path = std::env::var("BENCHATLAS_TRAIN").unwrap();
    let width: usize = std::env::var("BENCHATLAS_WIDTH").unwrap().parse().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let (chunks, tail) = bytes.as_chunks::<8>();
    assert!(tail.is_empty());
    let n = chunks.len() / (width + 1);
    assert_eq!(chunks.len(), n * (width + 1));
    let (features, target) = chunks.split_at(n * width);
    let values = features.iter().copied().map(f64::from_le_bytes).collect();
    let x = Matrix::from_shape_vec((n, width), values).unwrap();
    let y = Labels::from_iter(target.iter().map(|&v| f64::from_le_bytes(v) as usize));
    drop(bytes);
    let model = HistGradientBoostingClassifier::new()
        .with_max_iter(40)
        .with_max_bins(64)
        .with_max_leaf_nodes(Some(15))
        .with_l2_regularization(1.)
        .with_early_stopping(false)
        .with_random_state(42);
    let reference = model.fit(&x, &y)?;
    // Compare the complete fitted state outside the timed region.
    std::fs::write(
        std::env::var("BENCHATLAS_STATE").unwrap(),
        format!("{reference:?}"),
    )
    .unwrap();
    for _ in 0..6 {
        let start = Instant::now();
        let fitted = model.fit(&x, &y)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let bins = BIN_TIME.get().as_secs_f64() * 1000.;
        assert!(bins > 0. && bins < elapsed);
        assert_eq!(reference.thresholds, fitted.thresholds);
        assert_eq!(reference.trees.len(), fitted.trees.len());
        for (old, new) in reference.trees.iter().zip(fitted.trees.iter()) {
            assert_eq!(old.nodes(), new.nodes());
        }
        println!("phases={bins},{elapsed}");
    }
    Ok(())
}
