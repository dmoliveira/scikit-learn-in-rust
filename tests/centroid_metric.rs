use sklearn_rust::{
    Labels, Matrix, Result, array,
    csr::Features,
    neighbors::{DistanceMetric::*, NearestCentroid},
};

#[test]
fn coordinate_medians_include_implicit_zeros_and_preserve_class_order() -> Result<()> {
    let x = array![
        [0., -2., 1.],
        [0., -4., 0.],
        [8., 3., 8.],
        [8., 0., 0.],
        [-2., -8., -4.],
        [1., -1., 2.],
        [3., 5., 7.],
        [7., -6., 0.]
    ];
    let strided = x.t().as_standard_layout().to_owned().reversed_axes();
    let y = array![50, 7, 50, 7, 7, 50, 7, 50];
    let rows = Features::from(&x).to_csr()?;
    let q = array![[0., 0., 0.], [1., 1., 2.], [6., -1., 4.], [-1., 2., -5.]];
    let query = Features::from(&q).to_csr()?;
    for data in [Features::from(&x), (&strided).into(), (&rows).into()] {
        for metric in [Manhattan, Minkowski(1.)] {
            let fit = NearestCentroid::fit_with_metric(data, &y, metric)?;
            assert_eq!(fit.effective_metric(), Manhattan);
            assert_eq!(fit.classes(), [7, 50]);
            assert_eq!(fit.centroids(), &array![[1.5, -2., 0.], [4., -1.5, 1.5]]);
            assert_eq!(fit.predict(&q)?, array![7, 7, 50, 7]);
            assert_eq!(fit.predict_sparse(&query)?, fit.predict(&q)?);
        }
        let mean = NearestCentroid::fit_with_metric(data, &y, Minkowski(2.))?;
        assert_eq!(mean.effective_metric(), Euclidean);
        assert_eq!(mean.centroids(), NearestCentroid::fit(&x, &y)?.centroids());
    }
    for metric in [SquaredEuclidean, Minkowski(3.), Cosine, Precomputed] {
        assert!(NearestCentroid::fit_with_metric(&rows, &y, metric).is_err());
    }
    Ok(())
}

#[test]
fn class_medians_use_one_midpoint_even_at_range_limits() -> Result<()> {
    let tiny = f64::from_bits(1);
    let m = f64::MAX;
    let x = array![[m, -m, tiny, -9.], [m, m, tiny, 0.], [0., 0., 0., 0.]];
    let y = array![0, 0, usize::MAX];
    let sparse = Features::from(&x).to_csr()?;
    for data in [Features::from(&x), (&sparse).into()] {
        let fit = NearestCentroid::fit_with_metric(data, &y, Manhattan)?;
        assert_eq!(
            fit.centroids(),
            &array![[m, 0., tiny, -4.5], [0., 0., 0., 0.]]
        );
    }
    Ok(())
}

#[test]
fn a_wide_batch_must_use_manhattan_distance_even_on_the_exact_grid() -> Result<()> {
    // From zero the two distances are 7 and 6. The Euclidean shortcut
    // for sparse queries would give 5 and 6 and predict the other class.
    let mut x = Matrix::zeros((4, 32));
    for i in 0..2 {
        x[[i, 0]] = 3.;
        x[[i, 1]] = 4.;
        x[[i + 2, 0]] = 6.;
    }
    let y = array![3, 3, 7, 7];
    let q = Matrix::zeros((33, 32));
    let sparse = Features::from(&q).to_csr()?;
    for (metric, label) in [(Euclidean, 3), (Manhattan, 7)] {
        let fit = NearestCentroid::fit_with_metric(&x, &y, metric)?;
        assert_eq!(fit.predict_sparse(&sparse)?, Labels::from_elem(33, label));
        assert_eq!(fit.predict(&q)?, fit.predict_sparse(&sparse)?);
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn fitted_distance_and_saved_index_must_agree()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    let x = array![[3., 4.], [6., 0.]];
    let y = array![5, 10];
    let query = array![[0., 0.]];
    let legacy = to_value(NearestCentroid::fit(&x, &y)?)?;
    assert!(legacy.get("metric").is_none() && legacy["index"].get("metric").is_none());
    assert_eq!(
        from_value::<NearestCentroid>(legacy)?.predict(&query)?,
        array![5]
    );
    let data = to_value(NearestCentroid::fit_with_metric(&x, &y, Manhattan)?)?;
    let restored: NearestCentroid = from_value(data.clone())?;
    assert_eq!(restored.effective_metric(), Manhattan);
    assert_eq!(restored.predict(&query)?, array![10]);
    for path in ["/metric", "/index/metric"] {
        let mut bad = data.clone();
        *bad.pointer_mut(path).unwrap() = json!("Euclidean");
        assert!(from_value::<NearestCentroid>(bad).is_err());
    }
    let mut bad = data;
    bad["metric"] = json!("SquaredEuclidean");
    bad["index"]["metric"] = json!("SquaredEuclidean");
    assert!(from_value::<NearestCentroid>(bad).is_err());
    Ok(())
}
