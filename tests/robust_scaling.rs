use sklearn_rust::{
    Matrix, Result, array,
    csr::CsrMatrix,
    preprocessing::{RobustOptions, RobustScaler},
};

#[test]
fn both_quantiles_can_land_on_the_same_side_of_the_median() -> Result<()> {
    // A permutation of 0..258, followed by the same multiset in reverse
    // order. The value at every fractional rank is the rank itself.
    for n in [257, 258] {
        let readings = Matrix::from_shape_fn((n, 3), |(i, j)| match j {
            0 => (i * 41 % n) as f64,
            1 => (n - 1 - i) as f64,
            _ => i as f64,
        });
        for (lo, hi) in [
            (0., 12.5),
            (50., 50.),
            (25., 75.),
            (62.5, 87.5),
            (87.5, 100.),
        ] {
            let fit = RobustOptions {
                quantile_range: (lo, hi),
                ..Default::default()
            }
            .fit(&readings)?;
            let last = (n - 1) as f64;
            let divisor = if lo == hi {
                1.
            } else {
                last * (hi - lo) / 100.
            };
            assert!(fit.center().iter().all(|&v| v == last / 2.));
            assert!(fit.scale().iter().all(|&v| v == divisor));
        }
    }
    Ok(())
}

#[test]
fn every_sparse_rank_matches_a_sorted_dense_column() -> Result<()> {
    // Omitted zero, stored zero, negative, positive, and missing. Include
    // repeats, the all-missing column and both edges of a zero run.
    let choices = [0., -0., -8., 12., f64::NAN];
    let width = choices.len().pow(5);
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let dense = Matrix::from_shape_fn((5, width), |(i, j)| choices[j / 5usize.pow(i as u32) % 5]);
    for row in dense.rows() {
        for (j, &v) in row.iter().enumerate() {
            if v.to_bits() != 0 {
                indices.push(j);
                values.push(v);
            }
        }
        offsets.push(values.len());
    }
    let csr = CsrMatrix::with_missing(dense.dim(), offsets, indices, values)?;
    for (lo, hi) in [(0., 100.), (25., 75.), (12.5, 62.5), (50., 50.)] {
        let options = RobustOptions {
            with_centering: false,
            quantile_range: (lo, hi),
            ..Default::default()
        };
        let fit = options.fit_sparse(&csr)?;
        let other = options.fit(&dense)?;
        for (j, col) in dense.columns().into_iter().enumerate() {
            let mut ordered: Vec<_> = col.iter().copied().filter(|v| !v.is_nan()).collect();
            ordered.sort_by(f64::total_cmp);
            let span = |q: f64| {
                let pos = (ordered.len() - 1) as f64 * q / 100.;
                ordered[pos.floor() as usize] * (1. - pos.fract())
                    + ordered[pos.ceil() as usize] * pos.fract()
            };
            for s in [fit.scale()[j], other.scale()[j]] {
                if ordered.is_empty() {
                    assert!(s.is_nan());
                } else {
                    let expected = span(hi) - span(lo);
                    assert_eq!(s, if expected == 0. { 1. } else { expected });
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_stored_gap_changes_the_span_but_an_omitted_zero_does_not() -> Result<()> {
    // [-8, 0, 0, 0, 12] has quartiles 0, 0. Remove the observed
    // middle zero: [-8, 0, 0, 12] has quartiles -2, 3.
    let train = CsrMatrix::with_missing(
        (5, 3),
        vec![0, 3, 3, 5, 5, 8],
        vec![0, 1, 2, 1, 2, 0, 1, 2],
        vec![-8., -8., -8., 0., f64::NAN, 12., 12., 12.],
    )?;
    assert!(RobustOptions::default().fit_sparse(&train).is_err());
    let model = RobustOptions {
        with_centering: false,
        ..Default::default()
    }
    .fit_sparse(&train)?;
    assert_eq!(model.scale(), &array![1., 1., 5.]);
    let q = CsrMatrix::new(
        (2, 3),
        vec![0, 3, 4],
        vec![0, 1, 2, 2],
        vec![10., 10., 10., -0.],
    )?;
    let z = model.transform_sparse(&q)?;
    assert_eq!(z.to_dense(), array![[10., 10., 2.], [0., 0., 0.]]);
    assert_eq!(
        model.inverse_transform_sparse(&z)?.into_parts(),
        q.into_parts()
    );
    Ok(())
}

#[test]
fn constant_fallback_precedes_normal_adjustment_and_disabled_statistics_are_identity() -> Result<()>
{
    let x = array![[0., 3., f64::NAN], [4., 3., f64::NAN], [8., 3., f64::NAN]];
    let q = array![[6., 4., 2.]];
    let normal_span = 1.3489795003921634;
    for with_centering in [true, false] {
        for with_scaling in [true, false] {
            let fit = RobustOptions {
                with_centering,
                with_scaling,
                unit_variance: true,
                ..Default::default()
            }
            .fit(&x)?;
            let z = fit.transform(&q)?;
            let a = if with_centering { 2. } else { 6. };
            let b = if with_centering { 1. } else { 4. };
            let first = if with_scaling {
                a * normal_span / 4.
            } else {
                a
            };
            let second = if with_scaling { b * normal_span } else { b };
            assert!((z[[0, 0]] - first).abs() < 1e-14);
            assert!((z[[0, 1]] - second).abs() < 1e-14);
            assert_eq!(z[[0, 2]].is_nan(), with_scaling || with_centering);
            let restored = fit.inverse_transform(&z)?;
            assert!((restored[[0, 0]] - 6.).abs() < 1e-14);
        }
    }
    Ok(())
}

#[test]
fn dense_queries_keep_both_roundings_and_signed_zeros_in_every_layout() -> Result<()> {
    // At center −3 with divisor 3, 7/3 differs from 7*(1/3), and
    // (1+ε)*3−3 differs from a single fused multiply-add.
    let step = 1. + f64::EPSILON;
    assert_ne!(7. / 3., 7. * (1. / 3.));
    assert_ne!(step * 3. - 3., step.mul_add(3., -3.));
    let centers = [-3., 0., 1e15, f64::NAN];
    let spans = [3., 0., 0.25, f64::NAN];
    let queries = [
        [4., -0., 1e15 + 0.125, 0.],
        [step, 0., -1., 7.],
        [f64::NAN, -0., 1e15 - 0.5, -3.],
    ];
    for width in [1, 4, 17] {
        let train = Matrix::from_shape_fn((3, width), |(i, j)| {
            centers[j % 4] + (i as f64 - 1.) * spans[j % 4]
        });
        let packed = Matrix::from_shape_fn((3, width), |(i, j)| queries[i][j % 4]);
        let columns = packed.t().as_standard_layout().into_owned().reversed_axes();
        let mut strided =
            Matrix::from_elem((3, 2 * width), f64::INFINITY).slice_move(ndarray::s![..;-1, 1..;2]);
        strided.assign(&packed);
        for with_centering in [false, true] {
            for with_scaling in [false, true] {
                let fit = RobustOptions {
                    with_centering,
                    with_scaling,
                    ..Default::default()
                }
                .fit(&train)?;
                for x in [&packed, &columns, &strided] {
                    let forward = fit.transform(x)?;
                    let inverse = fit.inverse_transform(x)?;
                    for ((i, j), &v) in packed.indexed_iter() {
                        let c = centers[j % 4];
                        let s = if j % 4 == 1 { 1. } else { spans[j % 4] };
                        let shifted = if with_centering { v - c } else { v };
                        let scaled = if with_scaling { v * s } else { v };
                        let z = if with_scaling { shifted / s } else { shifted };
                        let y = if with_centering { scaled + c } else { scaled };
                        for (actual, expected) in [(forward[[i, j]], z), (inverse[[i, j]], y)] {
                            if expected.is_nan() {
                                assert!(actual.is_nan());
                            } else {
                                assert_eq!(actual.to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn validate_ranges_and_unrepresentable_columns() -> Result<()> {
    let x = array![[1.], [2.]];
    for quantile_range in [(-1., 90.), (51., 50.), (2., 101.), (f64::NAN, 50.)] {
        let options = RobustOptions {
            quantile_range,
            with_scaling: false,
            ..Default::default()
        };
        assert!(options.fit(&x).is_err());
    }
    for quantile_range in [(0., 99.), (10., 100.), (50., 50.)] {
        let mut options = RobustOptions {
            quantile_range,
            unit_variance: true,
            ..Default::default()
        };
        assert!(options.fit(&x).is_err());
        options.unit_variance = false;
        options.fit(&x)?;
    }
    let wide = CsrMatrix::new((1, usize::MAX), vec![0, 0], vec![], vec![])?;
    let options = RobustOptions {
        with_centering: false,
        ..Default::default()
    };
    assert!(options.fit_sparse(&wide).is_err());
    assert_eq!(options.fit_sparse_columns(&wide)?.scale(), &array![1.]);
    let missing = RobustScaler::fit(&array![[f64::NAN]])?;
    let stored = CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![0.])?;
    assert!(missing.transform_sparse(&stored).is_err());
    let stored = CsrMatrix::with_missing((1, 1), vec![0, 1], vec![0], vec![0.])?;
    assert!(
        missing
            .transform_sparse(&stored)?
            .row(0)
            .next()
            .unwrap()
            .1
            .is_nan()
    );
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checked_snapshot_distinguishes_adjusted_divisors_and_disabled_statistics() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    let x = array![[0., f64::NAN], [20. * f64::EPSILON, f64::NAN]];
    let legacy = to_value(RobustScaler::fit(&x)?).unwrap();
    assert!(legacy.get("options").is_none());
    let options = RobustOptions {
        with_centering: false,
        unit_variance: true,
        ..Default::default()
    };
    let fit = options.fit(&x)?;
    assert!(fit.scale()[0] < 10. * f64::EPSILON && fit.scale()[0] > 0.);
    let state = to_value(fit).unwrap();
    let restored: RobustScaler = from_value(state.clone()).unwrap();
    assert!(restored.scale()[1].is_nan());
    assert_eq!(restored.center(), &array![0., 0.]);
    for (field, bad) in [
        ("/center/data/0", json!(2.)),
        ("/scale/data/0", json!(0.)),
        ("/options/with_scaling", json!(false)),
        ("/options/unit_variance", json!(false)),
        ("/options/quantile_range", json!([80., 20.])),
    ] {
        let mut altered = state.clone();
        *altered.pointer_mut(field).unwrap() = bad;
        assert!(from_value::<RobustScaler>(altered).is_err(), "{field}");
    }
    Ok(())
}
