//! Independent projector and explicit-feature checks for group kernel centering.
use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{GroupKernelCenterer, KernelCenterer},
};

fn close(actual: &Matrix, expected: &Matrix, tolerance: f64) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tolerance, "{a} differs from {b}");
    }
}

fn projector(groups: &[usize]) -> Matrix {
    let n = groups.len();
    Matrix::from_shape_fn((n, n), |(i, j)| {
        let count = groups.iter().filter(|&&g| g == groups[i]).count();
        f64::from(i == j) - f64::from(groups[i] == groups[j]) / count as f64
    })
}

fn reference_query(k: &Matrix, r: &Matrix, groups: &[usize]) -> Matrix {
    let n = k.nrows();
    let column_mean = Matrix::from_shape_fn((r.nrows(), n), |(_, j)| {
        k.column(j).iter().sum::<f64>() / n as f64
    });
    (r - &column_mean).dot(&projector(groups))
}

fn linear_fixture() -> (Matrix, Matrix, Matrix, Matrix) {
    let x = array![[1., 2.], [3., 2.], [0., 3.], [4., 5.], [7., 3.]];
    let q = array![[5., 8.], [3., 3.], [3., -1.]];
    let k = x.dot(&x.t());
    let r = q.dot(&x.t());
    (x, q, k, r)
}

#[test]
fn common_offsets_preserve_fractional_contrasts_in_either_row_order() -> Result<()> {
    for c in [0., 2f64.powi(52)] {
        for values in [[0., 1.], [1., 0.]] {
            let k = Matrix::from_shape_fn((2, 2), |(i, j)| c + values[i] * values[j]);
            let y = Matrix::from_shape_fn((2, 1), |(i, _)| c + values[i]);
            let centered = Matrix::from_shape_fn((2, 1), |(i, _)| values[i] - 0.5);
            let expected = centered.dot(&centered.t());
            let fit = GroupKernelCenterer::fit(&k, &[0, 0])?;
            let train = fit.transform_training(&k)?;
            assert_eq!(train, expected);
            assert_eq!(train, train.t());
            assert!(train.rows().into_iter().all(|row| row.sum() == 0.));
            assert_eq!(fit.transform_query(&k)?, expected);
            assert_eq!(fit.transform_targets(&y)?, centered);
            for (&mean, value) in fit.column_mean().iter().zip(values) {
                assert_eq!(mean, c + 0.5 * value);
            }
            // A query without the shared offset still uses the fitted contrasts.
            let q = Matrix::zeros((1, 2));
            assert_eq!(fit.transform_query(&q)?, -0.5 * &centered.t());
        }
    }
    Ok(())
}

#[test]
fn common_offsets_cancel_in_interleaved_groups_including_singletons() -> Result<()> {
    let groups = [0, 1, 0, 1, 2];
    let x = array![[0.], [4.], [1.], [7.], [3.]];
    let k = x.dot(&x.t());
    let r = array![[0.], [2.]].dot(&x.t());
    let h = projector(&groups);
    let c = 2f64.powi(52);
    let shifted = &k + c;
    let fit = GroupKernelCenterer::fit(&shifted, &groups)?;
    close(
        &fit.transform_training(&shifted)?,
        &h.dot(&k).dot(&h),
        1e-12,
    );
    close(&fit.transform_targets(&(&x + c))?, &h.dot(&x), 1e-12);
    let expected = reference_query(&k, &r, &groups);
    for offset in [0., c] {
        close(&fit.transform_query(&(&r + offset))?, &expected, 1e-12);
    }
    let huge = Matrix::from_elem((3, 3), f64::MAX);
    let fit = GroupKernelCenterer::fit(&huge, &[1; 3])?;
    assert_eq!(fit.transform_query(&huge)?, Matrix::zeros((3, 3)));
    Ok(())
}

#[test]
fn supplied_example_matches_projector_and_centered_features() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let groups = [8, 8, 4, 4, 9];
    let xc = array![[-1., 0.], [1., 0.], [-2., -1.], [2., 1.], [0., 0.]];
    let qc = array![[2., 5.], [0., 0.], [0., -4.]];
    let centerer = GroupKernelCenterer::fit(&k, &groups)?;
    assert_eq!((centerer.training_len(), centerer.group_count()), (5, 3));
    let train = centerer.transform_training(&k)?;
    let query = centerer.transform_query(&r)?;
    close(&train, &xc.dot(&xc.t()), 1e-12);
    close(&query, &qc.dot(&xc.t()), 1e-12);
    close(
        &train,
        &projector(&groups).dot(&k).dot(&projector(&groups)),
        1e-12,
    );
    close(&query, &reference_query(&k, &r, &groups), 1e-12);
    close(
        &query,
        &array![
            [-2., 2., -9., 9., 0.],
            [0., 0., 0., 0., 0.],
            [0., 0., 4., -4., 0.]
        ],
        1e-12,
    );
    assert_eq!(train.row(0).to_vec(), [1., -1., 2., -2., 0.]);
    assert_eq!(train.row(2).to_vec(), [2., -2., 5., -5., 0.]);
    let query_training_rows = centerer.transform_query(&k)?;
    close(
        &query_training_rows,
        &reference_query(&k, &k, &groups),
        1e-12,
    );
    assert_ne!(query_training_rows, train);
    Ok(())
}

#[test]
fn interleaved_permuted_and_renamed_groups_keep_the_same_contrasts() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let groups = [8, 8, 4, 4, 9];
    let original = GroupKernelCenterer::fit(&k, &groups)?;
    let train = original.transform_training(&k)?;
    let query = original.transform_query(&r)?;
    let order = [2, 0, 4, 3, 1];
    let permuted_k = Matrix::from_shape_fn((5, 5), |(i, j)| k[[order[i], order[j]]]);
    let permuted_r = Matrix::from_shape_fn((3, 5), |(i, j)| r[[i, order[j]]]);
    let names = ["red", "blue", "single", "red", "blue"];
    let permuted = GroupKernelCenterer::fit(&permuted_k, &names)?;
    let permuted_train = permuted.transform_training(&permuted_k)?;
    let permuted_query = permuted.transform_query(&permuted_r)?;
    let expected_train = Matrix::from_shape_fn((5, 5), |(i, j)| train[[order[i], order[j]]]);
    let expected_query = Matrix::from_shape_fn((3, 5), |(i, j)| query[[i, order[j]]]);
    close(&permuted_train, &expected_train, 1e-12);
    close(&permuted_query, &expected_query, 1e-12);
    Ok(())
}

#[test]
fn rbf_unequal_groups_have_zero_group_sums_and_match_dense_projector() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [1., 2.], [2., 1.], [3., 1.], [-1., 1.]];
    let q = array![[2., 3.], [-2., 0.]];
    let rbf = |a: &Matrix, b: &Matrix| {
        Matrix::from_shape_fn((a.nrows(), b.nrows()), |(i, j)| {
            let distance = (&a.row(i) - &b.row(j)).mapv(|v| v * v).sum();
            (-0.3_f64 * distance).exp()
        })
    };
    let k = rbf(&x, &x);
    let r = rbf(&q, &x);
    let groups = [3, 5, 3, 7, 5, 3];
    let centerer = GroupKernelCenterer::fit(&k, &groups)?;
    let train = centerer.transform_training(&k)?;
    let query = centerer.transform_query(&r)?;
    let h = projector(&groups);
    close(&train, &h.dot(&k).dot(&h), 1e-12);
    close(&query, &reference_query(&k, &r, &groups), 1e-12);
    for group in [3, 5, 7] {
        for i in 0..groups.len() {
            let row_sum: f64 = (0..groups.len())
                .filter(|&j| groups[j] == group)
                .map(|j| train[[i, j]])
                .sum();
            let column_sum: f64 = (0..groups.len())
                .filter(|&j| groups[j] == group)
                .map(|j| train[[j, i]])
                .sum();
            assert!(row_sum.abs() < 1e-12 && column_sum.abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn queries_are_independent_and_singletons_contribute_to_reference() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let groups = [8, 8, 4, 4, 9];
    let centerer = GroupKernelCenterer::fit(&k, &groups)?;
    let alone = centerer.transform_query(&Matrix::from_shape_fn((1, 5), |(_, j)| r[[0, j]]))?;
    let combined = Matrix::from_shape_fn((3, 5), |(i, j)| match i {
        0 => r[[2, j]],
        1 => 1e8 * (j as f64 - 2.),
        _ => r[[0, j]],
    });
    let both = centerer.transform_query(&combined)?;
    assert_eq!(alone.row(0), both.row(2));
    assert_eq!(both.column(4).to_vec(), [0., 0., 0.]);
    let empty = centerer.transform_query(&Matrix::zeros((0, 5)))?;
    assert_eq!(empty.dim(), (0, 5));

    let mut changed = k.clone();
    changed[[4, 0]] += 10.;
    changed[[0, 4]] += 10.;
    let with_changed_singleton = GroupKernelCenterer::fit(&changed, &groups)?;
    let after = with_changed_singleton.transform_query(&r)?;
    close(&after, &reference_query(&changed, &r, &groups), 1e-12);
    assert_ne!(after, centerer.transform_query(&r)?);
    assert!(after.column(4).iter().all(|&v| v == 0.));
    Ok(())
}

#[test]
fn accepted_asymmetry_uses_averaged_training_entries() -> Result<()> {
    let k: Matrix = array![[4., 2. + 5e-13], [2., 3.]];
    let mean = k[[0, 1]].midpoint(k[[1, 0]]);
    let symmetric = array![[4., mean], [mean, 3.]];
    let query = array![[1., 5.]];
    let fitted = GroupKernelCenterer::fit(&k, &[1, 1])?;
    let exact = GroupKernelCenterer::fit(&symmetric, &[1, 1])?;
    close(
        &fitted.transform_training(&k)?,
        &exact.transform_training(&symmetric)?,
        0.,
    );
    close(
        &fitted.transform_query(&query)?,
        &exact.transform_query(&query)?,
        0.,
    );
    assert_eq!(fitted.column_mean(), exact.column_mean());
    Ok(())
}

#[test]
fn strided_inputs_match_standard_layout() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let groups = [8, 8, 4, 4, 9];
    let y = array![[1., 10.], [3., 12.], [2., -1.], [6., 5.], [20., 9.]];
    let strided_k = k.clone().reversed_axes();
    let strided_r = r.t().to_owned().reversed_axes();
    let strided_y = y.t().to_owned().reversed_axes();
    let standard = GroupKernelCenterer::fit(&k, &groups)?;
    let strided = GroupKernelCenterer::fit(&strided_k, &groups)?;
    close(
        &strided.transform_training(&strided_k)?,
        &standard.transform_training(&k)?,
        1e-12,
    );
    close(
        &strided.transform_query(&strided_r)?,
        &standard.transform_query(&r)?,
        1e-12,
    );
    close(
        &strided.transform_targets(&strided_y)?,
        &standard.transform_targets(&y)?,
        1e-12,
    );
    Ok(())
}

#[test]
fn targets_one_group_and_singletons_have_expected_behavior() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let targets = array![[1., 10.], [3., 12.], [2., -1.], [6., 5.], [20., 9.]];
    let groups = [8, 8, 4, 4, 9];
    let fitted = GroupKernelCenterer::fit(&k, &groups)?;
    close(
        &fitted.transform_targets(&targets)?,
        &projector(&groups).dot(&targets),
        1e-12,
    );
    assert_eq!(
        fitted.transform_targets(&Matrix::zeros((5, 0)))?.dim(),
        (5, 0)
    );

    let one_group = GroupKernelCenterer::fit(&k, &[0; 5])?;
    let global = KernelCenterer::fit(&k)?;
    close(
        &one_group.transform_training(&k)?,
        &global.transform(&k)?,
        1e-12,
    );
    close(
        &one_group.transform_query(&r)?,
        &global.transform(&r)?,
        1e-12,
    );
    let singletons = GroupKernelCenterer::fit(&k, &[0, 1, 2, 3, 4])?;
    assert!(singletons.transform_training(&k)?.iter().all(|&v| v == 0.));
    assert!(singletons.transform_query(&r)?.iter().all(|&v| v == 0.));
    assert!(
        singletons
            .transform_targets(&targets)?
            .iter()
            .all(|&v| v == 0.)
    );
    Ok(())
}

#[test]
fn rejects_bad_training_queries_targets_and_nonfinite_results() -> Result<()> {
    let (_, _, k, r) = linear_fixture();
    let groups = [8, 8, 4, 4, 9];
    assert!(GroupKernelCenterer::fit(&Matrix::zeros((0, 0)), &[] as &[usize]).is_err());
    assert!(GroupKernelCenterer::fit(&Matrix::zeros((2, 3)), &[1, 2]).is_err());
    assert!(GroupKernelCenterer::fit(&k, &[1, 2]).is_err());
    let mut invalid = k.clone();
    invalid[[0, 1]] += 0.1;
    assert!(GroupKernelCenterer::fit(&invalid, &groups).is_err());
    invalid = k.clone();
    invalid[[1, 1]] = f64::NAN;
    assert!(GroupKernelCenterer::fit(&invalid, &groups).is_err());
    invalid[[1, 1]] = f64::INFINITY;
    assert!(GroupKernelCenterer::fit(&invalid, &groups).is_err());
    let fitted = GroupKernelCenterer::fit(&k, &groups)?;
    assert!(fitted.transform_training(&invalid).is_err());
    assert!(fitted.transform_training(&Matrix::eye(4)).is_err());
    assert!(fitted.transform_query(&Matrix::zeros((1, 4))).is_err());
    assert!(
        fitted
            .transform_query(&array![[f64::NAN, 0., 0., 0., 0.]])
            .is_err()
    );
    assert!(fitted.transform_targets(&Matrix::zeros((4, 1))).is_err());
    assert!(
        fitted
            .transform_targets(&array![[0.], [0.], [f64::INFINITY], [0.], [0.]])
            .is_err()
    );
    let expected = fitted.transform_query(&r)?;
    let extreme = Matrix::from_elem((1, 5), -f64::MAX);
    let huge_fit = GroupKernelCenterer::fit(&Matrix::from_elem((5, 5), f64::MAX), &groups)?;
    assert!(huge_fit.transform_query(&extreme).is_err());
    assert_eq!(fitted.transform_query(&r)?, expected);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoint_keeps_sub_ulp_query_contrasts() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    let c = 2f64.powi(52);
    let k = array![[c, c], [c, c + 1.]];
    let fit = GroupKernelCenterer::fit(&k, &[0, 0])?;
    let restored: GroupKernelCenterer = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
    assert_eq!(restored.column_mean(), fit.column_mean());
    assert_eq!(
        restored.transform_query(&k)?,
        array![[0.25, -0.25], [-0.25, 0.25]]
    );
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoint_round_trip_and_corruption() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::Vector;
    let (_, _, k, r) = linear_fixture();
    let fitted = GroupKernelCenterer::fit(&k, &[8, 8, 4, 4, 9])?;
    let bytes = serde_json::to_vec(&fitted)?;
    let restored: GroupKernelCenterer = serde_json::from_slice(&bytes)?;
    close(
        &restored.transform_training(&k)?,
        &fitted.transform_training(&k)?,
        0.,
    );
    close(
        &restored.transform_query(&r)?,
        &fitted.transform_query(&r)?,
        0.,
    );
    let saved: serde_json::Value = serde_json::from_slice(&bytes)?;
    let mut old = saved.clone();
    old.as_object_mut().unwrap().remove("query_reference");
    let old: GroupKernelCenterer = serde_json::from_value(old)?;
    close(
        &old.transform_query(&r)?,
        &fitted.transform_query(&r)?,
        1e-12,
    );
    let mut bad = saved.clone();
    bad["query_reference"] = serde_json::to_value(Vector::zeros(2))?;
    assert!(serde_json::from_value::<GroupKernelCenterer>(bad).is_err());
    let mut bad = saved.clone();
    bad["group_index"] = serde_json::json!([0, 0, 7, 1, 2]);
    assert!(serde_json::from_value::<GroupKernelCenterer>(bad).is_err());
    let mut bad = saved.clone();
    bad["column_mean"] = serde_json::to_value(Vector::zeros(2))?;
    assert!(serde_json::from_value::<GroupKernelCenterer>(bad).is_err());
    let mut bad = saved;
    bad["group_size"] = serde_json::json!([2, 2, 1]);
    assert!(serde_json::from_value::<GroupKernelCenterer>(bad).is_err());
    Ok(())
}
