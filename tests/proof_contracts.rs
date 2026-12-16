//! Generated small integer checks at the boundary of three Lean statements.
//! These also execute the floating-point code, which the integer proofs do not.
use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{Lasso, RidgeStats},
    neighbors::NearestNeighbors,
};

#[test]
fn coordinate_minimum_and_its_active_constraint() -> Result<()> {
    // X=[1], no intercept: a=1 and b=y. The optimum is integral here.
    for b in -9i64..=9 {
        for t in 1i64..=5 {
            let w = b.signum() * (b.abs() - t).max(0);
            let residual = b - w;
            assert!(residual.abs() <= t && residual * w == t * w.abs());
            let loss = |x: i64| x * x - 2 * b * x + 2 * t * x.abs();
            for x in -12..=12 {
                assert!(loss(w) <= loss(x));
            }
            for scale in [1., 2f64.powi(-80), 2f64.powi(80)] {
                let fit = Lasso::new()
                    .with_fit_intercept(false)
                    .with_alpha(t as f64 * scale)
                    .fit(&array![[1.]], &array![b as f64 * scale])?;
                assert_eq!(fit.coef[0] / scale, w as f64);
            }
        }
    }
    // Drop the active equality: a=b=t=w=1 satisfies the residual bound
    // but loss(1)=1 exceeds loss(0)=0.
    let loss = |x: i64| x * x - 2 * x + 2 * x.abs();
    assert!(loss(1) > loss(0));
    Ok(())
}

#[test]
fn cutoff_safe_needs_the_earlier_row_id_at_a_tie() -> Result<()> {
    // 13 columns and nine queries exercise the eight-lane scan and its tail.
    let train = Matrix::from_shape_fn(
        (45, 13),
        |(i, j)| {
            if j == 0 { (i % 7) as f64 - 3. } else { 0. }
        },
    );
    let query = Matrix::from_shape_fn((9, 13), |(i, j)| if j == 0 { i as f64 - 4. } else { 0. });
    for scale in [1., 1e-200, 1e200] {
        let index = NearestNeighbors::new().fit(&(&train * scale))?;
        for k in [1, 3, 5, 10] {
            for (i, edges) in index
                .kneighbors(Some(&(&query * scale)), Some(k))?
                .iter()
                .enumerate()
            {
                let mut sorted: Vec<_> = (0..train.nrows())
                    .map(|j| {
                        let d = (train[[j, 0]] * scale - query[[i, 0]] * scale).abs();
                        (j, d)
                    })
                    .collect();
                sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                assert_eq!(edges, &sorted[..k]);
            }
        }
    }
    // (distance, ID): a later visit can still be an earlier ID.
    let kept = (1, 1);
    let candidate = (1, 0);
    assert!(candidate.0 >= kept.0 && candidate < kept);
    Ok(())
}

#[test]
fn centered_merge_matches_a_cleared_denominator() -> Result<()> {
    for a in 1i64..=4 {
        for b in 1i64..=4 {
            for (x, y, u, v) in [(0, 1, 0, 1), (2, -3, 4, 7), (3, 3, 5, -1), (-1, 2, 8, 2)] {
                let n = a + b;
                let cross = n * (a * x * u + b * y * v) - (a * x + b * y) * (a * u + b * v);
                assert_eq!(cross, a * b * (y - x) * (v - u));
                let slope = cross as f64 / (n + a * b * (y - x) * (y - x)) as f64;
                for offset in [0., 1e12] {
                    let shard = |count: i64, value: i64, target: i64| {
                        RidgeStats::from_batch(
                            &Matrix::from_elem((count as usize, 1), value as f64 + offset),
                            &Vector::from_elem(count as usize, target as f64),
                        )
                    };
                    let mut combined = shard(a, x, u)?;
                    combined.merge(&shard(b, y, v)?)?;
                    assert!((combined.solve(1.)?.coef[0] - slope).abs() < 1e-12);
                }
            }
        }
    }
    // A representability assumption is needed for the implementation:
    // 10^16 and 10^16+1 are distinct integers but identical f64 inputs.
    let rounded = array![[1e16], [1e16 + 1.]];
    let fit = RidgeStats::from_batch(&rounded, &array![0., 1.])?.solve(1.)?;
    assert_eq!(fit.coef[0], 0.);
    Ok(())
}
