use sklearn_rust::{
    Matrix, Result, array,
    metrics::pairwise::{
        AssignmentGoal::{Maximize, Minimize},
        linear_sum_assignment,
    },
};

fn brute(x: &Matrix, row: usize, used: usize) -> f64 {
    if row == x.nrows() {
        return 0.;
    }
    (0..x.ncols())
        .filter(|&j| used & (1 << j) == 0)
        .map(|j| x[[row, j]] + brute(x, row + 1, used | (1 << j)))
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn exhaustive_signed_rectangles_and_transposes() -> Result<()> {
    let mut checked = 0;
    for n in 1..=3 {
        for m in 1..=3 {
            for bits in 0..1usize << (n * m) {
                let x = Matrix::from_shape_fn((n, m), |(i, j)| {
                    if bits & (1 << (i * m + j)) == 0 {
                        -2.
                    } else {
                        1.
                    }
                });
                let t = x.clone().reversed_axes();
                let expected = brute(if n <= m { &x } else { &t }, 0, 0);
                for scores in [&x, &t] {
                    let pairs = linear_sum_assignment(scores, Maximize)?;
                    assert_eq!(pairs.len(), n.min(m));
                    assert!(pairs.windows(2).all(|p| p[0].0 < p[1].0));
                    let mut used = vec![false; scores.ncols()];
                    for &(_, j) in &pairs {
                        assert!(!std::mem::replace(&mut used[j], true));
                    }
                    assert_eq!(pairs.iter().map(|&ij| scores[ij]).sum::<f64>(), expected);
                    assert_eq!(pairs, linear_sum_assignment(&(-scores), Minimize)?);
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 682);
    Ok(())
}

#[test]
fn greedy_conflict_and_ties() -> Result<()> {
    let x = array![[0.9, 0.8, 0.3], [0.89, 0.1, 0.2]];
    assert_eq!(linear_sum_assignment(&x, Maximize)?, [(0, 1), (1, 0)]);
    assert_eq!(linear_sum_assignment(&x, Minimize)?, [(0, 2), (1, 1)]);
    for shape in [(2, 3), (2, 2), (3, 2)] {
        let constant = Matrix::from_elem(shape, -1.);
        for goal in [Minimize, Maximize] {
            assert_eq!(linear_sum_assignment(&constant, goal)?, [(0, 0), (1, 1)]);
        }
    }
    assert_eq!(
        linear_sum_assignment(&array![[-3., -1., -1.]], Maximize)?,
        [(0, 1)]
    );
    Ok(())
}

#[test]
fn close_scores_and_wide_exponents() -> Result<()> {
    for (large, small) in [(1., 1.0_f64), (f64::MAX, 0.), (f64::MAX, 1.)] {
        let x = array![[large, large], [small.next_up(), small]];
        assert_eq!(linear_sum_assignment(&x, Maximize)?, [(0, 1), (1, 0)]);
        assert_eq!(linear_sum_assignment(&x, Minimize)?, [(0, 0), (1, 1)]);
    }
    let h = f64::MAX;
    let x = array![[h, h, -h], [h, h, -h], [-h, -h, h]];
    assert_eq!(
        linear_sum_assignment(&x, Maximize)?,
        [(0, 0), (1, 1), (2, 2)]
    );
    Ok(())
}

#[test]
fn empty_and_invalid_scores() -> Result<()> {
    for shape in [(0, 0), (0, 4), (3, 0)] {
        assert!(linear_sum_assignment(&Matrix::zeros(shape), Minimize)?.is_empty());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(linear_sum_assignment(&array![[0., bad]], Maximize).is_err());
    }
    Ok(())
}
