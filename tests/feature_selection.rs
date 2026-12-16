use ndarray::s;
use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    feature_selection::*,
};

#[test]
fn dense_masks_preserve_order_across_layouts_and_a_short_last_block() -> Result<()> {
    let padded = Matrix::from_shape_fn((8195, 18), |(i, j)| match j {
        17 => f64::NAN,
        0 => -0.,
        _ => (i * 17 + j) as f64,
    })
    .slice_move(s![.., ..17]);
    let packed = padded.as_standard_layout().into_owned();
    let transposed = packed.t().as_standard_layout().into_owned().reversed_axes();
    let mask = FeatureSelection {
        indices: vec![16, 0, 7, 7, 1],
        ranking: vec![1; 17],
        cv_scores: vec![],
    };
    for x in [
        packed.clone(),
        padded.slice_move(s![..;-1, ..]),
        transposed,
        packed.slice_move(s![.., ..;-1]),
    ] {
        let selected = mask.transform(&x)?;
        let expected = x.select(Axis(1), &mask.indices);
        assert_eq!(selected.dim(), expected.dim());
        assert!(
            selected
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}

#[test]
fn discarded_columns_are_validated_even_when_the_mask_is_empty() -> Result<()> {
    let mut mask = GenericUnivariateSelect::KBest(1).select(Vector::ones(9), Vector::ones(9))?;
    let mut held = Matrix::zeros((16_385, 10)).slice_move(s![.., ..9]);
    let rows = held.nrows();
    mask.indices = vec![3];
    held[[rows - 1, 0]] = f64::INFINITY;
    assert!(mask.transform(&held).is_err());
    mask.indices.clear();
    assert!(mask.transform(&held).is_err());
    held[[rows - 1, 0]] = 4.;
    assert_eq!(mask.transform(&held)?.dim(), (rows, 0));
    Ok(())
}

#[test]
fn out_of_range_public_indices_return_errors() -> Result<()> {
    let held = Matrix::ones((2, 9));
    let mut mask = GenericUnivariateSelect::KBest(1).select(Vector::ones(9), Vector::ones(9))?;
    mask.indices = vec![9];
    assert!(mask.transform(&held).is_err());
    assert!(
        mask.transform_sparse(&Features::Dense(&held).to_csr()?)
            .is_err()
    );
    assert!(mask.inverse_transform(&Matrix::ones((2, 1))).is_err());
    let sparse = Features::from(&held).to_csr()?;
    // Even a full-width mask must be checked before taking the clone shortcut.
    for indices in [
        vec![9],
        vec![2, 2],
        vec![3, 0],
        vec![0, 1, 2, 3, 4, 5, 6, 8, 7],
    ] {
        mask.indices = indices;
        let z = Features::from(&Matrix::ones((2, mask.indices.len()))).to_csr()?;
        assert!(mask.transform_sparse(&sparse).is_err());
        assert!(mask.inverse_transform_sparse(&z).is_err());
    }
    let malformed = FeatureSelection {
        indices: vec![usize::MAX],
        ranking: vec![1; 9],
        cv_scores: vec![],
    };
    assert!(malformed.transform(&held).is_err());
    Ok(())
}

#[test]
fn sparse_masks_preserve_row_boundaries_and_stored_values() -> Result<()> {
    let values = [-0., 1., 2., -3., 0., 5., 6., -7., -0.];
    for layout in 0_u16..1 << 9 {
        let stored = |cell: usize| layout & (1 << cell) != 0;
        let cells = (0..9).filter(|&cell| stored(cell));
        let input = CsrMatrix::new(
            (3, 3),
            (0..=3)
                .map(|i| (layout & ((1 << (3 * i)) - 1)).count_ones() as usize)
                .collect(),
            cells.clone().map(|cell| cell % 3).collect(),
            cells.map(|cell| values[cell]).collect(),
        )?;
        for mask in 0..8 {
            let indices: Vec<_> = (0..3).filter(|j| mask & (1 << j) != 0).collect();
            let selection = Selected {
                indices,
                scores: Vector::zeros(3),
                pvalues: Vector::ones(3),
            };
            if mask == 0 {
                assert!(selection.transform_sparse(&input).is_err());
                continue;
            }
            let selected = selection.transform_sparse(&input)?;
            let restored = selection.inverse_transform_sparse(&selected)?;
            assert_eq!(selected.shape(), (3, selection.indices.len()));
            assert_eq!(restored.shape(), input.shape());

            // Gather requested cells directly. Dense equality would miss a
            // dropped stored zero or a change to its sign.
            let mut offsets = vec![0];
            let mut compact = Vec::new();
            let mut original = Vec::new();
            let mut bits = Vec::new();
            for i in 0..3 {
                for (to, &from) in selection.indices.iter().enumerate() {
                    let cell = 3 * i + from;
                    if stored(cell) {
                        compact.push(to);
                        original.push(from);
                        bits.push(values[cell].to_bits());
                    }
                }
                offsets.push(bits.len());
            }
            for (matrix, expected) in [(selected, compact), (restored, original)] {
                let (starts, columns, data) = matrix.into_parts();
                assert_eq!(starts, offsets, "layout={layout} mask={mask}");
                assert_eq!(columns, expected, "layout={layout} mask={mask}");
                assert_eq!(
                    data.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                    bits,
                    "layout={layout} mask={mask}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn anova_and_chi_square_use_distinct_evidence() -> Result<()> {
    let x = array![[0., 1., 0.], [2., 3., 0.], [4., 1., 0.], [6., 3., 0.]];
    let y = array![5, 5, 11, 11];
    let sparse = Features::Dense(&x).to_csr()?;
    let model = SelectKBest(1).fit(&sparse, &y, f_classif)?;
    // Class means 1 and 5; SS_between=16, SS_within=4, df=(1,2).
    assert_eq!(model.scores[0], 8.);
    assert!((model.pvalues[0] - 0.10557280900008414).abs() < 1e-13);
    assert!(model.scores[2].is_nan());
    assert_eq!(model.indices, [0]);
    assert_eq!(
        model.transform_sparse(&sparse)?.to_dense(),
        model.transform(&x)?
    );
    assert_eq!(
        model.inverse_transform(&array![[9.]])?,
        array![[9., 0., 0.]]
    );
    let (s, p) = chi2(&x, &y)?;
    // The two observed class totals are 2 and 10 (expected 6 each).
    assert!((s[0] - 16. / 3.).abs() < 1e-13);
    assert!((p[0] - 0.020921335337794014).abs() < 1e-13);
    assert_eq!(p[1], 1.);
    assert!(p[2].is_nan());
    assert!(chi2(&(-x), &y).is_err());
    Ok(())
}

#[test]
fn sparse_regression_includes_implicit_zeros_and_intercept() -> Result<()> {
    let y = array![0., 1., 2., 3., 4.];
    let x = array![
        [0., 0., 1.],
        [-1., 0., 1.],
        [-2., 0., 1.],
        [-3., 0., 1.],
        [-4., 1., 1.]
    ];
    let s = Features::Dense(&x).to_csr()?;
    let r = r_regression(&s, &y)?;
    assert_eq!(r[0], -1.);
    assert!((r[1] - 0.5_f64.sqrt()).abs() < 1e-14);
    assert_eq!(r[2], 0.);
    let selected = SelectFpr(0.2).fit(&x, &y, f_regression)?;
    assert_eq!(selected.indices, [0, 1]);
    assert_eq!(selected.scores[0], f64::MAX);
    assert!((selected.scores[1] - 3.).abs() < 1e-12);
    assert_eq!(selected.pvalues[2], 1.);
    assert_eq!(SelectFwe(0.2).fit(&s, &y, f_regression)?.indices, [0]);
    Ok(())
}

#[test]
fn multiple_testing_step_up_and_tie_policies() -> Result<()> {
    let x = array![[0., 0., 0., 0., 0.]];
    let stats = |_: &_, _: &()| {
        Ok((
            array![4., 4., 1., 4., 0.],
            array![0.04, 0.014, 0.015, 0.03, f64::NAN],
        ))
    };
    // First rank fails 0.01, but the second passes 0.02, as do ranks 3 and 4.
    assert_eq!(SelectFdr(0.05).fit(&x, &(), stats)?.indices, [0, 1, 2, 3]);
    assert_eq!(SelectKBest(2).fit(&x, &(), stats)?.indices, [1, 3]);
    assert_eq!(SelectPercentile(40.).fit(&x, &(), stats)?.indices, [0, 1]);
    let empty = SelectFwe(0.05).fit(&x, &(), stats)?;
    assert_eq!(empty.transform(&x)?.dim(), (1, 0));
    assert_eq!(empty.inverse_transform(&empty.transform(&x)?)?, x);
    assert!(SelectFdr(f64::NAN).fit(&x, &(), stats).is_err());
    Ok(())
}

#[test]
fn false_discoveries_use_the_original_denominator_and_inclusive_bound() -> Result<()> {
    let selected = |alpha, p: Vector| {
        GenericUnivariateSelect::Fdr(alpha)
            .select(Vector::ones(p.len()), p)
            .map(|model| model.indices)
    };
    let alpha = 0.05_f64;
    for last in [alpha.next_down(), alpha] {
        assert_eq!(selected(alpha, array![last, 0.01, 0.02])?, [0, 1, 2]);
    }
    assert_eq!(
        selected(alpha, array![alpha.next_up(), 0.01, 0.02])?,
        [1, 2]
    );
    // The first rank fails, but the second admits both tied values.
    // Omitting the undefined test from the denominator would admit 0.04 too.
    assert_eq!(selected(alpha, array![0.02, f64::NAN, 0.04, 0.02])?, [0, 3]);
    assert_eq!(selected(0., array![-0., 0., f64::NAN, 1.])?, [0, 1]);
    assert_eq!(selected(1., array![1., 0.9, 0.9])?, [0, 1, 2]);
    assert!(selected(1., array![f64::NAN])?.is_empty());
    assert!(selected(0.05, array![1., f64::INFINITY]).is_err());
    assert!(selected(0.05, array![0., -0.5]).is_err());
    Ok(())
}

#[test]
fn false_discovery_staircase_preserves_original_column_order() -> Result<()> {
    // Ranks 1..=9 pass together at 9. Every larger p-value is halfway
    // between its own threshold and the next one. Counting at rank k
    // therefore removes only one test per pass until rank 9.
    let p = Vector::from_shape_fn(256, |i| {
        let rank = 1 + ((i / 2) * 37) % 128;
        if i % 2 != 0 {
            -1.
        } else if rank <= 9 {
            9. / 256.
        } else {
            (rank as f64 + 0.5) / 256.
        }
    })
    .slice_move(s![..;2]);
    let fit = GenericUnivariateSelect::Fdr(0.5).select(Vector::ones(128), p)?;
    assert_eq!(fit.indices, [0, 7, 14, 45, 52, 59, 90, 97, 104]);
    Ok(())
}

// Rank every defined test once, without recounting or discarding candidates.
// Recover the selected columns from the sorted prefix, not a cutoff scan.
fn check_test_family(p: &Vector, alpha: f64) -> Result<usize> {
    use GenericUnivariateSelect::{Fdr, Fpr, Fwe};
    let mut order: Vec<_> = (0..p.len()).filter(|&i| !p[i].is_nan()).collect();
    order.sort_by(|&i, &j| p[i].total_cmp(&p[j]));
    let step = alpha / p.len() as f64;
    let mut best = 0;
    for (i, &column) in order.iter().enumerate() {
        if p[column] <= step * (i + 1) as f64 {
            best = i + 1;
        }
    }
    for (rule, size) in [
        (Fdr(alpha), best),
        (Fpr(alpha), order.partition_point(|&i| p[i] < alpha)),
        (Fwe(alpha), order.partition_point(|&i| p[i] < step)),
    ] {
        let mut expected = order[..size].to_vec();
        expected.sort_unstable();
        let selected = rule.select(Vector::ones(p.len()), p.clone())?;
        assert_eq!(selected.indices, expected, "{rule:?} p={p:?}");
    }
    Ok(best)
}

#[test]
fn all_four_test_families_at_and_beside_each_rank_boundary() -> Result<()> {
    for alpha in [0.05_f64, 0.5] {
        let mut grid = vec![-0., f64::NAN];
        for rank in 1..=4 {
            let bound = (alpha / 4.) * rank as f64;
            grid.extend([bound.next_down(), bound, bound.next_up()]);
        }
        for mut code in 0..grid.len().pow(4) {
            let p = Vector::from_shape_fn(4, |_| {
                let v = grid[code % grid.len()];
                code /= grid.len();
                v
            });
            check_test_family(&p, alpha)?;
        }
    }
    Ok(())
}

#[test]
fn step_up_matches_full_ranks_on_both_sides_of_the_recount_limit() -> Result<()> {
    // The undefined last rank drops on pass one. Each subsequent pass
    // removes just one value until it reaches the tie, or zero. Include
    // a fixed point on pass eight and a fallback with no passing rank.
    for width in 8..=33 {
        for kept in 0..width {
            for alpha in [0.05_f64, 0.5] {
                let step = alpha / width as f64;
                let p = Vector::from_shape_fn(width, |i| {
                    let r = (i + width / 2) % width + 1;
                    if r == width {
                        f64::NAN
                    } else if r <= kept {
                        step * kept as f64
                    } else {
                        (step * r as f64).next_up()
                    }
                })
                .slice_move(s![..;-1]);
                assert_eq!(check_test_family(&p, alpha)?, kept);
            }
        }
    }
    Ok(())
}

#[test]
fn rank_ties_use_feature_order_without_rewriting_scores() -> Result<()> {
    let missing = f64::from_bits(0x7ff8_0000_0000_0001);
    let scores = array![missing, 9., f64::MIN, 9., 0., 9., -0., 9., 1.].slice_move(s![..;2]);
    let bits = scores.mapv(f64::to_bits);
    for (rule, expected) in [
        (GenericUnivariateSelect::KBest(2), vec![3, 4]),
        (GenericUnivariateSelect::KBest(4), vec![1, 2, 3, 4]),
        (GenericUnivariateSelect::KBest(0), vec![]),
        (GenericUnivariateSelect::KBest(10), vec![0, 1, 2, 3, 4]),
        (GenericUnivariateSelect::Percentile(50.), vec![2, 4]),
        (GenericUnivariateSelect::Percentile(80.), vec![0, 2, 3, 4]),
        (GenericUnivariateSelect::Percentile(0.), vec![]),
        (
            GenericUnivariateSelect::Percentile(100.),
            vec![0, 1, 2, 3, 4],
        ),
    ] {
        let fit = rule.select(scores.clone(), Vector::ones(5))?;
        assert_eq!(fit.indices, expected, "{rule:?}");
        assert_eq!(fit.scores.mapv(f64::to_bits), bits);
    }
    Ok(())
}

#[test]
fn percentile_interpolation_can_create_an_endpoint_tie() -> Result<()> {
    let select = |q, scores: Vector| {
        let p = Vector::ones(scores.len());
        GenericUnivariateSelect::Percentile(q)
            .select(scores, p)
            .map(|s| s.indices)
    };
    let next = 1_f64.next_up();
    assert!(select(25., array![1., next])?.is_empty());
    assert_eq!(select(25., array![1., 2.])?, [1]);
    assert_eq!(select(15., array![1., 1., 1., 1., next])?, [0, 1, 2, 4]);
    for bad in [-1., 101., f64::NAN, f64::INFINITY] {
        assert!(select(bad, array![1., 2.]).is_err());
    }
    Ok(())
}

#[test]
fn narrow_top_k_keeps_late_ties_and_replaces_a_full_shortlist() -> Result<()> {
    let top = |scores: Vector| {
        let p = Vector::ones(scores.len());
        GenericUnivariateSelect::KBest(10)
            .select(scores, p)
            .map(|s| s.indices)
    };
    for n in [639, 640, 641, 4097] {
        // The reverse scan repeatedly replaces all its candidates.
        let descending = Vector::from_shape_fn(n, |i| (n - i) as f64);
        assert_eq!(top(descending)?, (0..10).collect::<Vec<_>>());
        let zero = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 0. } else { -0. });
        assert_eq!(top(zero)?, (n - 10..n).collect::<Vec<_>>());
        let mut missing = Vector::from_elem(n, f64::NEG_INFINITY);
        missing[2] = f64::NAN;
        missing[3] = f64::MIN;
        let expected: Vec<_> = [2, 3].into_iter().chain(n - 8..n).collect();
        assert_eq!(top(missing)?, expected);
    }
    Ok(())
}

#[test]
fn tie_quotas_cross_every_position_of_the_last_mask_word() -> Result<()> {
    // The fractional extra 1/16 keeps the floored quota at k and puts
    // both interpolation endpoints in the signed-zero plateau.
    for width in 64..96 {
        for offset in 0..8 {
            let scores = Vector::from_shape_fn(width, |i| match (i + offset) % 8 {
                7 => 1.,
                6 => -1.,
                5 => f64::NAN,
                1 | 3 => -0.,
                _ => 0.,
            });
            let above = scores.iter().filter(|&&v| v > 0.).count();
            let equal = scores.iter().filter(|&&v| v == 0.).count();
            let fit = |rule: GenericUnivariateSelect| {
                rule.select(scores.clone(), Vector::ones(width))
                    .map(|s| s.indices)
            };
            // Compare with a stable full ranking in each tie direction.
            let mut early: Vec<_> = (0..width).collect();
            let mut late: Vec<_> = (0..width).rev().collect();
            for ids in [&mut early, &mut late] {
                ids.sort_by_key(|&j| {
                    if scores[j] > 0. {
                        0
                    } else if scores[j] == 0. {
                        1
                    } else {
                        2
                    }
                });
            }
            for k in above + 1..above + equal {
                let percent = (k as f64 + 0.0625) * 100. / width as f64;
                for (rule, order) in [
                    (GenericUnivariateSelect::KBest(k), &late),
                    (GenericUnivariateSelect::Percentile(percent), &early),
                ] {
                    let mut expected = order[..k].to_vec();
                    expected.sort_unstable();
                    assert_eq!(
                        fit(rule)?,
                        expected,
                        "{rule:?}, width={width}, offset={offset}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn wide_top_k_recovers_ties_in_input_order_across_blocks() -> Result<()> {
    let n = 163_841;
    let k = 16_384;
    // With 65,536 slots and 16,384 retained, the fourth block is one
    // reading long. Padding and the physical order must be irrelevant.
    let mut scores = Vector::from_elem(2 * n, f64::INFINITY).slice_move(s![..;-2]);
    scores.fill(-0.);
    scores[0] = 2.;
    scores[49_152] = 1.;
    scores[n - 2] = f64::NAN;
    scores[n - 1] = 3.;
    let fit = GenericUnivariateSelect::KBest(k).select(scores, Vector::ones(n))?;
    let expected: Vec<_> = [0, 49_152]
        .into_iter()
        .chain(n - k + 1..n - 2)
        .chain([n - 1])
        .collect();
    assert_eq!(fit.indices, expected);
    Ok(())
}
