use sklearn_rust::{
    Labels, Result, Vector,
    metrics::{roc_auc_score, roc_auc_transitions},
};

#[test]
fn offsetting_changes_and_signed_zeros() -> Result<()> {
    let y = [1, 1, 0, 0];
    let a = [1., 3., 0., 2.];
    let table = |b: &[f64]| roc_auc_transitions(&y, &a, b).map(|r| r.counts);
    assert_eq!(table(&[3., 1., 0., 2.])?, [[0, 0, 1], [0, 0, 0], [1, 0, 2]]);
    assert_eq!(table(&a)?, [[1, 0, 0], [0, 0, 0], [0, 0, 3]]);
    assert_eq!(
        table(&[-0., 0., 0., 0.])?,
        [[0, 1, 0], [0, 0, 0], [0, 3, 0]]
    );
    let changes = roc_auc_transitions(&[1, 0, 0], &[-0., 1., 0.], &[2., 1., 0.])?;
    assert_eq!(changes.counts, [[0, 0, 1], [0, 0, 1], [0, 0, 0]]);
    Ok(())
}

#[test]
fn seeded_tables_match_pairs_and_reconstruct_both_aucs() -> Result<()> {
    let mut state = 1092_u32;
    let mut draw = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as usize
    };
    let values = [-f64::MAX, -1., -0., 0., f64::from_bits(1), 1., f64::MAX];
    for n in 2..=64 {
        for _ in 0..8 {
            let mut y = vec![7; n];
            y[0] = usize::MAX;
            for v in &mut y[2..] {
                if draw().is_multiple_of(3) {
                    *v = usize::MAX;
                }
            }
            let mut scores = || {
                (0..n)
                    .map(|_| values[draw() % values.len()])
                    .collect::<Vec<_>>()
            };
            let (mut a, mut b) = (scores(), scores());
            let mut expected = [[0u128; 3]; 3];
            for i in 0..n {
                for j in 0..n {
                    if y[i] > y[j] {
                        let bin = |v: &[f64]| usize::from(v[i] >= v[j]) + usize::from(v[i] > v[j]);
                        expected[bin(&a)][bin(&b)] += 1;
                    }
                }
            }
            let report = roc_auc_transitions(&y, &a, &b)?;
            assert_eq!(report.counts, expected);
            assert_eq!(report.negatives, y.iter().filter(|&&v| v == 7).count());
            assert_eq!(report.positives, n - report.negatives);
            let pairs = report.positives * report.negatives;
            assert_eq!(expected.iter().flatten().sum::<u128>(), pairs as u128);
            let swapped = roc_auc_transitions(&y, &b, &a)?;
            for (i, row) in expected.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    assert_eq!(swapped.counts[j][i], value);
                }
            }
            for (counts, s) in [(expected, &a), (swapped.counts, &b)] {
                let totals = counts.map(|row| row.iter().sum::<u128>());
                let auc = (totals[1] + 2 * totals[2]) as f64 / (2 * pairs) as f64;
                assert_eq!(
                    auc,
                    roc_auc_score(&Labels::from(y.clone()), &Vector::from(s.clone()))?
                );
            }
            for i in (1..n).rev() {
                let j = draw() % (i + 1);
                y.swap(i, j);
                a.swap(i, j);
                b.swap(i, j);
            }
            assert_eq!(roc_auc_transitions(&y, &a, &b)?, report);
        }
    }
    Ok(())
}

#[test]
fn ten_billion_pairs_use_linear_storage() -> Result<()> {
    let y: Vec<_> = (0..200_000).map(|i| i % 2).collect();
    let a: Vec<_> = (0..200_000).map(f64::from).collect();
    let b: Vec<_> = a.iter().map(|&x| -x).collect();
    let report = roc_auc_transitions(&y, &a, &b)?;
    assert_eq!(
        report.counts,
        [[0, 0, 4_999_950_000], [0, 0, 0], [5_000_050_000, 0, 0]]
    );
    Ok(())
}

#[test]
fn invalid_inputs_match_roc_requirements() {
    for y in [&[][..], &[0, 0], &[0, 1, 2]] {
        let scores = vec![0.; y.len()];
        assert!(roc_auc_transitions(y, &scores, &scores).is_err());
    }
    for bad in [
        &[0.][..],
        &[0., f64::NAN],
        &[f64::INFINITY, 1.],
        &[0., f64::NEG_INFINITY],
    ] {
        assert!(roc_auc_transitions(&[1, 0], bad, &[0., 1.]).is_err());
        assert!(roc_auc_transitions(&[1, 0], &[0., 1.], bad).is_err());
    }
}
