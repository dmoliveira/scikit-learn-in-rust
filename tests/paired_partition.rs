use sklearn_rust::{Result, Vector, array, metrics::PairedRegressionBootstrap};
use std::cmp::Ordering::{Equal, Greater, Less};

#[test]
fn all_partitions_match_direct_row_losses_and_swapped_sides() -> Result<()> {
    let ids = [11, 11, 17, 29, 58, 79];
    let a = array![3., 4., 0., 1., 2., 0.];
    let b = array![0., 0., 4., 1., 0., 2.];
    let y = Vector::zeros(6);
    let plan = PairedRegressionBootstrap::new(&y, &a, &b, &ids)?;
    let reversed = PairedRegressionBootstrap::new(
        &y,
        &Vector::from_iter(a.iter().rev().copied()),
        &Vector::from_iter(b.iter().rev().copied()),
        &ids.into_iter().rev().collect::<Vec<_>>(),
    )?;
    let mut counts = [0; 3];
    for (i, &left) in plan.groups().iter().enumerate() {
        let omit = plan.paired_partition(&[left])?.complement;
        let change = plan.leave_one_out(left)?;
        assert_eq!(
            (omit.mae, omit.rmse, omit.mse),
            (change.mae, change.rmse, plan.leave_one_out_mse(left)?)
        );
        for &right in &plan.groups()[i + 1..] {
            let keys = [left, right];
            let rest = plan
                .groups()
                .iter()
                .copied()
                .filter(|v| !keys.contains(v))
                .collect::<Vec<_>>();
            let p = plan.paired_partition(&keys)?;
            assert_eq!(p, reversed.paired_partition(&[right, left])?);
            let q = plan.paired_partition(&rest)?;
            assert_eq!((p.selected, p.complement), (q.complement, q.selected));
            for (side, set) in [
                (p.selected, keys.as_slice()),
                (p.complement, rest.as_slice()),
            ] {
                let rows: Vec<_> = (0..ids.len()).filter(|&j| set.contains(&ids[j])).collect();
                let n = rows.len() as f64;
                let square = |v: &Vector| rows.iter().map(|&j| v[j] * v[j]).sum::<f64>();
                let (u, v) = (square(&a), square(&b));
                assert_eq!((side.groups, side.rows), (set.len(), rows.len()));
                assert_eq!(side.squared_order, u.partial_cmp(&v).unwrap());
                assert_eq!(side.mse, (u - v) / n);
                assert_eq!(side.mae, rows.iter().map(|&j| a[j] - b[j]).sum::<f64>() / n);
                assert!((side.rmse - ((u / n).sqrt() - (v / n).sqrt())).abs() < 1e-14);
            }
            counts[match (p.selected.squared_order, p.complement.squared_order) {
                (Equal, _) | (_, Equal) => 0,
                (Greater, Less) | (Less, Greater) => 1,
                _ => 2,
            }] += 1;
        }
    }
    assert_eq!(counts, [2, 7, 1]);
    Ok(())
}

#[test]
fn exact_order_survives_equal_rounded_roots_and_underflow() -> Result<()> {
    let tiny = f64::from_bits(1);
    let h = f64::MAX;
    let plan = PairedRegressionBootstrap::new(
        &Vector::zeros(4),
        &array![h, 1., 0., 1.],
        &array![h, 0., tiny, 1.],
        &[5, 5, usize::MAX, 9],
    )?;
    let p = plan.paired_partition(&[5])?;
    assert_eq!(p.selected.squared_order, Greater);
    assert_eq!(p.selected.mse, 0.5);
    assert!(p.selected.rmse > 0.);
    assert_eq!(p.complement.squared_order, Less);
    assert_eq!((p.complement.mse, p.complement.rmse), (0., 0.));
    assert_eq!(plan.paired_partition(&[9])?.selected.squared_order, Equal);
    Ok(())
}

#[test]
fn reject_bad_subsets_and_keep_draw_validation() -> Result<()> {
    let y = Vector::zeros(3);
    let plan = PairedRegressionBootstrap::new(&y, &y, &y, &[1, 5, 9])?;
    for keys in [&[][..], &[1, 5, 9], &[1, 1], &[1, 8]] {
        assert!(plan.paired_partition(keys).is_err());
    }
    assert!(plan.difference(&[1, 0, 1]).is_err());
    assert!(plan.paired_partition(&[1, 9]).is_ok());
    let overflow = PairedRegressionBootstrap::new(&y, &array![f64::MAX, 0., 0.], &y, &[1, 5, 9])?;
    assert!(overflow.paired_partition(&[5]).is_err());
    Ok(())
}
