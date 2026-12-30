use super::{PairedRegressionBootstrap as Plan, RegressionChange};
use crate::{Vector, array, mt19937::Mt19937};

const ITEMS: [usize; 4] = [2, 17, 97, 42000];
const IDS: [usize; 10] = [2, 17, 17, 17, 42000, 42000, 97, 97, 97, 97];

fn readings() -> [Vector; 3] {
    let y = Vector::from_shape_fn(10, |i| i as f64 - 5.);
    let sign = Vector::from_shape_fn(10, |i| if i % 2 == 0 { 1. } else { -1. });
    let a = &y + &sign * array![6., 1., 1., 1., 2., 3., 1., 1., 1., 1.];
    let b = &y - &sign * array![2., 2., 2., 2., 1.5, 2., 0., 0., 0., 3.];
    [y, a, b]
}

// Explicitly duplicate the selected rows. Compute each model's losses
// independently on the resulting sample, including its variable denominator.
fn expanded(data: &[Vector; 3], draw: &[usize]) -> ([f64; 2], f64) {
    let [y, a, b] = data;
    let mut sample = Vec::new();
    for &g in draw {
        for (i, &key) in IDS.iter().enumerate() {
            if key == ITEMS[g] {
                sample.push([y[i], a[i], b[i]]);
            }
        }
    }
    let n = sample.len() as f64;
    let loss = |k: usize| {
        let errors = sample.iter().map(|r| r[0] - r[k]);
        let mae = errors.clone().map(f64::abs).sum::<f64>() / n;
        let mse = errors.map(|e| e * e).sum::<f64>() / n;
        (mae, mse)
    };
    let (ma, sa) = loss(1);
    let (mb, sb) = loss(2);
    ([ma - mb, sa.sqrt() - sb.sqrt()], sa - sb)
}

fn close(got: RegressionChange, [mae, rmse]: [f64; 2]) {
    assert!((got.mae - mae).abs() < 1e-14, "{got:?} vs {mae}");
    assert!((got.rmse - rmse).abs() < 1e-14, "{got:?} vs {rmse}");
}

#[test]
fn all_ordered_draws_share_rows_and_pool_both_losses() {
    let data = readings();
    let [y, a, b] = &data;
    let plan = Plan::new(y, a, b, &IDS).unwrap();
    let reverse = Plan::new(y, b, a, &IDS).unwrap();
    let [yr, ar, br] = readings().map(|v| Vector::from_iter(v.iter().rev().copied()));
    let reordered = Plan::new(&yr, &ar, &br, &IDS.into_iter().rev().collect::<Vec<_>>()).unwrap();
    assert_eq!(plan.groups(), ITEMS);
    close(plan.observed(), [0.35, 0.5986649602734775]);
    close(
        plan.leave_one_out(2).unwrap(),
        [-0.5 / 9., -0.24933909981856517],
    );
    for (i, id) in ITEMS.into_iter().enumerate() {
        let remaining: Vec<_> = (0..4).filter(|&j| j != i).collect();
        let (losses, mse) = expanded(&data, &remaining);
        close(plan.leave_one_out(id).unwrap(), losses);
        assert!((plan.leave_one_out_mse(id).unwrap() - mse).abs() < 1e-14);
    }
    let orders = (0..256).map(|i: usize| std::array::from_fn::<_, 4, _>(|j| (i >> (2 * j)) & 3));
    let counts = orders.clone().map(|ids| {
        let mut counts = [0; 4];
        for i in ids {
            counts[i] += 1;
        }
        counts
    });
    let report = plan.resample(counts.clone()).unwrap();
    assert_eq!(
        (report.items, report.attempted, report.defined),
        (4, 256, 256)
    );
    assert_eq!(report.observed, plan.observed());
    assert_eq!(report.joint, [[33, 0, 28], [4, 0, 0], [29, 0, 162]]);
    assert_eq!(report, reordered.resample(counts.clone()).unwrap());
    assert_eq!(report.draws().len(), 256);
    let mse = plan.resample_mse(counts.clone()).unwrap();
    assert_eq!(mse, reordered.resample_mse(counts.clone()).unwrap());
    for (((&point, draw), m), change) in report.draws().iter().zip(orders).zip(counts).zip(mse) {
        let (losses, expected) = expanded(&data, &draw);
        close(point, losses);
        let swap = reverse.difference(&m).unwrap();
        assert_eq!((point.mae, point.rmse), (-swap.mae, -swap.rmse));
        assert!((change - expected).abs() < 1e-14);
        assert_eq!(change, -reverse.difference_mse(&m).unwrap());
    }
    for (p, expected) in [
        (0., [-1., -1.]),
        (0.025, [-8. / 13., -0.7320508075688772]),
        (0.5, [0.35, 0.5986649602734775]),
        (0.975, [13. / 7., 2.3011626335213133]),
        (1., [4., 4.]),
    ] {
        close(report.quantile(p).unwrap(), expected);
    }
    let two = plan.resample([[4, 0, 0, 0], [0, 4, 0, 0]]).unwrap();
    close(two.quantile(0.5).unwrap(), [-1., -1.]);
    close(two.quantile(0.5_f64.next_up()).unwrap(), [4., 4.]);
    let jumps = plan
        .resample((0..100).map(|i| if i < 14 { [0, 4, 0, 0] } else { [4, 0, 0, 0] }))
        .unwrap();
    close(jumps.quantile(0.14).unwrap(), [-1., -1.]);
    close(jumps.quantile(0.14_f64.next_up()).unwrap(), [4., 4.]);
}

#[test]
fn seeded_pairs_match_expanded_items_in_draw_order() {
    let data = readings();
    let [y, a, b] = &data;
    let plan = Plan::new(y, a, b, &IDS).unwrap();
    let sample = plan.sample(2000, 42).unwrap();
    // Independent NumPy RandomState(42).randint(4, size=(2000, 4)).
    assert_eq!(sample.joint, [[264, 0, 195], [32, 0, 0], [215, 0, 1294]]);
    assert_eq!(sample.draws().len(), 2000);
    let mut rng = Mt19937::new(42);
    let mse = plan.sample_mse(2000, 42).unwrap();
    assert_eq!(mse.len(), 2000);
    for (&point, change) in sample.draws().iter().zip(mse) {
        let draw: [usize; 4] = std::array::from_fn(|_| rng.interval(3));
        let (losses, expected) = expanded(&data, &draw);
        close(point, losses);
        assert!((change - expected).abs() < 1e-14);
    }
    let same = Plan::new(y, a, a, &IDS).unwrap().sample(13, 7).unwrap();
    assert_eq!(same.joint[1][1], 13);
    assert!(same.draws().iter().all(|d| d.mae == 0. && d.rmse == 0.));
}

#[test]
fn extreme_units_offsets_and_mixed_scales() {
    for unit in [f64::from_bits(1), 1e-250, 1., 1e250, f64::MAX] {
        let y = Vector::zeros(3);
        let old = Vector::from_elem(3, unit);
        let plan = Plan::new(&y, &old, &y, &[0, 0, usize::MAX]).unwrap();
        for draw in [[1, 1], [2, 0], [0, 2]] {
            let d = plan.difference(&draw).unwrap();
            for value in [d.mae, d.rmse] {
                assert!((value / unit - 1.).abs() < 1e-15);
            }
        }
    }
    let huge = f64::MAX;
    let y = array![huge, 0., 0.];
    let a = array![-huge, 1., 1e-250];
    let b = array![-huge, 0., 0.];
    let plan = Plan::new(&y, &a, &b, &[9, 7, 5]).unwrap();
    assert_eq!(plan.observed().mae, 1. / 3.);
    assert!(plan.observed().rmse > 0.);
    assert_eq!(plan.difference(&[3, 0, 0]).unwrap().rmse, 1e-250);
    let y = array![1e16, 1e16];
    let a = &y + 4.;
    let b = &y + 2.;
    let one = Plan::new(&y, &a, &b, &[7, 7]).unwrap();
    let report = one.sample(8, 0).unwrap();
    assert_eq!(report.joint[2][2], 8);
    assert!(report.draws().iter().all(|&d| d == one.observed()));
    close(report.observed, [2., 2.]);
    assert!(one.leave_one_out(7).is_err());
}

#[test]
fn maximum_reductions_survive_rounding_but_excess_is_rejected() {
    for n in 1..=64 {
        let y = Vector::zeros(n);
        let old = Vector::from_elem(n, f64::MAX);
        let ids = vec![7; n];
        for (a, b, sign) in [(&old, &y, 1.), (&y, &old, -1.)] {
            let d = Plan::new(&y, a, b, &ids).unwrap().observed();
            assert_eq!((d.mae, d.rmse), (sign * f64::MAX, sign * f64::MAX));
        }
    }
    let y = array![f64::MAX];
    let larger = array![-f64::from_bits(1)];
    assert!(Plan::new(&y, &larger, &y, &[1]).is_err());
    let old = array![-f64::MAX];
    let d = Plan::new(&y, &old, &array![0.], &[1]).unwrap().observed();
    assert_eq!((d.mae, d.rmse), (f64::MAX, f64::MAX));
    // The MAE reduction is representable but the pooled RMSE reduction is not.
    let y = array![f64::MAX, 0.];
    assert!(Plan::new(&y, &array![-f64::MAX, 0.], &y, &[1, 2]).is_err());
    // The observed result fits, but a draw containing only item 1 fails.
    let plan = Plan::new(&y, &array![-f64::MAX / 4., 0.], &y, &[1, 2]).unwrap();
    assert!(plan.resample([[1, 1], [2, 0]]).is_err());
    assert!(plan.leave_one_out(2).is_err());
}

#[test]
fn reject_invalid_inputs_counts_and_quantiles() {
    let a = array![2., 2.];
    let keys = [7, 11];
    let empty = Vector::zeros(0);
    assert!(Plan::new(&empty, &empty, &empty, &[]).is_err());
    for bad in [array![0.], array![f64::NAN, 1.], array![0., f64::INFINITY]] {
        assert!(Plan::new(&bad, &a, &a, &keys).is_err());
        assert!(Plan::new(&a, &bad, &a, &keys).is_err());
        assert!(Plan::new(&a, &a, &bad, &keys).is_err());
    }
    assert!(Plan::new(&a, &a, &a, &[7]).is_err());
    let plan = Plan::new(&a, &a, &a, &keys).unwrap();
    assert!(plan.leave_one_out(5).is_err());
    assert!(plan.difference(&[2]).is_err());
    assert!(plan.resample([[1, 1], [2, 1]]).is_err());
    assert!(plan.resample([[usize::MAX, 3]]).is_err());
    assert!(plan.resample(Vec::<[usize; 2]>::new()).is_err());
    assert!(plan.sample(0, 5).is_err());
    assert!(plan.sample(usize::MAX, 5).is_err());
    let report = plan.sample(1, 5).unwrap();
    for p in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(report.quantile(p).is_err());
    }
    let y = array![f64::MAX];
    assert!(Plan::new(&y, &(-&y), &y, &[1]).is_err());
}

#[test]
fn opt_in_mse_measures_the_margin_and_pools_unequal_items_by_rows() {
    let y = Vector::zeros(4);
    let keys = [7, 10, 7, 7];
    let counts = [[2, 0], [1, 1], [0, 2]];
    for (a, b, mse) in [(2., 1., 3.), (8., 7., 15.)] {
        let a = Vector::from_elem(4, a);
        let b = Vector::from_elem(4, b);
        let plan = Plan::new(&y, &a, &b, &keys).unwrap();
        assert_eq!(plan.observed(), RegressionChange { mae: 1., rmse: 1. });
        assert_eq!(plan.observed_mse().unwrap(), mse);
        assert_eq!(plan.resample_mse(counts).unwrap(), [mse; 3]);
        let one = Plan::new(&y, &a, &b, &[7; 4]).unwrap();
        assert_eq!(one.sample_mse(5, 42).unwrap(), [mse; 5]);
        assert!(one.leave_one_out_mse(7).is_err());
    }
    let plan = Plan::new(&y, &array![1., 1., 1., 1.], &array![0., 2., 0., 0.], &keys).unwrap();
    assert_eq!(plan.resample_mse(counts).unwrap(), [1., 0., -3.]);
    assert_eq!(plan.observed_mse().unwrap().to_bits(), 0);
    assert_eq!(plan.leave_one_out_mse(7).unwrap(), -3.);
    assert_eq!(plan.leave_one_out_mse(10).unwrap(), 1.);
    assert!(plan.leave_one_out_mse(9).is_err());
    assert!(plan.difference_mse(&[3]).is_err());
    assert!(plan.resample_mse([[1, 1], [usize::MAX, 3]]).is_err());
    assert!(plan.resample_mse([] as [[usize; 2]; 0]).is_err());
    assert!(plan.sample_mse(0, 3).is_err());
    assert!(plan.sample_mse(usize::MAX, 3).is_err());
}

#[test]
fn mse_rounds_the_exact_difference_and_rejects_only_its_own_overflow() {
    let y = array![f64::MAX, 0.];
    let a = array![-f64::MAX, 1.];
    let b = array![-f64::MAX, 0.];
    let plan = Plan::new(&y, &a, &b, &[7, 10]).unwrap();
    assert_eq!(plan.observed_mse().unwrap(), 0.5);
    assert_eq!(plan.resample_mse([[2, 0], [0, 2]]).unwrap(), [0., 1.]);

    let y = array![0., 0.];
    let a = array![2_f64.powi(512), 2_f64.powi(512)];
    let boundary = 2_f64.powi(486);
    let b = array![boundary, 0.];
    let plan = Plan::new(&y, &a, &b, &[7, 10]).unwrap();
    assert_eq!(plan.observed_mse().unwrap(), f64::MAX);
    assert_eq!(plan.leave_one_out_mse(10).unwrap(), f64::MAX.next_down());
    assert!(plan.leave_one_out_mse(7).is_err());
    assert!(plan.resample_mse([[1, 1], [0, 2]]).is_err());
    assert!(plan.resample([[1, 1], [0, 2]]).is_ok());
    let b = array![boundary.next_down(), 0.];
    for (old, new) in [(&a, &b), (&b, &a)] {
        let plan = Plan::new(&y, old, new, &[7, 7]).unwrap();
        assert!(plan.observed_mse().is_err());
        assert!(plan.sample_mse(3, 42).is_err());
        assert!(plan.sample(3, 42).is_ok());
    }

    let root_min = 2_f64.powi(-537);
    let a = array![root_min, 0.];
    let plan = Plan::new(&y, &a, &y, &[7, 10]).unwrap();
    assert_eq!(plan.observed_mse().unwrap().to_bits(), 0);
    assert_eq!(plan.difference_mse(&[2, 0]).unwrap().to_bits(), 1);
    let a = array![root_min.next_up(), 0.];
    let plan = Plan::new(&y, &a, &y, &[7, 10]).unwrap();
    assert_eq!(plan.observed_mse().unwrap().to_bits(), 1);
}
