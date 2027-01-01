use sklearn_rust::{Result, metrics::group_mean_bounds};

fn mean(x: &[f64], weights: &[f64]) -> f64 {
    x.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / weights.iter().sum::<f64>()
}

#[test]
fn all_small_signed_inputs_match_every_corner() -> Result<()> {
    for n in 1..=5 {
        for mut code in 0..3usize.pow(n) {
            let x: Vec<_> = (0..n)
                .map(|_| {
                    let v = [-3., 0., 2.][code % 3];
                    code /= 3;
                    v
                })
                .collect();
            for ratio in [1., 1.5, 2., 7.] {
                let b = group_mean_bounds(&x, ratio)?;
                let mut low = f64::INFINITY;
                let mut high = f64::NEG_INFINITY;
                for mask in 0..1usize << n {
                    let weights: Vec<_> = (0..n)
                        .map(|i| if mask & (1 << i) == 0 { 1. } else { ratio })
                        .collect();
                    let m = mean(&x, &weights);
                    low = low.min(m);
                    high = high.max(m);
                }
                assert_eq!(b.equal_mean, x.iter().sum::<f64>() / f64::from(n));
                assert_eq!((b.minimum.mean, b.maximum.mean), (low, high));
                for e in [b.minimum, b.maximum] {
                    assert_eq!(e.weights.len(), x.len());
                    assert!(e.weights.iter().all(|&w| w == 1. || w == ratio));
                    assert_eq!(mean(&x, &e.weights), e.mean);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn original_order_ties_and_score_direction() -> Result<()> {
    let b = group_mean_bounds(&[1., 2., 3.], 2.)?;
    assert_eq!((b.minimum.mean, b.maximum.mean), (1.75, 2.25));
    let x = [3., -3., 1., 3., -3., 1.];
    let b = group_mean_bounds(&x, 2.)?;
    assert_eq!(b.minimum.weights, [1., 2., 1., 1., 2., 1.]);
    assert_eq!(b.maximum.weights, [2., 1., 1., 2., 1., 1.]);
    let reversed = group_mean_bounds(&x.map(|v| -v), 2.)?;
    assert_eq!(reversed.maximum.mean, -b.minimum.mean);
    assert_eq!(reversed.minimum.weights, b.maximum.weights);
    let permuted = group_mean_bounds(&[-3., -3., 1., 1., 3., 3.], 2.)?;
    assert_eq!(permuted.maximum.mean, b.maximum.mean);
    assert_eq!(permuted.maximum.weights, [1., 1., 1., 1., 2., 2.]);
    Ok(())
}

#[test]
fn extreme_ratios_cancellation_and_rounded_ties() -> Result<()> {
    let m = f64::MAX;
    let b = group_mean_bounds(&[m, 3., -m], m)?;
    assert_eq!(b.equal_mean, 1.);
    assert_eq!((b.minimum.mean, b.maximum.mean), (-m, m));
    assert_eq!(group_mean_bounds(&[m, m], m)?.minimum.mean, m);
    let tiny = f64::from_bits(1);
    let b = group_mean_bounds(&[0., tiny], 2.)?;
    assert_eq!(b.equal_mean, 0.);
    assert_eq!(b.maximum.mean, tiny);
    assert_eq!(b.minimum.weights, [2., 1.]);
    let r = 1. + f64::EPSILON;
    let b = group_mean_bounds(&[-1., 1.], r)?;
    assert_eq!(
        b.maximum.mean,
        f64::EPSILON / 2. - f64::EPSILON.powi(2) / 4.
    );
    assert_eq!(b.minimum.mean, -b.maximum.mean);
    let b = group_mean_bounds(&[-0., 0.], m)?;
    assert_eq!(b.maximum.weights, [1., 1.]);
    Ok(())
}

#[test]
fn first_sign_change_follows_gain_to_loss_ratio() -> Result<()> {
    // Positive mass 4 and negative mass 3 give a tie at 4/3. The nearest
    // binary64 ratio is just below that threshold; its successor is above.
    let r = 4.0_f64 / 3.;
    for scale in [1., 2.0_f64.powi(900), 2.0_f64.powi(-900)] {
        let x = [-3. * scale, scale, 3. * scale];
        for ratio in [1.25, r, r.next_up(), 1.5] {
            let low = group_mean_bounds(&x, ratio)?.minimum.mean;
            let high = group_mean_bounds(&x.map(|v| -v), ratio)?.maximum.mean;
            assert_eq!(low, -high);
            if ratio <= r {
                assert!(low > 0.);
            } else {
                assert!(low < 0.);
            }
            if ratio == r {
                assert!(low / scale < f64::EPSILON);
            }
        }
        // A representable threshold also exercises an exact tie.
        assert_eq!(
            group_mean_bounds(&[-2. * scale, 3. * scale], 1.5)?
                .minimum
                .mean,
            0.
        );
    }
    Ok(())
}

#[test]
fn invalid_inputs() {
    assert!(group_mean_bounds(&[], 1.).is_err());
    for v in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(group_mean_bounds(&[0., v], 2.).is_err());
        assert!(group_mean_bounds(&[1.], v).is_err());
    }
    assert!(group_mean_bounds(&[0.], 0.999).is_err());
}
