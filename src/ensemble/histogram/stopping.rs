use super::HistBoostingOptions;

#[test]
fn every_window_matches_a_forward_scan_of_negative_scores() {
    // The reference starts a window at every possible pivot. It compares
    // the best *score* in the window with the score plus the tolerance.
    let mut checked = 0;
    for code in 0..3_usize.pow(8) {
        let losses: [f64; 8] = std::array::from_fn(|i| (code / 3_usize.pow(i as u32) % 3) as f64);
        let scores = losses.map(|loss| -loss);
        for patience in 1..=9 {
            for tol in [0., 1., 2.] {
                let cfg = HistBoostingOptions {
                    n_iter_no_change: patience,
                    tol,
                    ..Default::default()
                };
                let mut expected = [false; 8];
                for (pivot, window) in scores.windows(patience + 1).enumerate() {
                    let best = window[1..]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    expected[pivot + patience] = best <= window[0] + tol;
                }
                for stage in 1..losses.len() {
                    assert_eq!(
                        cfg.should_stop(&losses[..=stage]),
                        expected[stage],
                        "{losses:?} stage {stage}, patience {patience}, tol {tol}"
                    );
                    checked += 1;
                }
            }
        }
    }
    eprintln!("{checked} histogram window decisions");
}

#[test]
fn the_cutoff_is_rounded_before_the_comparison() {
    // The subtraction can land halfway between representable values.
    // Testing (pivot - recent) <= tol instead can reverse the decision.
    let mut cfg = HistBoostingOptions {
        n_iter_no_change: 2,
        tol: f64::EPSILON / 4.,
        ..Default::default()
    };
    for pivot in [1., 1_f64.next_down(), 1_f64.next_up(), 0., f64::MAX] {
        for tol in [0., f64::EPSILON / 4., f64::EPSILON / 2., 0.25, f64::MAX] {
            cfg.tol = tol;
            let boundary = -(-pivot + tol);
            for value in [boundary.next_down(), boundary, boundary.next_up()] {
                if value.is_finite() && value >= 0. {
                    let expected = -value <= -pivot + tol;
                    assert_eq!(cfg.should_stop(&[pivot, value, pivot]), expected);
                    assert_eq!(cfg.should_stop(&[pivot, pivot, value]), expected);
                }
            }
        }
    }
    cfg.tol = f64::EPSILON / 4.;
    let pivot = 1_f64.next_down();
    let recent = pivot.next_down();
    assert!(pivot - recent > cfg.tol);
    assert!(cfg.should_stop(&[pivot, recent, pivot]));
    cfg.n_iter_no_change = usize::MAX;
    assert!(!cfg.should_stop(&[1., 1., 1.]));
}
