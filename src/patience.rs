#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub(crate) struct Patience {
    best: f64,
    stale: usize,
    tol: f64,
}

impl Patience {
    pub(crate) fn new(tol: f64) -> Self {
        Self {
            best: f64::INFINITY,
            stale: 0,
            tol,
        }
    }

    pub(crate) fn observe(&mut self, loss: f64) -> usize {
        self.stale = if loss > self.best - self.tol {
            self.stale + 1
        } else {
            0
        };
        self.best = self.best.min(loss);
        self.stale
    }

    pub(crate) fn reset(&mut self) {
        self.stale = 0;
    }

    #[cfg(feature = "serde")]
    pub(crate) fn valid_snapshot(&self, tol: f64, history: &[f64], maximize: bool) -> bool {
        if self.tol != tol || self.stale >= history.len() || !self.best.is_finite() {
            return false;
        }
        let objective = |v: f64| if maximize { -v } else { v };
        let (before, tail) = history.split_at(history.len() - self.stale);
        // Monitor boundaries are not stored. Stop before a loss better
        // than the claimed best. Among the remaining starts, the lowest
        // starting minimum makes every stale comparison easiest to satisfy.
        let mut replay = Self::new(tol);
        for &v in before.iter().rev() {
            let loss = objective(v);
            if loss < self.best {
                break;
            }
            replay.best = replay.best.min(loss);
        }
        if !replay.best.is_finite() {
            return false;
        }
        // A rate reduction may have cleared the count at the boundary.
        // It preserves the best. Every later observation must increment.
        for &v in tail {
            replay.observe(objective(v));
        }
        replay.best == self.best && replay.stale == self.stale
    }
}

#[cfg(test)]
mod tests {
    use super::Patience;

    #[test]
    fn improvement_of_exactly_tol_resets_the_count() {
        let mut p = Patience::new(0.);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(2.), 1);
        let mut p = Patience::new(0.5);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(0.75), 1);
        assert_eq!(p.observe(0.25), 0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_matches_all_monitor_starts_and_counter_resets() {
        let mut wrong = (0, 0);
        for n in 1..=6 {
            for mut code in 0..3usize.pow(n) {
                let losses: Vec<_> = (0..n)
                    .map(|_| {
                        let x = (code % 3) as f64;
                        code /= 3;
                        x
                    })
                    .collect();
                let scores: Vec<_> = losses.iter().map(|&x| -x).collect();
                for tol in [0., 1., 2.] {
                    // A saved history omits monitor boundaries and rate
                    // reductions. Enumerate every possible last start and
                    // last counter reset using the actual training rules.
                    let mut possible = [[false; 7]; 3];
                    for start in 0..losses.len() {
                        for reset in start..losses.len() {
                            let mut p = Patience::new(tol);
                            for (i, &x) in losses.iter().enumerate().skip(start) {
                                p.observe(x);
                                if i == reset {
                                    p.reset();
                                }
                            }
                            possible[p.best as usize][p.stale] = true;
                        }
                    }
                    for (best, counts) in possible.iter().enumerate() {
                        for (stale, &expected) in counts.iter().enumerate().take(losses.len() + 1) {
                            let p = Patience {
                                best: best as f64,
                                stale,
                                tol,
                            };
                            let valid = p.valid_snapshot(tol, &losses, false);
                            assert_eq!(valid, p.valid_snapshot(tol, &scores, true));
                            wrong.0 += usize::from(valid && !expected);
                            wrong.1 += usize::from(!valid && expected);
                        }
                    }
                }
            }
        }
        assert_eq!(
            wrong,
            (0, 0),
            "(impossible states accepted, real states rejected)"
        );
    }
}
