//! NumPy RandomState draws, after each member has selected its features.
use super::{BaggingOptions, Mt19937, Result, Vector};
use crate::tree::forest::population_sum;

pub(super) struct Rows {
    pub count: usize,
    replace: bool,
    // With replacement we can reuse the same CDF for every tree.
    // Without replacement we need the original probabilities for redraws.
    probabilities: Option<Vec<f64>>,
}

fn cumulative(p: &mut [f64]) {
    let mut sum = 0.;
    for v in &mut *p {
        sum += *v;
        *v = sum;
    }
    for v in p {
        *v /= sum;
    }
}

impl Rows {
    // Input weights have passed the same common-sign check as the forest
    // bootstrap. Preserve NumPy's summation order for fractional counts.
    pub fn new(
        options: BaggingOptions,
        n: usize,
        weights: Option<&Vector>,
        fraction: Option<f64>,
    ) -> Result<Self> {
        let mass = weights.map_or(n as f64, |w| population_sum(w.view()));
        if !mass.is_finite() || mass == 0. {
            return Err("invalid bagging weight sum");
        }
        let count = match fraction {
            None => options.max_samples.unwrap_or(n),
            Some(f) if f > 0. && f <= 1. && options.max_samples.is_none() => {
                ((mass * f) as usize).max(1)
            }
            _ => return Err("expected a fraction in (0, 1] instead of an integer max_samples"),
        };
        if count == 0 || count > isize::MAX as usize / size_of::<usize>() {
            return Err("invalid bagging draw count");
        }
        let replace = options.bootstrap;
        let mut probabilities = weights.map(|w| w.iter().map(|v| v / mass).collect::<Vec<_>>());
        if replace {
            if let Some(p) = probabilities.as_mut() {
                cumulative(p);
            }
        } else if count > n
            || probabilities
                .as_ref()
                .is_some_and(|p| p.iter().filter(|&&v| v > 0.).count() < count)
        {
            return Err("max_samples exceeds available rows without replacement");
        }
        Ok(Self {
            count,
            replace,
            probabilities,
        })
    }

    pub fn draw(&self, rng: &mut Mt19937, counts: &mut Vector) {
        counts.fill(0.);
        let n = counts.len();
        let Some(p) = &self.probabilities else {
            if self.replace {
                for _ in 0..self.count {
                    counts[rng.interval(n - 1)] += 1.;
                }
            } else if self.count == n {
                counts.fill(1.);
            } else {
                for i in rng.subset(n, self.count) {
                    counts[i] = 1.;
                }
            }
            return;
        };

        let mut choose = |cdf: &[f64]| {
            let u = rng.uniform();
            cdf.partition_point(|&v| v <= u)
        };
        if self.replace {
            for _ in 0..self.count {
                counts[choose(p)] += 1.;
            }
        } else {
            // RandomState.choice samples a batch, drops duplicates, then
            // renormalizes the unselected rows for the missing draws.
            let mut cdf = vec![0.; n];
            let mut remaining = self.count;
            while remaining != 0 {
                for ((v, &p), &count) in cdf.iter_mut().zip(p).zip(counts.iter()) {
                    *v = if count == 0. { p } else { 0. };
                }
                cumulative(&mut cdf);
                let batch = remaining;
                for _ in 0..batch {
                    let i = choose(&cdf);
                    if counts[i] == 0. {
                        counts[i] = 1.;
                        remaining -= 1;
                    }
                }
            }
        }
    }
}
