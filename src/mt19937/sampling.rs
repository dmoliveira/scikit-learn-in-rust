//! Seeded binomial counts and sampling without replacement.
use super::Mt19937;
use crate::Result;
use std::collections::HashSet;

impl Mt19937 {
    /// Preserve draw order: projection signs are assigned before CSR sorting.
    pub(crate) fn subset(&mut self, n: usize, k: usize) -> Result<Vec<usize>> {
        debug_assert!(k <= n && n > 0);
        let fraction = k as f64 / n as f64;
        // A virtual parameter grid can be wider than any Vec. Only the
        // permutation branch needs space for the full population.
        let shuffle = 0.01 < fraction && fraction < 0.99;
        let too_large = "sample without replacement is too large to store";
        let mut ids = Vec::new();
        ids.try_reserve_exact(if shuffle { n } else { k })
            .map_err(|_| too_large)?;
        if shuffle {
            ids.extend(0..n);
            self.shuffle(&mut ids);
            ids.truncate(k);
        } else if fraction <= 0.01 {
            let mut seen = HashSet::new();
            seen.try_reserve(k).map_err(|_| too_large)?;
            while ids.len() < k {
                let j = self.interval(n - 1);
                if seen.insert(j) {
                    ids.push(j);
                }
            }
        } else {
            ids.extend(0..k);
            for i in k..n {
                let j = self.interval(i);
                if j < k {
                    ids[j] = i;
                }
            }
        }
        Ok(ids)
    }

    pub(crate) fn binomial(&mut self, n: usize, prob: f64) -> usize {
        let p = prob.min(1. - prob);
        let q = 1. - p;
        let mean = n as f64 * p;
        let k = if mean <= 30. {
            // Invert the lower tail by walking adjacent probability ratios.
            let first = (n as f64 * (-p).ln_1p()).exp();
            let bound = n.min((mean + 10. * (1. + mean * q).sqrt()) as usize);
            let mut u = self.uniform();
            let (mut k, mut mass) = (0, first);
            while u > mass {
                if k == bound {
                    (u, k, mass) = (self.uniform(), 0, first);
                } else {
                    u -= mass;
                    k += 1;
                    mass *= (n - k + 1) as f64 * p / (k as f64 * q);
                }
            }
            k
        } else {
            self.btpe(n, p, q)
        };
        if prob > 0.5 { n - k } else { k }
    }

    // Kachitvichyanukul & Schmeiser's BTPE rejection sampler. The triangle
    // lies entirely under the binomial; the other three regions need a
    // probability test. Compare with the mode by recurrence, avoiding both
    // factorial overflow and subtraction of large log-gammas for wide inputs.
    fn btpe(&mut self, n: usize, p: f64, q: f64) -> usize {
        let nf = n as f64;
        let center = nf * p + p;
        let mode = center.floor();
        let mid = mode + 0.5;
        let half = (2.195 * (nf * p * q).sqrt() - 4.6 * q).floor() + 0.5;
        let (left, right) = (mid - half, mid + half);
        let c = 0.134 + 20.5 / (15.3 + mode);
        let rate = |x: f64| x * (1. + 0.5 * x);
        let l = rate((center - left) / (center - left * p));
        let r = rate((right - center) / (right * q));
        let box_end = half * (1. + 2. * c);
        let tail = box_end + c / l;
        loop {
            let u = self.uniform() * (tail + c / r);
            let mut v = self.uniform();
            if u <= half {
                return (mid + u - half * v) as usize;
            }
            let candidate = if u <= box_end {
                let x = left + (u - half) / c;
                v = c * v + 1. - (mid - x).abs() / half;
                if v > 1. {
                    continue;
                }
                x
            } else if u <= tail {
                let x = left + v.ln() / l;
                v *= (u - box_end) * l;
                x
            } else {
                let x = right - v.ln() / r;
                v *= (u - tail) * r;
                x
            };
            if !(0.0..nf + 1.).contains(&candidate) {
                continue;
            }
            let y = candidate as usize;
            let m = mode as usize;
            let mut mass = 1.;
            for j in m + 1..=y {
                mass *= (n - j + 1) as f64 * p / (j as f64 * q);
            }
            for j in y + 1..=m {
                mass *= j as f64 * q / ((n - j + 1) as f64 * p);
            }
            if v <= mass {
                return y;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_boundaries_preserve_draw_order_and_next_word() -> Result<()> {
        // scikit-learn 1.10 sample_without_replacement(200, k) followed
        // by RandomState(230)'s next uint32. Subsequent projection signs
        // and bagging draws depend on the exact number of words consumed.
        for (k, next) in [
            (0, 2_710_124_288),
            (2, 885_922_515),
            (3, 1_597_939_516),
            (197, 1_597_939_516),
            (198, 3_789_468_208),
            (200, 2_710_124_288),
        ] {
            let mut rng = Mt19937::new(230);
            let ids = rng.subset(200, k)?;
            assert_eq!(rng.next(), next);
            match k {
                2 => assert_eq!(ids, [0, 48]), // Rejection skips a second zero.
                3 => assert_eq!(ids, [66, 24, 129]),
                197 => assert_eq!(ids, Mt19937::new(230).permutation(200)[..197]),
                198 => {
                    // Both reservoir draws overwrite slot zero.
                    assert_eq!(ids[0], 199);
                    assert!(ids[1..].iter().copied().eq(1..198));
                }
                _ => assert!(ids.into_iter().eq(0..k)),
            }
        }
        Ok(())
    }
}
