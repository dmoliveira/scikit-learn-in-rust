//! Draw a sorted candidate set at each eligible node. Reuse both the
//! scratch space and the random stream across trees, including class trees.
mod pcg;
use pcg::Pcg64;

enum Method {
    All,
    Floyd(Vec<bool>),
    Tail(Vec<usize>),
}

pub(super) struct Features {
    rng: Pcg64,
    method: Method,
    columns: Vec<usize>,
}

impl Features {
    pub(super) fn new(width: usize, fraction: f64, seed: u32) -> Self {
        let n = (width as f64 * fraction).ceil() as usize;
        // Generator.choice(replace=False, shuffle=True) in NumPy 2.3.5
        // switches algorithms for a large sample from a wide population.
        let method = if n == width {
            Method::All
        } else if width > 10_000 && n > width / 50 {
            Method::Tail((0..width).collect())
        } else {
            Method::Floyd(vec![false; width])
        };
        Self {
            rng: Pcg64::new(seed),
            method,
            columns: (0..n).collect(),
        }
    }

    pub(super) fn draw(&mut self) -> &[usize] {
        let n = self.columns.len();
        match &mut self.method {
            // The width and fraction stay fixed, so no later node needs
            // the state of the generator when all columns are eligible.
            Method::All => return &self.columns,
            Method::Floyd(seen) => {
                let start = seen.len() - n;
                for (offset, column) in self.columns.iter_mut().enumerate() {
                    let end = start + offset;
                    let candidate = self.rng.index(end);
                    // Earlier draws were all strictly below end.
                    *column = if seen[candidate] { end } else { candidate };
                    seen[*column] = true;
                }
                for &j in &self.columns {
                    seen[j] = false;
                }
                // The splitter sorts the sample, but choice shuffled it
                // first. Consume those draws to align the next node.
                for end in (1..n).rev() {
                    self.rng.index(end);
                }
            }
            Method::Tail(pool) => {
                // Shuffle just the last n slots. Save the swap partners,
                // then undo the swaps while copying out the chosen columns.
                let start = pool.len() - n;
                for (i, partner) in self.columns.iter_mut().enumerate().rev() {
                    *partner = self.rng.index(start + i);
                    pool.swap(start + i, *partner);
                }
                for (i, partner) in self.columns.iter_mut().enumerate() {
                    let selected = pool[start + i];
                    pool.swap(start + i, *partner);
                    *partner = selected;
                }
            }
        }
        self.columns.sort_unstable();
        &self.columns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_switches_at_both_wide_sampling_boundaries() {
        // Two successive sorted default_rng(0).choice(p, k, replace=False)
        // draws. The second catches skipped shuffles and stale pool entries.
        for (p, k, sums) in [
            (10_000, 201, [1_072_414, 1_014_320]),
            (10_001, 200, [1_064_296, 1_006_919]),
            (10_001, 201, [1_076_201, 1_035_580]),
        ] {
            let mut features = Features::new(p, (k as f64 - 0.5) / p as f64, 0);
            for expected in sums {
                let draw = features.draw();
                assert_eq!(draw.len(), k);
                assert!(draw.windows(2).all(|a| a[0] < a[1]));
                assert!(draw[k - 1] < p);
                assert_eq!(draw.iter().sum::<usize>(), expected);
            }
        }
    }
}
