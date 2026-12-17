//! Lloyd iterations and the shared assignment and seeding kernels. Sampled
//! batches borrow row IDs, so even repeated draws never copy the data matrix.
use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    csr::Features,
    distance2,
    metrics::pairwise::{self, squared_distance},
    mt19937::Mt19937,
    reduction::roundoff,
    sample_weight::{self, Rules},
};
use rayon::prelude::*;

mod loss;
mod ties;
pub(super) use loss::{Loss, LossSum};
use loss::{SCALE, Squared, potential};

#[derive(Clone, Debug, Default)]
pub enum CentroidInit {
    /// Greedy weighted k-means++ with 2 + floor(log(k)) trials per center.
    #[default]
    KMeansPlusPlus,
    /// Draw different rows in proportion to their weights.
    Random,
    Centers(Matrix),
}

#[derive(Clone, Copy, Debug)]
pub struct KMeans {
    pub n_clusters: usize,
    pub max_iter: usize,
    /// NumPy-compatible random state. `fit` accepts `0..=u32::MAX`.
    pub seed: u64,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Clusters {
    pub centers: Matrix,
    pub labels: Labels,
    pub inertia: f64,
    pub iterations: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Clusters {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Clusters", deny_unknown_fields)]
        struct Snapshot {
            centers: Matrix,
            labels: Labels,
            inertia: f64,
            iterations: usize,
        }
        let Snapshot {
            centers,
            labels,
            inertia,
            iterations,
        } = Snapshot::deserialize(d)?;
        let k = centers.nrows();
        if centers.is_empty()
            || k > labels.len()
            || centers.iter().any(|v| !v.is_finite())
            || labels.iter().any(|&id| id >= k)
            || !inertia.is_finite()
            || inertia < 0.
            // An unsplit bisecting root needs no Lloyd iterations.
            || (iterations == 0 && k != 1)
        {
            return Err(serde::de::Error::custom("invalid fitted cluster centers"));
        }
        Ok(Self {
            centers,
            labels,
            inertia,
            iterations,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Batch<'a> {
    pub x: Features<'a>,
    pub weights: Option<&'a Vector>,
    ids: Option<&'a [usize]>,
}

pub(super) fn draw(cumulative: &[f64], rng: &mut Mt19937) -> usize {
    let total = cumulative[cumulative.len() - 1];
    // Rounding a uniform draw to a handful of subnormal weight units
    // changes which interval owns it. Scale both sides of the search.
    let scale = if total < f64::MIN_POSITIVE * 2_f64.powi(53) {
        SCALE
    } else {
        1.
    };
    let total = total * scale;
    let target = (rng.uniform() * total).min(total.next_down());
    cumulative.partition_point(|&v| v * scale <= target)
}

pub(super) fn cdf(values: impl Iterator<Item = f64>) -> Result<Vec<f64>> {
    let mut sum = 0.;
    let out = values
        .map(|v| {
            sum += v;
            sum
        })
        .collect();
    if !sum.is_finite() || sum <= 0. {
        return Err("expected positive finite sampling mass");
    }
    Ok(out)
}

// Use a common power-of-two divisor for the weights and their sum. Leave
// 128 bits below the scaled mass for small shares of subnormal coordinates,
// and ample room above it for coordinates with finite squared distances.
// Dividing by the smallest subnormal works even when its reciprocal doesn't.
fn center_unit(mass: f64) -> f64 {
    let power = f64::from_bits(mass.to_bits() & f64::INFINITY.to_bits());
    (power * 2_f64.powi(-128)).max(f64::from_bits(1))
}

fn accumulate(sum: &mut f64, error: &mut f64, value: f64) {
    let next = *sum + value;
    *error += roundoff(*sum, value, next);
    *sum = next;
}

fn contribution(weight: f64, unit: f64) -> impl Fn(&mut f64, &mut f64, f64) {
    let scaled = weight / unit;
    // A very light row can still determine a coordinate that is zero
    // everywhere else. Don't round away its weight while scaling down.
    let tiny = unit > 1. && scaled < f64::MIN_POSITIVE;
    move |sum, error, v| {
        let (x, w) = if tiny {
            (v / unit, weight)
        } else {
            (v, scaled)
        };
        let product = x * w;
        *error += x.mul_add(w, -product);
        accumulate(sum, error, product);
    }
}

impl<'a> Batch<'a> {
    pub fn new(x: Features<'a>, weights: Option<&'a Vector>) -> Result<Self> {
        x.validate(|_| true)?;
        sample_weight::check(weights, x.shape().0, Rules::FINITE_MASS)?;
        Ok(Self {
            x,
            weights,
            ids: None,
        })
    }
    pub fn subset<'b>(self, ids: &'b [usize], unit: bool) -> Batch<'b>
    where
        'a: 'b,
    {
        Batch {
            x: self.x,
            weights: if unit { None } else { self.weights },
            ids: Some(ids),
        }
    }
    pub fn len(self) -> usize {
        self.ids.map_or(self.x.shape().0, <[usize]>::len)
    }
    fn row(self, i: usize) -> usize {
        self.ids.map_or(i, |ids| ids[i])
    }
    pub fn weight(self, i: usize) -> f64 {
        self.weights.map_or(1., |w| w[self.row(i)])
    }
    pub fn copy_row(self, i: usize, to: &mut Matrix, j: usize) {
        to.row_mut(j).fill(0.);
        self.x.visit(self.row(i), |c, v| to[[j, c]] = v);
    }
    pub fn tolerance(self, tol: f64) -> Result<ShiftLimit> {
        if !tol.is_finite() || tol < 0. {
            return Err("tolerance must be finite and nonnegative");
        }
        if tol == 0. {
            return Ok(ShiftLimit::absolute(0.));
        }
        let variance = self.mean_variance(|v, origin| v - origin);
        if variance < f64::MIN_POSITIVE {
            return Ok(self.small_variance_limit(tol));
        }
        let mut threshold = variance * tol;
        if threshold < f64::MIN_POSITIVE {
            return Ok(ShiftLimit::small_product(variance, tol));
        }
        if !threshold.is_finite() {
            // A sum of squares can overflow before division by the row and
            // feature counts. Leave headroom for both counts on the retry.
            // Apply a small tolerance before restoring the squared units.
            let unit = 2_f64.powi(576);
            let scaled = self.mean_variance(|v, origin| v / unit - origin / unit);
            threshold = scaled * (tol.min(1.) * unit) * unit * tol.max(1.);
        }
        if !threshold.is_finite() {
            return Err("variance overflow; rescale X");
        }
        Ok(ShiftLimit::absolute(threshold))
    }

    #[cold]
    fn small_variance_limit(self, tol: f64) -> ShiftLimit {
        // Scale differences, not values: a constant column can be huge.
        let scale = SCALE;
        let scaled = self.mean_variance(|v, origin| (v - origin) * scale);
        if scaled == 0. {
            return ShiftLimit::absolute(0.);
        }
        let threshold = scaled * tol;
        if !threshold.is_finite() {
            // A large tolerance can overflow only in the enlarged units.
            return ShiftLimit::absolute((scaled / scale) * (tol / scale));
        }
        // Even the smallest nonzero change now squares to 2^-868. A
        // smaller floor keeps a positive mini-batch tolerance enabled.
        ShiftLimit {
            threshold: threshold.max(f64::MIN_POSITIVE),
            scale,
        }
    }

    fn mean_variance(self, difference: impl Fn(f64, f64) -> f64) -> f64 {
        // Run Welford relative to the first row so a common offset does
        // not round away small changes in the running mean.
        let (n, p) = self.x.shape();
        let mut columns = vec![(0., 0., 0.); p];
        self.x.visit(0, |j, v| columns[j] = (v, 0., 1.));
        let mut scatter = 0.;
        for i in 1..n {
            self.x.visit(i, |j, v| {
                let (origin, mean, count) = &mut columns[j];
                let v = difference(v, *origin);
                *count += 1.;
                let d = v - *mean;
                *mean += d / *count;
                scatter += d * (v - *mean);
            });
        }
        // Merge implicit zeros only where they exist. Even a constant
        // column can have a mean whose square overflows.
        for (origin, mean, c) in columns {
            if c < n as f64 {
                let m = mean - difference(0., origin);
                scatter += m * m * c * ((n as f64 - c) / n as f64);
            }
        }
        scatter / n as f64 / p as f64
    }

    pub fn initialize(self, init: &CentroidInit, k: usize, rng: &mut Mt19937) -> Result<Matrix> {
        let p = self.x.shape().1;
        if k == 0
            || k > self.len()
            || k.checked_mul(p)
                .is_none_or(|v| v > isize::MAX as usize / size_of::<f64>())
        {
            return Err("expected a representable center matrix and 1 <= n_clusters <= n_samples");
        }
        if let CentroidInit::Centers(initial) = init {
            check(initial, p)?;
            if initial.nrows() != k {
                return Err("initial center count mismatch");
            }
            return Ok(initial.clone());
        }
        let mut weights: Vec<_> = (0..self.len()).map(|i| self.weight(i)).collect();
        let mut centers = Matrix::zeros((k, p));
        if matches!(init, CentroidInit::Random) {
            if weights.iter().filter(|&&w| w > 0.).count() < k {
                return Err("not enough positive-weight samples for random initialization");
            }
            // Draw in rounds, accepting only the first occurrence of a row.
            let mut j = 0;
            while j < k {
                let cumulative = cdf(weights.iter().copied())?;
                let remaining = k - j;
                for _ in 0..remaining {
                    let i = draw(&cumulative, rng);
                    if weights[i] > 0. {
                        self.copy_row(i, &mut centers, j);
                        weights[i] = 0.;
                        j += 1;
                    }
                }
            }
            return Ok(centers);
        }
        let trials = 2 + (k as f64).ln() as usize;
        let mut cumulative = cdf(weights.iter().copied())?;
        let mut chosen = draw(&cumulative, rng);
        let mut closest = vec![Squared::ordinary(f64::INFINITY); self.len()];
        let mut trial = closest.clone();
        let mut best = closest.clone();
        let mut seeds = Vec::with_capacity(k);
        let mut tie_limit = None;
        for j in 0..k {
            self.copy_row(chosen, &mut centers, j);
            if j + 1 == k {
                break;
            }
            seeds.push(self.row(chosen));
            let distances = |id: usize, output: &mut [Squared], prev: &[Squared]| {
                let center = self.row(id);
                output
                    .par_iter_mut()
                    .with_min_len(512)
                    .enumerate()
                    .for_each(|(i, v)| {
                        // A row already covered by a chosen center cannot
                        // get any closer. This includes repeated samples.
                        if !prev[i].positive() {
                            *v = prev[i];
                            return;
                        }
                        let row = self.row(i);
                        let d = squared_distance(self.x, row, self.x, center);
                        *v = prev[i].minimum(d, || {
                            pairwise::sum(self.x, row, self.x, center, |a, b| {
                                ((a - b) * SCALE).powi(2)
                            })
                        });
                    });
            };
            if j == 0 {
                distances(chosen, &mut trial, &closest);
                std::mem::swap(&mut trial, &mut closest);
            }
            let (_, total) = potential(&closest, &weights, |i, sum| cumulative[i] = sum)?;
            if total == 0. {
                // Fewer distinct points than requested centers.
                for t in j + 1..k {
                    self.copy_row(chosen, &mut centers, t);
                }
                break;
            }
            let mut minimum = (1, f64::INFINITY);
            for t in 0..trials {
                let id = draw(&cumulative, rng);
                // The draw has positive distance to the previous seeds.
                // If the best trial already covers it, it's a duplicate.
                if t > 0 && !best[id].positive() {
                    continue;
                }
                distances(id, &mut trial, &closest);
                let cost = potential(&trial, &weights, |_, _| {})?;
                if cost < minimum
                    || (cost == minimum
                        && (cost.0 != 0
                            || cost.1 >= *tie_limit.get_or_insert_with(|| self.trial_limit()))
                        && self.better_trial(&seeds, id, chosen, &closest))
                {
                    minimum = cost;
                    chosen = id;
                    std::mem::swap(&mut trial, &mut best);
                }
            }
            std::mem::swap(&mut best, &mut closest);
        }
        Ok(centers)
    }

    pub fn assign(self, centers: &Matrix) -> Result<Assignments> {
        let mut assigned = Assignments {
            rows: vec![(0, Squared::default()); self.len()],
            inertia: Loss::default(),
        };
        self.reassign(centers, &mut assigned)?;
        Ok(assigned)
    }

    pub fn score(self, centers: &Matrix) -> Result<f64> {
        Ok(-self.assign(centers)?.inertia.rounded())
    }

    // Compare labels before overwriting them. Lloyd needs only one row
    // buffer, even when it takes many steps to reach a stable partition.
    fn reassign(self, centers: &Matrix, assigned: &mut Assignments) -> Result<bool> {
        let metric = Distances::new(self.x, centers)?;
        let changed = assigned
            .rows
            .par_iter_mut()
            .with_min_len(512)
            .enumerate()
            .map(|(i, pair)| {
                let old = pair.0;
                *pair = metric.nearest(self.row(i));
                pair.0 != old
            })
            // Do not short-circuit: every distance is needed for the update.
            .reduce(|| false, |a, b| a | b);
        let mut sum = LossSum::default();
        if self.weights.is_none() {
            for &(_, d) in &assigned.rows {
                sum.push_unit(d);
            }
        } else {
            for (i, &(_, d)) in assigned.rows.iter().enumerate() {
                sum.push(d, self.weight(i));
            }
        }
        assigned.inertia = sum.finish();
        if !assigned.inertia.rounded().is_finite() {
            return Err("inertia overflow; rescale X or weights");
        }
        Ok(changed)
    }

    /// One Lloyd run on either the full input or the current bisection.
    pub fn lloyd(
        self,
        mut centers: Matrix,
        max_iter: usize,
        limit: ShiftLimit,
    ) -> Result<(Matrix, Assignments, usize)> {
        let mut assigned = self.assign(&centers)?;
        let mut iterations = 0;
        let mut changed = true;
        while iterations < max_iter {
            iterations += 1;
            if !changed {
                break;
            }
            let (next, _) = self.update(&centers, &assigned, None)?;
            let converged = limit.reached(&centers, &next);
            centers = next;
            changed = self.reassign(&centers, &mut assigned)?;
            if converged {
                break;
            }
        }
        Ok((centers, assigned, iterations))
    }

    // A donor must retain a positive-weight row. Its rounded mass cannot
    // tell us that: the heaviest row may equal the whole sum in f64.
    fn relocations(self, assignments: &Assignments, k: usize) -> Vec<(usize, usize)> {
        let mut size = vec![0_usize; k];
        let mut far = Vec::new();
        for (i, &(j, d)) in assignments.rows.iter().enumerate() {
            if self.weight(i) > 0. {
                size[j] += 1;
                if d.positive() {
                    far.push(i);
                }
            }
        }
        far.sort_unstable_by(|&a, &b| {
            assignments.rows[b]
                .1
                .loss()
                .compare(assignments.rows[a].1.loss())
                .then(a.cmp(&b))
        });
        let mut far = far.into_iter();
        let mut moves = Vec::new();
        for j in 0..k {
            if size[j] == 0 {
                let Some(i) = far.find(|&i| size[assignments.rows[i].0] > 1) else {
                    break;
                };
                size[assignments.rows[i].0] -= 1;
                moves.push((i, j));
            }
        }
        moves
    }

    /// Sum in sample order for reproducibility, including repeated row IDs.
    pub fn update(
        self,
        centers: &Matrix,
        assignments: &Assignments,
        previous: Option<&Vector>,
    ) -> Result<(Matrix, Vector)> {
        let k = centers.nrows();
        let totals = |moved: &[bool]| {
            let mut mass = Vector::zeros(k);
            let mut error = Vector::zeros(k);
            for (i, &(j, _)) in assignments.rows.iter().enumerate() {
                if moved.is_empty() || !moved[i] {
                    accumulate(&mut mass[j], &mut error[j], self.weight(i));
                }
            }
            (mass, error)
        };
        let (mut mass, mut mass_error) = totals(&[]);
        let mut moves = Vec::new();
        let mut moved = Vec::new();
        if previous.is_none() && mass.as_slice().unwrap().contains(&0.) {
            moves = self.relocations(assignments, k);
            if !moves.is_empty() {
                moved.resize(self.len(), false);
                for &(i, _) in &moves {
                    moved[i] = true;
                }
                // Choose units from the remaining samples. Subtracting the
                // moved products afterward can erase the entire donor.
                (mass, mass_error) = totals(&moved);
            }
        }
        let units: Vec<_> = (0..k)
            .map(|j| center_unit(mass[j] + previous.map_or(0., |v| v[j])))
            .collect();
        let mut sums = Matrix::zeros(centers.dim());
        let mut errors = Matrix::zeros(centers.dim());
        if let Some(counts) = previous {
            for (j, &old) in counts.iter().enumerate() {
                if mass[j] > 0. {
                    let term = contribution(old, units[j]);
                    for (c, &v) in centers.row(j).iter().enumerate() {
                        term(&mut sums[[j, c]], &mut errors[[j, c]], v);
                    }
                }
            }
        }
        for (i, &(j, _)) in assignments.rows.iter().enumerate() {
            if !moved.is_empty() && moved[i] {
                continue;
            }
            let term = contribution(self.weight(i), units[j]);
            let mut row = sums.row_mut(j);
            let mut low = errors.row_mut(j);
            match self.x {
                Features::Dense(x) => {
                    for ((s, e), &v) in row.iter_mut().zip(&mut low).zip(x.row(self.row(i))) {
                        term(s, e, v);
                    }
                }
                Features::Sparse(x) => {
                    for (c, v) in x.row(self.row(i)) {
                        term(&mut row[c], &mut low[c], v);
                    }
                }
            }
        }
        for (j, mut sum) in sums.rows_mut().into_iter().enumerate() {
            let added = mass[j];
            if let Some(counts) = previous {
                accumulate(&mut mass[j], &mut mass_error[j], counts[j]);
            }
            if added > 0. {
                let divisor = mass[j] / units[j];
                if divisor != 1. {
                    let tail = mass_error[j] / units[j];
                    for (c, s) in sum.iter_mut().enumerate() {
                        let old = centers[[j, c]];
                        // At this magnitude even one ULP of movement would
                        // have made the assignment's squared distance infinite.
                        *s = if old.abs() >= 2_f64.powi(565) {
                            old
                        } else {
                            // Adding the correction before dividing can lose it
                            // again: three copies of 2^52 + 3 have an inexact sum.
                            let mean = *s / divisor;
                            let residual = (-mean).mul_add(divisor, *s) + errors[[j, c]];
                            mean + (-mean).mul_add(tail, residual) / divisor
                        };
                    }
                }
                mass[j] += mass_error[j];
            } else if previous.is_some() {
                sum.assign(&centers.row(j));
            }
        }
        for (i, j) in moves {
            self.copy_row(i, &mut sums, j);
            mass[j] = self.weight(i);
        }
        if previous.is_none() && mass.as_slice().unwrap().contains(&0.) {
            let fallback = sums.row(crate::argmax(mass.view())).to_owned();
            for j in 0..k {
                if mass[j] == 0. {
                    sums.row_mut(j).assign(&fallback);
                }
            }
        }
        if sums.iter().chain(&mass).any(|v| !v.is_finite()) {
            return Err("center update overflow; rescale X or weights");
        }
        Ok((sums, mass))
    }
}

pub(super) struct Assignments {
    pub rows: Vec<(usize, Squared)>,
    pub inertia: Loss,
}

impl Assignments {
    pub fn labels(&self) -> Labels {
        Labels::from_iter(self.rows.iter().map(|p| p.0))
    }
}

// Keep the low part of the squared norm: the CSR row may share almost
// all the center's energy, leaving just that low part at implicit zeros.
#[derive(Default, Clone, Copy)]
struct CenterEnergy {
    sum: f64,
    error: f64,
    count: usize,
}

impl CenterEnergy {
    fn new(row: ndarray::ArrayView1<'_, f64>) -> Self {
        let mut energy = Self::default();
        for &z in row {
            accumulate(&mut energy.sum, &mut energy.error, z * z);
            energy.count += usize::from(z != 0.);
        }
        energy
    }

    fn remove(&mut self, z: f64) {
        // The remaining energy includes this square. Recover the part
        // lost when subtracting it (FastTwoSum).
        let square = z * z;
        let next = self.sum - square;
        self.error += (self.sum - next) - square;
        self.sum = next;
    }
}

pub(super) struct Distances<'a> {
    x: Features<'a>,
    centers: &'a Matrix,
    energy: Vec<CenterEnergy>,
    norms: ties::Norms,
}

impl<'a> Distances<'a> {
    pub fn new(x: Features<'a>, centers: &'a Matrix) -> Result<Self> {
        check(centers, x.shape().1)?;
        let energy = match x {
            Features::Dense(_) => vec![],
            Features::Sparse(_) => centers.rows().into_iter().map(CenterEnergy::new).collect(),
        };
        Ok(Self {
            x,
            centers,
            energy,
            norms: ties::Norms::default(),
        })
    }

    fn closest(&self, i: usize, distances: impl Iterator<Item = f64> + Clone) -> (usize, f64) {
        // Only ties at the final minimum matter. Track its first and last
        // occurrence without branching into the exact comparison per center.
        let (first, last, best) = distances.clone().enumerate().fold(
            (0, 0, f64::INFINITY),
            |(first, last, best), (j, d)| {
                let first = if d < best { j } else { first };
                if d <= best {
                    (first, j, d)
                } else {
                    (first, last, best)
                }
            },
        );
        // refine() checks a zero minimum in enlarged units.
        if first != last && best > 0. && best.is_finite() {
            (self.resolve(i, first, last, best, distances), best)
        } else {
            (first, best)
        }
    }

    fn nearest(&self, i: usize) -> (usize, Squared) {
        let (j, d) = if let Features::Dense(x) = self.x
            && let Some(data) = x.as_slice()
            && let Some(centers) = self.centers.as_slice()
        {
            let p = x.ncols();
            let row = &data[i * p..(i + 1) * p];
            // For spatial data, load the query coordinates once. Subtract
            // directly rather than cancelling squared norms at large offsets.
            match row {
                [x] => {
                    // One coordinate needs no sum of squares. Compare
                    // lengths directly, including exact matches.
                    let (j, d) = self.closest(i, centers.iter().map(|a| (x - a).abs()));
                    let square = d * d;
                    let loss = if square < f64::MIN_POSITIVE && d != 0. {
                        Squared::enlarged((d * SCALE).powi(2))
                    } else {
                        Squared::ordinary(square)
                    };
                    return (j, loss);
                }
                [x, y] => self.closest(
                    i,
                    centers
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[a, b]| (x - a).powi(2) + (y - b).powi(2)),
                ),
                [x, y, z] => self.closest(
                    i,
                    centers
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|[a, b, c]| (x - a).powi(2) + (y - b).powi(2) + (z - c).powi(2)),
                ),
                _ => self.closest(
                    i,
                    centers
                        .chunks_exact(p)
                        .map(|center| row.iter().zip(center).map(|(a, b)| (a - b).powi(2)).sum()),
                ),
            }
        } else {
            self.closest(i, self.distances(i))
        };
        if d < f64::MIN_POSITIVE {
            self.refine(i, j)
        } else {
            (j, Squared::ordinary(d))
        }
    }

    // Subtract before scaling: shared coordinates can be arbitrarily large.
    // Even the smallest nonzero difference then squares to a normal 2^-868.
    fn enlarged(&self, i: usize, j: usize) -> f64 {
        let square = |x: f64, y: f64| ((x - y) * SCALE).powi(2);
        if let Features::Sparse(a) = self.x {
            // A coincident sparse row should not require a dense scan.
            let center = self.centers.row(j);
            let (mut sum, mut count) = (0., 0);
            for (c, v) in a.row(i) {
                sum += square(v, center[c]);
                count += usize::from(center[c] != 0.);
            }
            if count == self.energy[j].count {
                return sum;
            }
        }
        pairwise::sum(self.x, i, self.centers.into(), j, square)
    }

    #[cold]
    fn refine(&self, i: usize, best: usize) -> (usize, Squared) {
        let first = self.enlarged(i, best);
        if first == 0. {
            return (best, Squared::default());
        }
        // Distant centers can overflow in these units, but at least
        // one center is known to be close. Keep the original tie order.
        let (j, d) = self.closest(
            i,
            (0..self.centers.nrows()).map(|j| {
                if j == best {
                    first
                } else {
                    self.enlarged(i, j)
                }
            }),
        );
        (j, Squared::enlarged(d))
    }

    pub fn nearer_child(&self, i: usize, j: usize) -> Result<usize> {
        let [a, b] = self.squared(i, j);
        if !a.min(b).is_finite() {
            return Err("distance overflow; rescale X");
        }
        let (a, b) = if a.max(b) < f64::MIN_POSITIVE {
            (self.enlarged(i, j), self.enlarged(i, j + 1))
        } else {
            (a, b)
        };
        Ok(usize::from(
            b < a || (b == a && b > 0. && self.closer(i, j + 1, j)),
        ))
    }

    fn distances(&self, i: usize) -> impl Iterator<Item = f64> + Clone + '_ {
        let k = self.centers.nrows();
        (0..k / 2)
            .flat_map(move |j| self.squared::<2>(i, 2 * j))
            .chain((k / 2 * 2..k).flat_map(move |j| self.squared::<1>(i, j)))
    }

    // Share each CSR index and value across adjacent centers while keeping
    // the center order, including the tie rule at a bisection.
    fn squared<const N: usize>(&self, i: usize, j: usize) -> [f64; N] {
        let a = match self.x {
            Features::Dense(x) => {
                return std::array::from_fn(|k| distance2(x.row(i), self.centers.row(j + k)));
            }
            Features::Sparse(a) => a,
        };
        let centers: [_; N] = std::array::from_fn(|k| self.centers.row(j + k));
        let mut rest: [_; N] = std::array::from_fn(|k| self.energy[j + k]);
        let mut sum = [0.; N];
        for (c, v) in a.row(i) {
            for k in 0..N {
                let z = centers[k][c];
                sum[k] += (v - z).powi(2);
                rest[k].remove(z);
            }
        }
        std::array::from_fn(|k| {
            let total = &self.energy[j + k];
            let d = sum[k] + (rest[k].sum + rest[k].error);
            if d > total.sum * 1e-10 || total.count == 0 {
                d
            } else if a.row(i).filter(|&(c, _)| centers[k][c] != 0.).count() == total.count {
                sum[k]
            } else {
                // Even the corrections can cancel, or a shared
                // square can overflow. Subtract the coordinates first.
                squared_distance(self.x, i, self.centers.into(), j + k)
            }
        })
    }
}

// Prediction needs no per-row distance storage. Keep the inertia overflow
// check with a bounded number of partial sums merged in input order.
pub(super) fn nearest_labels(x: Features<'_>, centers: &Matrix) -> Result<Labels> {
    x.validate(|_| true)?;
    let metric = Distances::new(x, centers)?;
    let mut labels = vec![0; x.shape().0];
    let size = 1024.max(labels.len().div_ceil(64));
    let sums: Vec<f64> = labels
        .par_chunks_mut(size)
        .enumerate()
        .map(|(block, rows)| {
            let mut total = 0.;
            for (i, label) in rows.iter_mut().enumerate() {
                let (j, d) = metric.nearest(block * size + i);
                *label = j;
                total += d.loss().rounded();
            }
            total
        })
        .collect();
    if !sums.into_iter().sum::<f64>().is_finite() {
        return Err("inertia overflow; rescale X or weights");
    }
    Ok(Labels::from_vec(labels))
}

pub(super) fn transform(x: Features<'_>, centers: &Matrix) -> Result<Matrix> {
    x.validate(|_| true)?;
    let metric = Distances::new(x, centers)?;
    let mut out = Matrix::zeros((x.shape().0, centers.nrows()));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(128)
        .enumerate()
        .for_each(|(i, mut row)| {
            for (j, square) in metric.distances(i).enumerate() {
                row[j] = if square < f64::MIN_POSITIVE {
                    metric.enlarged(i, j).sqrt() / SCALE
                } else {
                    square.sqrt()
                };
            }
        });
    check(&out, centers.nrows())?;
    Ok(out)
}

impl Clusters {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        nearest_labels(x.into(), &self.centers)
    }
    /// Distance to every center in cluster-ID order.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        transform(x.into(), &self.centers)
    }
    pub fn score<'a>(&self, x: impl Into<Features<'a>>) -> Result<f64> {
        Batch::new(x.into(), None)?.score(&self.centers)
    }
    pub fn score_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<f64> {
        Batch::new(x.into(), Some(w))?.score(&self.centers)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ShiftLimit {
    pub threshold: f64,
    scale: f64,
}

impl ShiftLimit {
    pub fn absolute(threshold: f64) -> Self {
        if threshold.is_subnormal() {
            return Self::small_product(threshold, 1.);
        }
        Self {
            threshold,
            scale: 1.,
        }
    }

    // If the product alone is tiny, enlarge the factors before multiplying.
    #[cold]
    fn small_product(a: f64, b: f64) -> Self {
        let scale = SCALE;
        Self {
            threshold: (a * scale) * (b * scale),
            scale,
        }
    }

    pub fn reached(self, a: &Matrix, b: &Matrix) -> bool {
        if self.threshold == 0. {
            return a == b;
        }
        let moved: f64 = a
            .iter()
            .zip(b)
            .map(|(u, v)| ((u - v) * self.scale).powi(2))
            .sum();
        moved <= self.threshold
    }
}

pub(super) fn restarts(
    init: &CentroidInit,
    n_init: Option<usize>,
    random_default: usize,
) -> Result<usize> {
    if n_init == Some(0) {
        return Err("n_init must be positive");
    }
    Ok(match init {
        CentroidInit::Centers(_) => 1,
        CentroidInit::Random => n_init.unwrap_or(random_default),
        CentroidInit::KMeansPlusPlus => n_init.unwrap_or(1),
    })
}

impl KMeans {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            seed: 0,
            max_iter: 300,
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<Clusters> {
        self.fit_with_options(x, None, &CentroidInit::default(), None, 1e-4)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<Clusters> {
        self.fit_with_options(x, Some(w), &CentroidInit::default(), None, 1e-4)
    }
    /// Each restart runs Lloyd iterations until labels stabilize or the
    /// squared shift falls below `tol` times the average feature variance.
    pub fn fit_with_options<'a>(
        &self,
        x: impl Into<Features<'a>>,
        weights: Option<&Vector>,
        init: &CentroidInit,
        n_init: Option<usize>,
        tol: f64,
    ) -> Result<Clusters> {
        let batch = Batch::new(x.into(), weights)?;
        if self.max_iter == 0 {
            return Err("max_iter must be positive");
        }
        let limit = batch.tolerance(tol)?;
        let seed: u32 = self.seed.try_into().map_err(|_| "expected 32-bit seed")?;
        let mut rng = Mt19937::new(seed);
        let mut best = None;
        let mut lowest = Loss::ordinary(f64::INFINITY);
        for _ in 0..restarts(init, n_init, 10)? {
            let start = batch.initialize(init, self.n_clusters, &mut rng)?;
            let (centers, assigned, iterations) = batch.lloyd(start, self.max_iter, limit)?;
            if assigned.inertia.compare(lowest).is_lt() {
                lowest = assigned.inertia;
                best = Some(Clusters {
                    centers,
                    labels: assigned.labels(),
                    inertia: assigned.inertia.rounded(),
                    iterations,
                });
            }
        }
        best.ok_or("no initialization")
    }
}
