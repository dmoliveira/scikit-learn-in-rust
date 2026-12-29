//! Lloyd iterations and the shared assignment and seeding kernels. Sampled
//! batches borrow row IDs, so even repeated draws never copy the data matrix.
use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    csr::Features,
    distance2,
    metrics::pairwise::squared_distance,
    mt19937::Mt19937,
    reduction::roundoff,
    sample_weight::{self, Rules},
};
use rayon::prelude::*;

mod bounds;
mod dense;
pub use dense::DenseKMeansInput;
#[cfg(target_os = "macos")]
mod products;
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod profile;
#[cfg(test)]
mod study;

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
    let target = (rng.uniform() * total).min(total.next_down());
    cumulative.partition_point(|&v| v <= target)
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
    pub fn tolerance(self, tol: f64) -> Result<f64> {
        self.tolerance_for_width(tol, self.x.shape().1)
    }
    fn tolerance_for_width(self, tol: f64, width: usize) -> Result<f64> {
        if !tol.is_finite() || tol < 0. {
            return Err("tolerance must be finite and nonnegative");
        }
        if tol == 0. {
            return Ok(0.);
        }
        // Welford on stored values, then merge in the implicit zeros.
        let (n, p) = self.x.shape();
        let (mut mean, mut count) = (Vector::zeros(p), Vector::zeros(p));
        let mut scatter = 0.;
        for i in 0..n {
            self.x.visit(i, |j, v| {
                count[j] += 1.;
                let d = v - mean[j];
                mean[j] += d / count[j];
                scatter += d * (v - mean[j]);
            });
        }
        for (m, c) in mean.iter().zip(count) {
            scatter += m * m * c * ((n as f64 - c) / n as f64);
        }
        let threshold = scatter / n as f64 / width as f64 * tol;
        if !threshold.is_finite() {
            return Err("variance overflow; rescale X");
        }
        Ok(threshold)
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
        let mut chosen = draw(&cdf(weights.iter().copied())?, rng);
        let mut closest = vec![f64::INFINITY; self.len()];
        let mut trial = closest.clone();
        let mut best = closest.clone();
        for j in 0..k {
            self.copy_row(chosen, &mut centers, j);
            if j + 1 == k {
                break;
            }
            let distances = |id: usize, output: &mut [f64], prev: &[f64]| {
                let center = self.row(id);
                output
                    .par_iter_mut()
                    .with_min_len(512)
                    .enumerate()
                    .for_each(|(i, v)| {
                        let d = squared_distance(self.x, self.row(i), self.x, center);
                        *v = d.min(prev[i]);
                    });
            };
            if j == 0 {
                distances(chosen, &mut trial, &closest);
                std::mem::swap(&mut trial, &mut closest);
            }
            let potential = |d: &[f64]| -> f64 { d.iter().zip(&weights).map(|(v, w)| v * w).sum() };
            if potential(&closest) == 0. {
                // Fewer distinct points than requested centers.
                for t in j + 1..k {
                    self.copy_row(chosen, &mut centers, t);
                }
                break;
            }
            let cumulative = cdf(closest.iter().zip(&weights).map(|(v, w)| v * w))?;
            let mut minimum = f64::INFINITY;
            for _ in 0..trials {
                let id = draw(&cumulative, rng);
                distances(id, &mut trial, &closest);
                let cost = potential(&trial);
                if cost < minimum {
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
            rows: vec![(0, 0.); self.len()],
            inertia: 0.,
        };
        self.reassign(centers, &mut assigned, None)?;
        Ok(assigned)
    }

    // Compare labels before overwriting them. Every row needs its exact
    // new distance both for inertia and for possible empty-cluster repair.
    fn reassign(
        self,
        centers: &Matrix,
        assigned: &mut Assignments,
        previous: Option<(&Matrix, &mut [f64])>,
    ) -> Result<bool> {
        let metric = Distances::for_search(self.x, centers, self.len())?;
        let changed = match (previous, &metric.tiles, self.x) {
            (Some((old, lower)), Some(tiles), Features::Dense(x)) => {
                tiles.reassign(x, old, centers, &mut assigned.rows, lower)
            }
            (previous, _, _) => {
                // A failed packing allocation must not leave stale bounds.
                if let Some((_, lower)) = previous {
                    lower.fill(0.);
                }
                assigned
                    .rows
                    .par_iter_mut()
                    .with_min_len(512)
                    .enumerate()
                    .map(|(i, pair)| {
                        let old = pair.0;
                        *pair = metric.nearest(self.row(i));
                        pair.0 != old
                    })
                    .reduce(|| false, |a, b| a | b)
            }
        };
        assigned.inertia = assigned
            .rows
            .iter()
            .enumerate()
            .map(|(i, &(_, d))| self.weight(i) * d)
            .sum();
        if !assigned.inertia.is_finite() {
            return Err("inertia overflow; rescale X or weights");
        }
        Ok(changed)
    }

    /// One Lloyd run on either the full input or the current bisection.
    pub fn lloyd(
        self,
        mut centers: Matrix,
        max_iter: usize,
        threshold: f64,
    ) -> Result<(Matrix, Assignments, usize)> {
        #[cfg(target_os = "macos")]
        let (start, converged) = products::advance(self, &mut centers, max_iter, threshold);
        #[cfg(not(target_os = "macos"))]
        let (start, converged) = (0, false);
        // Always compute final distances and inertia with the ordered scan.
        // If a product step was inconclusive, resume at its input centers.
        let mut assigned = self.assign(&centers)?;
        if converged {
            return Ok((centers, assigned, start));
        }
        let mut lower = None;
        let mut iterations = start;
        let mut changed = true;
        while iterations < max_iter {
            iterations += 1;
            if !changed {
                break;
            }
            let (next, _) = self.update(&centers, &assigned, None)?;
            let moved = shift(&centers, &next);
            // Early center moves are large. Skip the extra work altogether
            // if the first two updates already stabilized the partition.
            if iterations - start == 3 && iterations < max_iter {
                lower = bounds::workspace(self, &centers);
            }
            changed = self.reassign(
                &next,
                &mut assigned,
                lower.as_deref_mut().map(|v| (&centers, v)),
            )?;
            centers = next;
            if moved <= threshold {
                break;
            }
        }
        Ok((centers, assigned, iterations))
    }

    /// Sum in sample order for reproducibility, including repeated row IDs.
    pub fn update(
        self,
        centers: &Matrix,
        assignments: &Assignments,
        previous: Option<&Vector>,
    ) -> Result<(Matrix, Vector)> {
        let k = centers.nrows();
        let mut mass = Vector::zeros(k);
        let mut sums = Matrix::zeros(centers.dim());
        // For weighted singletons, multiplying and dividing by the same
        // weight can move a center by an ulp. Track positive rows only.
        // XOR lets empty-cluster repair remove a row and recover the sole
        // remaining position without keeping a list for every cluster.
        let mut support = self.weights.map(|_| vec![(0_usize, 0_usize); k]);
        let dense = match self.x {
            Features::Dense(x) if x.ncols() >= 16 => x.as_slice(),
            _ => None,
        };
        let p = centers.ncols();
        if let Some(data) = dense
            && self.ids.is_none()
            && self.weights.is_none()
            && previous.is_none()
        {
            // For an unweighted full batch, count and accumulate in one pass.
            let dest = sums.as_slice_mut().unwrap();
            for (&(j, _), row) in assignments.rows.iter().zip(data.chunks_exact(p)) {
                mass[j] += 1.;
                for (total, value) in dest[j * p..(j + 1) * p].iter_mut().zip(row) {
                    *total += value;
                }
            }
        } else {
            for (i, &(j, _)) in assignments.rows.iter().enumerate() {
                let w = self.weight(i);
                mass[j] += w;
                if let Some(rows) = &mut support
                    && w > 0.
                {
                    rows[j].0 += 1;
                    rows[j].1 ^= i;
                }
            }
            if let Some(counts) = previous {
                for (j, &old) in counts.iter().enumerate() {
                    if mass[j] > 0. {
                        sums.row_mut(j).scaled_add(old, &centers.row(j));
                    }
                }
            }
            if let Some(data) = dense {
                let dest = sums.as_slice_mut().unwrap();
                for (i, &(j, _)) in assignments.rows.iter().enumerate() {
                    let start = self.row(i) * p;
                    let weight = self.weight(i);
                    for (total, &value) in dest[j * p..(j + 1) * p]
                        .iter_mut()
                        .zip(&data[start..start + p])
                    {
                        *total += weight * value;
                    }
                }
            } else {
                for (i, &(j, _)) in assignments.rows.iter().enumerate() {
                    let w = self.weight(i);
                    self.x.visit(self.row(i), |c, v| sums[[j, c]] += w * v);
                }
            }
        }
        if previous.is_none() && mass.as_slice().unwrap().contains(&0.) {
            // Lloyd's empty-cluster repair moves the furthest observations.
            let mut far: Vec<_> = (0..self.len()).collect();
            far.sort_unstable_by(|&a, &b| {
                assignments.rows[b]
                    .1
                    .total_cmp(&assignments.rows[a].1)
                    .then(a.cmp(&b))
            });
            let mut far = far.into_iter();
            for j in 0..k {
                if mass[j] != 0. {
                    continue;
                }
                let Some(i) = far.find(|&i| {
                    let (from, d) = assignments.rows[i];
                    d > 0. && self.weight(i) > 0. && mass[from] > self.weight(i)
                }) else {
                    break;
                };
                let from = assignments.rows[i].0;
                let w = self.weight(i);
                self.x.visit(self.row(i), |c, v| {
                    sums[[from, c]] -= w * v;
                    sums[[j, c]] = w * v;
                });
                mass[from] -= w;
                mass[j] = w;
                if let Some(rows) = &mut support {
                    rows[from].0 -= 1;
                    rows[from].1 ^= i;
                    rows[j] = (1, i);
                }
            }
        }
        for j in 0..k {
            let old = previous.map_or(0., |v| v[j]);
            if old == 0.
                && let Some(&(1, i)) = support.as_ref().map(|rows| &rows[j])
            {
                self.copy_row(i, &mut sums, j);
                mass[j] = self.weight(i);
                continue;
            }
            let mut sum = sums.row_mut(j);
            let added = mass[j];
            mass[j] += old;
            if added > 0. {
                sum *= mass[j].recip();
            } else if previous.is_some() {
                sum.assign(&centers.row(j));
            }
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
    pub rows: Vec<(usize, f64)>,
    pub inertia: f64,
}

impl Assignments {
    pub fn labels(&self) -> Labels {
        Labels::from_iter(self.rows.iter().map(|p| p.0))
    }
}

fn closest(distances: impl Iterator<Item = f64>) -> (usize, f64) {
    distances
        .enumerate()
        .fold((0, f64::INFINITY), |best, next| {
            if next.1 < best.1 { next } else { best }
        })
}

// Keep several independent sums in flight per pass over a row, without
// rounding every partial group up to another eight centers.
enum Tiles {
    Eight(Vec<[f64; 8]>),
    Ten(Vec<[f64; 10]>),
    Twelve(Vec<[f64; 12]>),
}

impl Tiles {
    const MAX_VALUES: usize = (8 << 20) / size_of::<f64>();

    fn new(centers: &Matrix) -> Option<Self> {
        let k = centers.nrows();
        // Prefer the original eight lanes when padding costs the same.
        match [8, 10, 12]
            .into_iter()
            .min_by_key(|&n| k.next_multiple_of(n))?
        {
            8 => Self::pack(centers).map(Self::Eight),
            10 => Self::pack(centers).map(Self::Ten),
            _ => Self::pack(centers).map(Self::Twelve),
        }
    }

    fn pack<const N: usize>(centers: &Matrix) -> Option<Vec<[f64; N]>> {
        let (k, p) = centers.dim();
        let len = k.div_ceil(N) * p;
        if len > Self::MAX_VALUES / N {
            return None;
        }
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(len).ok()?;
        for first in (0..k).step_by(N) {
            for j in 0..p {
                // Padding duplicates the final center, so it cannot win a tie.
                tiles.push(std::array::from_fn(|i| {
                    centers[[(first + i).min(k - 1), j]]
                }));
            }
        }
        Some(tiles)
    }

    // Keep reduction outside the arithmetic kernel. Inlining it can make
    // LLVM unpack and repack vector sums on every feature for non-powers of two.
    #[inline(never)]
    fn distances<const N: usize>(tile: &[[f64; N]], row: &[f64]) -> [f64; N] {
        let mut sums = [0.; N];
        // Vectorize across centers while retaining feature-order sums.
        // Subtracting the coordinates first also preserves near ties.
        for (&value, axis) in row.iter().zip(tile) {
            for i in 0..N {
                sums[i] += (value - axis[i]).powi(2);
            }
        }
        sums
    }

    fn nearest(&self, row: &[f64]) -> (usize, f64) {
        fn scan<const N: usize>(tiles: &[[f64; N]], row: &[f64]) -> (usize, f64) {
            closest(
                tiles
                    .chunks_exact(row.len())
                    .flat_map(|tile| Tiles::distances(tile, row)),
            )
        }
        match self {
            Self::Eight(tiles) => scan(tiles, row),
            Self::Ten(tiles) => scan(tiles, row),
            Self::Twelve(tiles) => scan(tiles, row),
        }
    }
}

// CSR queries subtract the energy of covered coordinates from a center's
// total. Even when the difference is nonzero, rounded totals can turn two
// distinct omitted costs into a tie. Keep the low parts until subtraction.
#[derive(Default)]
struct Energy {
    sum: f64,
    low: f64,
    nonzero: usize,
}

impl Energy {
    fn add(&mut self, value: f64) {
        self.nonzero += usize::from(value != 0.);
        let term = value * value;
        let next = self.sum + term;
        self.low += roundoff(self.sum, term, next);
        self.sum = next;
    }
}

pub(super) struct Distances<'a> {
    x: Features<'a>,
    centers: &'a Matrix,
    energy: Vec<Energy>,
    tiles: Option<Tiles>,
}

impl<'a> Distances<'a> {
    pub fn new(x: Features<'a>, centers: &'a Matrix) -> Result<Self> {
        check(centers, x.shape().1)?;
        let energy = match x {
            Features::Dense(_) => vec![],
            Features::Sparse(_) => centers
                .rows()
                .into_iter()
                .map(|row| {
                    let mut total = Energy::default();
                    for &v in row {
                        total.add(v);
                    }
                    total
                })
                .collect(),
        };
        Ok(Self {
            x,
            centers,
            energy,
            tiles: None,
        })
    }

    fn for_search(x: Features<'a>, centers: &'a Matrix, rows: usize) -> Result<Self> {
        let mut metric = Self::new(x, centers)?;
        let (k, p) = centers.dim();
        // Amortize packing over the row scan. Leave small or strided
        // searches on the direct path.
        if p >= 16
            && k >= 4
            && rows >= k.max(32)
            && centers.is_standard_layout()
            && matches!(x, Features::Dense(a) if a.is_standard_layout())
        {
            metric.tiles = Tiles::new(centers);
        }
        Ok(metric)
    }

    fn nearest(&self, i: usize) -> (usize, f64) {
        if let Features::Dense(x) = self.x
            && let Some(data) = x.as_slice()
            && let Some(centers) = self.centers.as_slice()
        {
            let p = x.ncols();
            let row = &data[i * p..(i + 1) * p];
            if let Some(tiles) = &self.tiles {
                return tiles.nearest(row);
            }
            // For spatial data, load the query coordinates once. Subtract
            // directly rather than cancelling squared norms at large offsets.
            return match row {
                [x] => closest(centers.iter().map(|a| (x - a).powi(2))),
                [x, y] => closest(
                    centers
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[a, b]| (x - a).powi(2) + (y - b).powi(2)),
                ),
                [x, y, z] => closest(
                    centers
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|[a, b, c]| (x - a).powi(2) + (y - b).powi(2) + (z - c).powi(2)),
                ),
                _ => closest(
                    centers
                        .chunks_exact(p)
                        .map(|center| row.iter().zip(center).map(|(a, b)| (a - b).powi(2)).sum()),
                ),
            };
        }
        closest((0..self.centers.nrows()).map(|j| self.squared(i, j)))
    }

    pub fn squared(&self, i: usize, j: usize) -> f64 {
        let center = self.centers.row(j);
        match self.x {
            Features::Dense(a) => distance2(a.row(i), center),
            Features::Sparse(a) => {
                let mut sum = 0.;
                let mut included = Energy::default();
                for (c, v) in a.row(i) {
                    sum += (v - center[c]).powi(2);
                    included.add(center[c]);
                }
                let total = &self.energy[j];
                if included.nonzero == total.nonzero {
                    return sum;
                }
                let omitted = (total.sum - included.sum) + (total.low - included.low);
                // Check cancellation before adding the residuals on stored
                // coordinates. They can hide a lost contribution from an
                // implicit zero and turn a strict nearest center into a tie.
                if omitted > total.sum * 1e-10 {
                    sum + omitted
                } else {
                    squared_distance(self.x, i, self.centers.into(), j)
                }
            }
        }
    }
}

// Prediction needs no per-row distance storage. Keep the inertia overflow
// check with a bounded number of partial sums merged in input order.
pub(super) fn nearest_labels(x: Features<'_>, centers: &Matrix) -> Result<Labels> {
    // Every dense distance visits every coordinate. With finite centers, a
    // NaN or infinity leaves the row's best distance at infinity. Let the
    // inertia check catch it instead of reading the entire query twice.
    if !matches!(x, Features::Dense(a) if !a.is_empty() && a.ncols() == centers.ncols()) {
        x.validate(|_| true)?;
    }
    let metric = Distances::for_search(x, centers, x.shape().0)?;
    let mut labels = vec![0; x.shape().0];
    let size = prediction_partition(labels.len());
    let sums: Vec<f64> = labels
        .par_chunks_mut(size)
        .enumerate()
        .map(|(block, rows)| {
            let mut total = 0.;
            for (i, label) in rows.iter_mut().enumerate() {
                let (j, d) = metric.nearest(block * size + i);
                *label = j;
                total += d;
            }
            total
        })
        .collect();
    if !sums.into_iter().sum::<f64>().is_finite() {
        x.validate(|_| true)?;
        return Err("inertia overflow; rescale X or weights");
    }
    Ok(Labels::from_vec(labels))
}

fn prediction_partition(rows: usize) -> usize {
    1024.max(rows.div_ceil(64))
}

/// Predict from a succession of owned, row-major dense blocks. Copy sizes
/// may vary; the distance sums still follow the full query's partitions.
pub struct DenseKMeansPrediction<'a> {
    centers: &'a Matrix,
    labels: Vec<usize>,
    sums: Vec<f64>,
    filled: usize,
    partition: usize,
}

impl DenseKMeansPrediction<'_> {
    pub fn push(&mut self, rows: &Matrix) -> Result<()> {
        let count = rows.nrows();
        if rows.is_empty() || !rows.is_standard_layout() || count > self.labels.len() - self.filled
        {
            return Err("invalid dense prediction block");
        }
        let end = self.filled + count;
        let x = Features::Dense(rows);
        let metric = Distances::for_search(x, self.centers, self.labels.len())?;
        let mut distances = vec![0.; count];
        self.labels[self.filled..end]
            .par_iter_mut()
            .zip(&mut distances)
            .with_min_len(64)
            .enumerate()
            .for_each(|(i, (label, distance))| (*label, *distance) = metric.nearest(i));
        // A block can overflow on finite data. Keep checking later blocks
        // for nonfinite inputs before returning a whole-query overflow.
        if distances.iter().any(|d| !d.is_finite()) {
            x.validate(|_| true)?;
        }
        for (i, distance) in distances.into_iter().enumerate() {
            self.sums[(self.filled + i) / self.partition] += distance;
        }
        self.filled = end;
        Ok(())
    }

    pub fn finish(self) -> Result<Labels> {
        if self.filled != self.labels.len() {
            return Err("incomplete dense prediction");
        }
        if !self.sums.into_iter().sum::<f64>().is_finite() {
            return Err("inertia overflow; rescale X or weights");
        }
        Ok(Labels::from_vec(self.labels))
    }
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
            for (j, d) in row.iter_mut().enumerate() {
                *d = metric.squared(i, j).sqrt();
            }
        });
    check(&out, centers.nrows())?;
    Ok(out)
}

impl Clusters {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        nearest_labels(x.into(), &self.centers)
    }
    /// Start a fixed-length dense prediction whose rows will be supplied in blocks.
    #[doc(hidden)]
    pub fn dense_prediction(&self, rows: usize) -> Result<DenseKMeansPrediction<'_>> {
        if rows == 0 {
            return Err("expected a nonempty matrix without NaN, infinity or out-of-domain values");
        }
        let partition = prediction_partition(rows);
        Ok(DenseKMeansPrediction {
            centers: &self.centers,
            labels: vec![0; rows],
            sums: vec![0.; rows.div_ceil(partition)],
            filled: 0,
            partition,
        })
    }
    /// Distance to every center in cluster-ID order.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        transform(x.into(), &self.centers)
    }
    pub fn score<'a>(&self, x: impl Into<Features<'a>>) -> Result<f64> {
        Ok(-Batch::new(x.into(), None)?.assign(&self.centers)?.inertia)
    }
    pub fn score_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<f64> {
        Ok(-Batch::new(x.into(), Some(w))?
            .assign(&self.centers)?
            .inertia)
    }
}

pub(super) fn shift(a: &Matrix, b: &Matrix) -> f64 {
    a.iter().zip(b).map(|(u, v)| (u - v).powi(2)).sum()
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
        self.fit_batch(batch, init, n_init, tol, batch.x.shape().1)
    }

    fn fit_batch(
        &self,
        batch: Batch<'_>,
        init: &CentroidInit,
        n_init: Option<usize>,
        tol: f64,
        width: usize,
    ) -> Result<Clusters> {
        if self.max_iter == 0 {
            return Err("max_iter must be positive");
        }
        let threshold = batch.tolerance_for_width(tol, width)?;
        let seed: u32 = self.seed.try_into().map_err(|_| "expected 32-bit seed")?;
        let mut rng = Mt19937::new(seed);
        let mut best: Option<Clusters> = None;
        for _ in 0..restarts(init, n_init, 10)? {
            let start = batch.initialize(init, self.n_clusters, &mut rng)?;
            let (centers, assigned, iterations) = batch.lloyd(start, self.max_iter, threshold)?;
            if best.as_ref().is_none_or(|m| assigned.inertia < m.inertia) {
                best = Some(Clusters {
                    centers,
                    labels: assigned.labels(),
                    inertia: assigned.inertia,
                    iterations,
                });
            }
        }
        best.ok_or("no initialization")
    }
}
