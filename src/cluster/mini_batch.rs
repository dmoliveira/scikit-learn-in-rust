//! Weighted mini-batch updates. `fit` samples row indices with replacement;
//! `partial_fit` uses the supplied batch once, applying weights directly.
use super::centroid::{Batch, CentroidInit, cdf, draw, nearest_labels, restarts, shift, transform};
use crate::{Labels, Matrix, Result, Vector, csr::Features, mt19937::Mt19937};

/// Online k-means. Provide at least `n_clusters` rows in the first batch.
/// Later batches can contain as little as a single row.
///
/// ```
/// use sklearn_rust::{array, cluster::MiniBatchKMeans};
/// let mut fit = MiniBatchKMeans::new(2).partial_fit(&array![[0.],[2.],[8.],[10.]])?;
/// fit.partial_fit(&array![[1.]])?;
/// let labels = fit.predict(&array![[0.], [2.], [9.]])?;
/// assert_eq!(labels[0],labels[1]);
/// assert_ne!(labels[0],labels[2]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct MiniBatchKMeans {
    pub n_clusters: usize,
    pub init: CentroidInit,
    pub seed: u32,
    pub batch_size: usize,
    pub max_iter: usize,
    /// Stop on a small center shift relative to feature variance (zero disables).
    pub tol: f64,
    /// Patience in steps for exponentially smoothed inertia. `None` disables.
    pub max_no_improvement: Option<usize>,
    /// Sample size for initialization. If a draw contains too few rows
    /// with positive weight, initialize that run from the full batch.
    pub init_size: Option<usize>,
    pub n_init: Option<usize>,
    /// Replace centers below this fraction of the largest cluster weight.
    /// Zero disables reassignment.
    pub reassignment_ratio: f64,
    /// Compute final assignments on the full input to `fit` or the latest
    /// batch supplied to `partial_fit`. Disable to avoid keeping labels.
    pub compute_labels: bool,
}

impl Default for MiniBatchKMeans {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            init: CentroidInit::default(),
            seed: 0,
            batch_size: 1024,
            max_iter: 100,
            tol: 0.,
            max_no_improvement: Some(10),
            init_size: None,
            n_init: None,
            reassignment_ratio: 0.01,
            compute_labels: true,
        }
    }
}

/// Fitted streaming state. Only centers, their effective weights, the seeded
/// generator and a few counters are required to continue learning.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MiniBatchClusters {
    centers: Matrix,
    counts: Vector,
    rng: Mt19937,
    batch_size: usize,
    since: usize,
    ratio: f64,
    compute_labels: bool,
    seen: usize,
    pub n_steps: usize,
    /// Number of (possibly partial) epochs from `fit`.
    pub n_iter: Option<usize>,
    pub labels: Option<Labels>,
    /// With labels disabled `fit` estimates this from the moving average,
    /// while a single `partial_fit` leaves it unset.
    pub inertia: Option<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MiniBatchClusters {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            centers: Matrix,
            counts: Vector,
            rng: Mt19937,
            batch_size: usize,
            since: usize,
            ratio: f64,
            compute_labels: bool,
            seen: usize,
            n_steps: usize,
            n_iter: Option<usize>,
            labels: Option<Labels>,
            inertia: Option<f64>,
        }
        let State {
            centers,
            counts,
            rng,
            batch_size,
            since,
            ratio,
            compute_labels,
            seen,
            n_steps,
            n_iter,
            labels,
            inertia,
        } = State::deserialize(d)?;
        let k = centers.nrows();
        if centers.is_empty()
            || centers.iter().any(|v| !v.is_finite())
            || k > seen
            || counts.len() != k
            || counts.iter().any(|&v| !v.is_finite() || v < 0.)
            || !counts.iter().any(|&v| v > 0.)
            || !(1..=seen).contains(&batch_size)
            || since >= k.saturating_mul(10)
            || ratio < 0.
            || !ratio.is_finite()
            || n_steps == 0
            || n_iter.is_some_and(|v| v == 0 || v > n_steps)
            || compute_labels != labels.is_some()
            || (compute_labels && inertia.is_none())
            || labels
                .as_ref()
                .is_some_and(|a| a.is_empty() || a.len() > seen || a.iter().any(|&j| j >= k))
            || inertia.is_some_and(|v| !v.is_finite() || v < 0.)
        {
            return Err(serde::de::Error::custom("invalid mini-batch cluster state"));
        }
        Ok(Self {
            centers,
            counts,
            rng,
            batch_size,
            since,
            ratio,
            compute_labels,
            seen,
            n_steps,
            n_iter,
            labels,
            inertia,
        })
    }
}

impl MiniBatchKMeans {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            ..Self::default()
        }
    }

    fn start(&self, data: Batch<'_>, online: bool) -> Result<MiniBatchClusters> {
        let n = data.len();
        let k = self.n_clusters;
        if k == 0
            || k > n
            || self.max_iter == 0
            || self.batch_size == 0
            || self.init_size == Some(0)
            || !self.reassignment_ratio.is_finite()
            || self.reassignment_ratio < 0.
            || !self.tol.is_finite()
            || self.tol < 0.
        {
            return Err(
                "expected at least k rows, positive sizes and finite nonnegative tolerance and reassignment ratio",
            );
        }
        let runs = restarts(&self.init, self.n_init, 3)?;
        let size = self.batch_size.min(n);
        let mut init_size = self.init_size.unwrap_or_else(|| size.saturating_mul(3));
        if init_size < k {
            init_size = k.saturating_mul(3);
        }
        init_size = init_size.min(n);
        let mut rng = Mt19937::new(self.seed);
        let sample = |rng: &mut Mt19937| {
            (0..init_size)
                .map(|_| rng.interval(n - 1))
                .collect::<Vec<_>>()
        };
        // All restarts are compared on one validation sample. Even a single
        // run draws its IDs to keep subsequent seeded batches reproducible.
        let validation = if online { vec![] } else { sample(&mut rng) };
        let required = match self.init {
            CentroidInit::KMeansPlusPlus => 1,
            CentroidInit::Random => k,
            CentroidInit::Centers(_) => 0,
        };
        let mut best = None;
        let mut lowest = f64::INFINITY;
        for _ in 0..if online { 1 } else { runs } {
            let ids;
            let batch = if init_size < n {
                ids = sample(&mut rng);
                // Preserve the RNG stream for usable draws. A masked
                // subset says nothing about the mass of the whole input;
                // use it directly once instead of retrying random draws.
                if data.weights.is_some_and(|w| {
                    ids.iter().filter(|&&i| w[i] > 0.).take(required).count() < required
                }) {
                    data
                } else {
                    data.subset(&ids, false)
                }
            } else {
                data
            };
            let centers = batch.initialize(&self.init, k, &mut rng)?;
            if online || runs == 1 {
                best = Some(centers);
                break;
            }
            let loss = data.subset(&validation, false).assign(&centers)?.inertia;
            if loss < lowest {
                lowest = loss;
                best = Some(centers);
            }
        }
        Ok(MiniBatchClusters {
            centers: best.ok_or("no initialization")?,
            counts: Vector::zeros(k),
            rng,
            batch_size: size,
            since: 0,
            ratio: self.reassignment_ratio,
            compute_labels: self.compute_labels,
            seen: 0,
            n_steps: 0,
            n_iter: None,
            labels: None,
            inertia: None,
        })
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<MiniBatchClusters> {
        self.train(Batch::new(x.into(), None)?)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<MiniBatchClusters> {
        self.train(Batch::new(x.into(), Some(w))?)
    }
    fn train(&self, data: Batch<'_>) -> Result<MiniBatchClusters> {
        let mut model = self.start(data, false)?;
        let n = data.len();
        let size = model.batch_size;
        let threshold = data.tolerance(self.tol)?;
        let steps = self.max_iter.checked_mul(n).ok_or("step count overflow")? / size;
        let cumulative = data.weights.map(|w| cdf(w.iter().copied())).transpose()?;
        let mut ids = vec![0; size];
        let alpha = (2. * size as f64 / (n as f64 + 1.)).min(1.);
        let (mut smoothed, mut best, mut stale) = (0., f64::INFINITY, 0);
        for i in 0..steps {
            // The draw already accounts for weights: apply unit weights here.
            for id in &mut ids {
                *id = match &cumulative {
                    Some(c) => draw(c, &mut model.rng),
                    None => (model.rng.uniform() * n as f64) as usize,
                };
            }
            let (inertia, moved) = model.step(data.subset(&ids, true), false, threshold > 0.)?;
            let mean = inertia / size as f64;
            smoothed = if i < 2 {
                mean
            } else {
                (1. - alpha) * smoothed + alpha * mean
            };
            if i == 0 {
                continue;
            }
            if threshold > 0. && moved <= threshold {
                break;
            }
            if smoothed < best {
                best = smoothed;
                stale = 0;
            } else {
                stale += 1;
            }
            if self.max_no_improvement.is_some_and(|limit| stale >= limit) {
                break;
            }
        }
        model.n_iter = Some((model.n_steps * size).div_ceil(n));
        model.seen = n;
        if self.compute_labels {
            let final_rows = data.assign(&model.centers)?;
            model.labels = Some(final_rows.labels());
            model.inertia = Some(final_rows.inertia);
        } else {
            let estimate = smoothed * data.weights.map_or(n as f64, |w| w.sum());
            if !estimate.is_finite() {
                return Err("inertia overflow; rescale X or weights");
            }
            model.inertia = Some(estimate);
        }
        Ok(model)
    }
    pub fn partial_fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<MiniBatchClusters> {
        self.first_batch(Batch::new(x.into(), None)?)
    }
    pub fn partial_fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<MiniBatchClusters> {
        self.first_batch(Batch::new(x.into(), Some(w))?)
    }
    fn first_batch(&self, batch: Batch<'_>) -> Result<MiniBatchClusters> {
        let mut model = self.start(batch, true)?;
        model.append(batch)?;
        Ok(model)
    }
}

impl MiniBatchClusters {
    pub fn centers(&self) -> &Matrix {
        &self.centers
    }
    /// Effective weights after any low-count center replacements.
    pub fn counts(&self) -> &Vector {
        &self.counts
    }
    /// Number of input rows, independent of sample weights and epochs.
    pub fn count(&self) -> usize {
        self.seen
    }
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        self.append(Batch::new(x.into(), None)?)
    }
    pub fn partial_fit_with_sample_weight<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<()> {
        self.append(Batch::new(x.into(), Some(w))?)
    }
    fn append(&mut self, batch: Batch<'_>) -> Result<()> {
        let count = self
            .seen
            .checked_add(batch.len())
            .ok_or("sample count overflow")?;
        self.step(batch, self.compute_labels, false)?;
        self.seen = count;
        Ok(())
    }
    fn step(&mut self, batch: Batch<'_>, label: bool, measure: bool) -> Result<(f64, f64)> {
        let steps = self.n_steps.checked_add(1).ok_or("step count overflow")?;
        let assignments = batch.assign(&self.centers)?;
        let (mut centers, mut counts) =
            batch.update(&self.centers, &assignments, Some(&self.counts))?;
        let mut since = self.since.saturating_add(self.batch_size);
        let mut rng = self.rng.clone();
        if since >= 10 * self.counts.len() || self.counts.as_slice().unwrap().contains(&0.) {
            since = 0;
            if self.ratio > 0. {
                reassign(batch, &mut centers, &mut counts, self.ratio, &mut rng);
            }
        }
        let moved = if measure {
            shift(&centers, &self.centers)
        } else {
            0.
        };
        let result = if label {
            Some(batch.assign(&centers)?)
        } else {
            None
        };
        // Commit only after validation, including predictions on the new centers.
        self.labels = result.as_ref().map(|a| a.labels());
        self.inertia = result.map(|a| a.inertia);
        self.n_steps = steps;
        self.since = since;
        self.rng = rng;
        self.centers = centers;
        self.counts = counts;
        Ok((assignments.inertia, moved))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        nearest_labels(x.into(), &self.centers)
    }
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

fn reassign(
    batch: Batch<'_>,
    centers: &mut Matrix,
    counts: &mut Vector,
    ratio: f64,
    rng: &mut Mt19937,
) {
    let k = counts.len();
    let threshold = counts[crate::argmax(counts.view())] * ratio;
    let mut small: Vec<_> = (0..k).filter(|&j| counts[j] < threshold).collect();
    let limit = (batch.len() / 2).min(k - 1);
    if small.is_empty() || limit == 0 {
        return;
    }
    if small.len() > limit {
        small.sort_by(|&a, &b| counts[a].total_cmp(&counts[b]));
        small.truncate(limit);
        small.sort_unstable();
    }
    // Give replacements the smallest surviving weight to avoid immediately
    // replacing them again. RandomState.choice(replace=False) permutes first.
    let reset = (0..k)
        .filter(|j| small.binary_search(j).is_err())
        .map(|j| counts[j])
        .fold(f64::INFINITY, f64::min);
    for (j, i) in small.into_iter().zip(rng.permutation(batch.len())) {
        batch.copy_row(i, centers, j);
        counts[j] = reset;
    }
}
