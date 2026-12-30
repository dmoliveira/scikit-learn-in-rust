use super::projection::orient;
use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    covariance::{CovarianceStats, Shrinkage, symmetric_eigen},
};
use std::collections::BTreeMap;

const TOLERANCE: f64 = 1e-12;

/// How to combine trial covariances separately within each class.
#[derive(Clone, Copy, Debug, Default)]
pub enum CspWeighting {
    /// Every trial has the same weight, regardless of the number of samples.
    #[default]
    Trials,
    /// Average trials within each observed group and class, then average
    /// those groups equally. A group absent from a class has no effect on it.
    Groups,
}

/// Order in which to retain filters from the generalized eigenspectrum.
#[derive(Clone, Copy, Debug, Default)]
pub enum CspOrder {
    /// Largest eigenvalues first; these favor the first sorted class.
    #[default]
    Descending,
    /// Take largest, smallest, second largest, second smallest, and so on.
    Alternating,
}

/// Binary common spatial patterns for repeated time-by-channel trials.
///
/// Fit only on the training trials of each split. The two averaged class
/// covariances, `A` for the lower label and `B` for the higher label, give
/// `A w = λ (A+B) w`. Filters are normalized under `A+B`. If the smallest
/// eigenvalue of `A+B` is at most `1e-12` times its largest, fitting fails.
/// Positive shrinkage can make a singular sum full rank.
///
/// ```
/// use sklearn_rust::{array, decomposition::{CommonSpatialPatterns, CspWeighting}};
/// let u = array![[1., 1.], [-1., -1.]];
/// let v = array![[1., -1.], [-1., 1.]];
/// let model = CommonSpatialPatterns {
///     weighting: CspWeighting::Groups,
///     ..Default::default()
/// }.fit(&[u, v.clone(), v.clone(), v.clone(), v], &array![0, 0, 0, 1, 1],
///       Some(&[1, 2, 2, 1, 2]))?;
/// assert!((model.eigenvalues()[1] - 1. / 3.).abs() < 1e-12);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct CommonSpatialPatterns {
    /// Retain every channel if `None`; otherwise take this many filters.
    pub n_components: Option<usize>,
    pub weighting: CspWeighting,
    pub order: CspOrder,
    /// Divide each trial covariance by its trace before averaging or scoring.
    pub trace_normalize: bool,
    /// Mix each class mean with a scaled identity of the same trace.
    pub shrinkage: f64,
    /// Clamp projected powers below this positive value before taking logs.
    pub power_floor: f64,
}

impl Default for CommonSpatialPatterns {
    fn default() -> Self {
        Self {
            n_components: None,
            weighting: CspWeighting::Trials,
            order: CspOrder::Descending,
            trace_normalize: true,
            shrinkage: 0.,
            power_floor: 1e-14,
        }
    }
}

impl CommonSpatialPatterns {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components: Some(n_components),
            ..Self::default()
        }
    }

    /// Center each trial across its time axis and use population covariance.
    /// Trials need at least two time samples and a common channel order.
    pub fn fit(
        &self,
        trials: &[Matrix],
        y: &Labels,
        groups: Option<&[usize]>,
    ) -> Result<FittedCommonSpatialPatterns> {
        let p = trials.first().map_or(0, Matrix::ncols);
        self.fit_with(trials.len(), p, y, groups, |i| {
            trial_covariance(&trials[i], p, self.trace_normalize)
        })
    }

    /// Fit on already centered trial covariances, in the same channel order.
    /// Require finite symmetric positive semidefinite matrices of nonzero
    /// trace, allowing relative roundoff of `1e-12` in symmetry and spectrum.
    pub fn fit_covariances(
        &self,
        covariances: &[Matrix],
        y: &Labels,
        groups: Option<&[usize]>,
    ) -> Result<FittedCommonSpatialPatterns> {
        let p = covariances.first().map_or(0, Matrix::ncols);
        self.fit_with(covariances.len(), p, y, groups, |i| {
            checked_covariance(&covariances[i], p, self.trace_normalize)
        })
    }

    fn fit_with(
        &self,
        trials: usize,
        p: usize,
        y: &Labels,
        groups: Option<&[usize]>,
        mut covariance: impl FnMut(usize) -> Result<Matrix>,
    ) -> Result<FittedCommonSpatialPatterns> {
        let components = self.n_components.unwrap_or(p);
        if !(1..=p).contains(&components) {
            return Err("expected 1 <= n_components <= channel count");
        }
        matrix_len(p, p)?;
        if !(0. ..=1.).contains(&self.shrinkage)
            || !self.power_floor.is_finite()
            || self.power_floor <= 0.
        {
            return Err("expected shrinkage in [0, 1] and a finite positive power floor");
        }
        let grouped = matches!(self.weighting, CspWeighting::Groups);
        if y.len() != trials
            || groups.is_some_and(|ids| ids.len() != trials)
            || (grouped && groups.is_none())
        {
            return Err("expected one label and, for group weighting, one group per trial");
        }
        let lo = y.iter().min().ok_or("expected two classes")?;
        let hi = y.iter().max().unwrap();
        if lo == hi || y.iter().any(|v| v != lo && v != hi) {
            return Err("expected exactly two classes");
        }
        let groups = groups.filter(|_| grouped);
        let key = |i, label| (usize::from(label == hi), groups.map_or(0, |ids| ids[i]));
        let mut counts = BTreeMap::new();
        for (i, label) in y.iter().enumerate() {
            *counts.entry(key(i, label)).or_insert(0_usize) += 1;
        }
        let mut n_groups = [0; 2];
        for &(class, _) in counts.keys() {
            n_groups[class] += 1;
        }
        // A trial's group contributes the same total weight as any other
        // observed group in its class. No need to store a covariance per group.
        let mut means = [Matrix::zeros((p, p)), Matrix::zeros((p, p))];
        for (i, label) in y.iter().enumerate() {
            let (class, group) = key(i, label);
            let cov = covariance(i)?;
            let weight = 1. / (counts[&(class, group)] as f64 * n_groups[class] as f64);
            means[class].scaled_add(weight, &cov);
        }
        let group_support = grouped.then(|| CspGroupSupport::from_counts(&counts, n_groups));
        self.solve(means, [*lo, *hi], components, group_support)
    }

    fn solve(
        &self,
        [mut a, mut b]: [Matrix; 2],
        classes: [usize; 2],
        components: usize,
        group_support: Option<CspGroupSupport>,
    ) -> Result<FittedCommonSpatialPatterns> {
        // Scale both matrices together so that their sum cannot overflow.
        // Reinsert these covariance units when normalizing the filters.
        let scale = a.iter().chain(&b).map(|x| x.abs()).fold(0., f64::max);
        if scale == 0. || !scale.is_finite() {
            return Err("invalid average covariance; rescale the trials");
        }
        let p = a.ncols();
        for mean in [&mut a, &mut b] {
            mean.mapv_inplace(|v| v / scale);
            let diagonal = mean.diag().sum() / p as f64;
            *mean *= 1. - self.shrinkage;
            mean.diag_mut()
                .mapv_inplace(|v| v + self.shrinkage * diagonal);
        }
        let (values, vectors) = symmetric_eigen(&(&a + &b))?;
        if values[p - 1] <= TOLERANCE * values[0] {
            return Err("combined covariance is rank deficient; increase shrinkage");
        }
        let white = vectors / values.mapv(f64::sqrt);
        let mut projected = white.t().dot(&a.dot(&white));
        for i in 0..p {
            for j in (i + 1)..p {
                let value = projected[[i, j]].midpoint(projected[[j, i]]);
                projected[[i, j]] = value;
                projected[[j, i]] = value;
            }
        }
        let (values, vectors) = symmetric_eigen(&projected)?;
        let indices: Vec<_> = (0..components)
            .map(|i| match self.order {
                CspOrder::Descending => i,
                CspOrder::Alternating if i % 2 == 0 => i / 2,
                CspOrder::Alternating => p - 1 - i / 2,
            })
            .collect();
        // Roundoff can put eigenvalues just outside [0, 1]. Large departures
        // indicate that the two whitened class covariances are not PSD.
        if values.iter().any(|v| !(-1e-5..=1. + 1e-5).contains(v)) {
            return Err("invalid generalized eigenvalue; increase shrinkage");
        }
        let eigenvalue = |i: usize| values[i].clamp(0., 1.);
        let eigenvalues = Vector::from_iter(indices.iter().map(|&i| eigenvalue(i)));
        let selection_boundaries = if components == p {
            [None, None]
        } else {
            let upper = match self.order {
                CspOrder::Descending => components,
                CspOrder::Alternating => components.div_ceil(2),
            };
            let lower = components - upper;
            let boundary = |kept_index, dropped_index| CspSelectionBoundary {
                kept_index,
                dropped_index,
                kept_eigenvalue: eigenvalue(kept_index),
                dropped_eigenvalue: eigenvalue(dropped_index),
            };
            [
                Some(boundary(upper - 1, upper)),
                (lower > 0).then(|| boundary(p - lower, p - lower - 1)),
            ]
        };
        let mut filters = white
            .dot(&vectors.select(Axis(1), &indices))
            .reversed_axes();
        filters /= scale.sqrt();
        check(&filters, p)?;
        orient(&mut filters);
        Ok(FittedCommonSpatialPatterns {
            filters,
            eigenvalues,
            selection_boundaries,
            classes,
            group_support,
            trace_normalize: self.trace_normalize,
            power_floor: self.power_floor,
        })
    }
}

fn matrix_len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or("spatial covariance or output is too large")
}

fn trial_covariance(trial: &Matrix, p: usize, normalize: bool) -> Result<Matrix> {
    check(trial, p)?;
    if trial.nrows() < 2 {
        return Err("a spatial trial needs at least two time samples");
    }
    // Translate first so a large common offset does not hide small changes.
    // If a difference overflows, scale by two before translating.
    let mut centered = trial - &trial.row(0);
    let mut extra_shift = 0;
    if centered.iter().any(|x| !x.is_finite()) {
        centered = trial * 0.5;
        let first = centered.row(0).to_owned();
        centered -= &first;
        extra_shift = 1;
    }
    let scale = centered.iter().map(|x| x.abs()).fold(0., f64::max);
    let (_, shift) = libm::frexp(scale);
    centered.mapv_inplace(|v| libm::scalbn(v, -shift));
    let fit =
        CovarianceStats::from_batch(&centered, false)?.estimate(Shrinkage::Fixed(0.), false)?;
    let mut covariance = fit.covariance().clone();
    if !normalize {
        covariance.mapv_inplace(|v| libm::scalbn(v, 2 * (shift + extra_shift)));
    }
    finish_covariance(covariance, normalize)
}

fn checked_covariance(covariance: &Matrix, p: usize, normalize: bool) -> Result<Matrix> {
    check(covariance, p)?;
    if covariance.nrows() != p {
        return Err("expected a square covariance with the fitted channel count");
    }
    let scale = covariance.iter().map(|v| v.abs()).fold(0., f64::max);
    if scale == 0. || covariance.diag().iter().any(|&v| v < 0.) {
        return Err("expected a positive semidefinite covariance with nonzero trace");
    }
    let mut symmetric = covariance.clone();
    for i in 0..p {
        for j in (i + 1)..p {
            let (a, b) = (symmetric[[i, j]], symmetric[[j, i]]);
            if (a / scale - b / scale).abs() > TOLERANCE {
                return Err("trial covariance is not symmetric");
            }
            let value = a.midpoint(b);
            symmetric[[i, j]] = value;
            symmetric[[j, i]] = value;
        }
    }
    let scaled = symmetric.mapv(|v| v / scale);
    let (values, _) = symmetric_eigen(&scaled)?;
    if values[p - 1] < -TOLERANCE * values[0] {
        return Err("trial covariance is not positive semidefinite");
    }
    finish_covariance(if normalize { scaled } else { symmetric }, normalize)
}

fn finish_covariance(mut covariance: Matrix, normalize: bool) -> Result<Matrix> {
    let trace = covariance.diag().sum();
    if !trace.is_finite() || trace <= 0. || covariance.iter().any(|v| !v.is_finite()) {
        return Err("expected a finite trial covariance with positive trace");
    }
    if normalize {
        covariance /= trace;
    }
    Ok(covariance)
}

/// A cut between adjacent retained and discarded generalized eigenvalues.
///
/// Indices are zero-based in the full descending spectrum. The values use the
/// same `[0, 1]` clamp as [`FittedCommonSpatialPatterns::eigenvalues`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CspSelectionBoundary {
    pub kept_index: usize,
    pub dropped_index: usize,
    pub kept_eigenvalue: f64,
    pub dropped_eigenvalue: f64,
}

impl CspSelectionBoundary {
    /// Absolute eigenvalue separation at the cut.
    pub fn gap(self) -> f64 {
        (self.kept_eigenvalue - self.dropped_eigenvalue).abs()
    }
}

/// Training group overlap for a group-weighted spatial pattern fit.
///
/// Per-class counts use the fitted model's sorted class labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CspGroupSupport {
    /// Number of groups observed in each class.
    pub groups_per_class: [usize; 2],
    /// Number of groups observed in both classes.
    pub shared_groups: usize,
    /// Number of training trials in each class belonging to the shared groups.
    pub shared_trials_per_class: [usize; 2],
}

impl CspGroupSupport {
    fn from_counts(counts: &BTreeMap<(usize, usize), usize>, groups_per_class: [usize; 2]) -> Self {
        let mut support = Self {
            groups_per_class,
            shared_groups: 0,
            shared_trials_per_class: [0; 2],
        };
        for (&(_, group), &lower_count) in counts.range(..(1, 0)) {
            if let Some(&upper_count) = counts.get(&(1, group)) {
                support.shared_groups += 1;
                support.shared_trials_per_class[0] += lower_count;
                support.shared_trials_per_class[1] += upper_count;
            }
        }
        support
    }
}

/// Fitted filters and eigenvalues in output order.
#[derive(Clone, Debug)]
pub struct FittedCommonSpatialPatterns {
    filters: Matrix,
    eigenvalues: Vector,
    selection_boundaries: [Option<CspSelectionBoundary>; 2],
    classes: [usize; 2],
    group_support: Option<CspGroupSupport>,
    trace_normalize: bool,
    power_floor: f64,
}

impl FittedCommonSpatialPatterns {
    /// One row per filter and one column per channel.
    pub fn filters(&self) -> &Matrix {
        &self.filters
    }

    /// Generalized eigenvalues in the same order as [`Self::filters`].
    pub fn eigenvalues(&self) -> &Vector {
        &self.eigenvalues
    }

    /// List truncation cuts in descending spectral order. Alternating
    /// selection can have two cuts; retaining every channel has none.
    ///
    /// A small gap flags a retained direction that may be sensitive to
    /// perturbations of the training covariances. There is no universal
    /// threshold or estimate of held-out performance.
    ///
    /// ```
    /// use sklearn_rust::{array, decomposition::CommonSpatialPatterns};
    /// let a = array![[3., 0.], [0., 1.]];
    /// let b = array![[1., 0.], [0., 3.]];
    /// let fit = CommonSpatialPatterns::new(1).fit_covariances(&[a, b], &array![4, 9], None)?;
    /// let cut = fit.selection_boundaries().next().unwrap();
    /// assert_eq!((cut.kept_index, cut.dropped_index), (0, 1));
    /// assert!((cut.gap() - 0.5).abs() < 1e-12);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn selection_boundaries(&self) -> impl Iterator<Item = CspSelectionBoundary> + '_ {
        self.selection_boundaries.iter().flatten().copied()
    }

    /// Eigenvalues close to one favor the lower label.
    pub fn classes(&self) -> [usize; 2] {
        self.classes
    }

    /// Count training group overlap in [`Self::classes`] order. Returns
    /// `None` for trial weighting, and a report with zero shared groups when
    /// a group-weighted fit has disjoint class support.
    pub fn group_support(&self) -> Option<CspGroupSupport> {
        self.group_support
    }

    /// One row of log projected powers per query trial. No labels, groups or
    /// shrinkage are used at query time. An empty slice yields zero rows.
    pub fn transform(&self, trials: &[Matrix]) -> Result<Matrix> {
        self.transform_with(trials.len(), |i| {
            trial_covariance(&trials[i], self.filters.ncols(), self.trace_normalize)
        })
    }

    /// The same powers from caller-supplied centered covariances.
    pub fn transform_covariances(&self, covariances: &[Matrix]) -> Result<Matrix> {
        self.transform_with(covariances.len(), |i| {
            checked_covariance(&covariances[i], self.filters.ncols(), self.trace_normalize)
        })
    }

    fn transform_with(
        &self,
        rows: usize,
        mut covariance: impl FnMut(usize) -> Result<Matrix>,
    ) -> Result<Matrix> {
        let components = self.filters.nrows();
        let len = matrix_len(rows, components)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(len)
            .map_err(|_| "cannot allocate spatial powers")?;
        for i in 0..rows {
            let cov = covariance(i)?;
            for filter in self.filters.rows() {
                let power = filter.dot(&cov.dot(&filter));
                if !power.is_finite() {
                    return Err("non-finite projected power; rescale the trials");
                }
                output.push(power.max(self.power_floor).ln());
            }
        }
        Matrix::from_shape_vec((rows, components), output)
            .map_err(|_| "invalid spatial output shape")
    }
}
