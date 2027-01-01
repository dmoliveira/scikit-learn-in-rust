use super::{
    ClassificationCriterion as Criterion, Node, Tree, TreeOptions, check_features, goes_left,
};
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
use crate::profile::trees;
use crate::{
    Labels, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    metrics::deviance::half,
    sample_weight::{self, Rules},
};
use rand::{Rng, SeedableRng, rngs::StdRng};

mod best_first;
mod multiple;
mod pruning;
pub(super) use multiple::{ClassTargets, Multiple};

#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    Classes(&'a Labels, usize, Criterion),
    Numbers(&'a Vector),
}

// Specialize the same split search for single and multiple outputs. Scalar
// regression keeps its sum inline and needs no heap allocation per boundary.
pub(crate) trait Objective: Copy + Sync {
    fn rows(self) -> Result<usize>;
    fn empty(self, first: usize) -> Stats;
    fn add(self, stats: &mut Stats, row: usize, weight: f64);
    fn loss(self, stats: &Stats) -> f64;
    fn prediction(self, stats: Stats) -> Vector;
    fn pure(self, stats: &Stats) -> bool;
    /// Criterion and number of class distributions sharing each cut.
    fn classification(self) -> Option<(Criterion, usize)>;
    fn unit_gini(&self) -> Option<&Labels> {
        None
    }
}

#[derive(Clone)]
pub(crate) struct Stats {
    mass: f64,
    bins: Vector,
    sum: f64,
    moment: f64,
    first: usize,
}

fn cost(weight: f64, criterion: Criterion) -> f64 {
    match criterion {
        Criterion::Gini => weight * weight,
        _ if weight > 0. => weight * weight.log2(),
        _ => 0.,
    }
}

impl Stats {
    fn new(size: usize, first: usize) -> Self {
        Self {
            mass: 0.,
            bins: Vector::zeros(size),
            sum: 0.,
            moment: 0.,
            first,
        }
    }
    // One histogram bin changes per output, even for entropy.
    fn vote(&mut self, code: usize, criterion: Criterion, w: f64) {
        let bin = &mut self.bins[code];
        let next = *bin + w;
        self.moment += cost(next, criterion) - cost(*bin, criterion);
        *bin = next;
    }
}

impl Objective for Target<'_> {
    fn rows(self) -> Result<usize> {
        match self {
            Self::Classes(codes, _, _) => Ok(codes.len()),
            Self::Numbers(values) if values.iter().all(|v| v.is_finite()) => Ok(values.len()),
            Self::Numbers(_) => Err("tree targets must be finite"),
        }
    }
    fn empty(self, first: usize) -> Stats {
        match self {
            Self::Classes(_, k, _) => Stats::new(k, first),
            Self::Numbers(_) => Stats::new(0, first),
        }
    }
    fn add(self, stats: &mut Stats, i: usize, w: f64) {
        stats.mass += w;
        match self {
            Self::Classes(codes, _, criterion) => stats.vote(codes[i], criterion, w),
            Self::Numbers(values) => {
                // Translate at every node to avoid subtracting large raw squares.
                let d = values[i] - values[stats.first];
                stats.sum += w * d;
                stats.moment += w * d * d;
            }
        }
    }
    fn loss(self, stats: &Stats) -> f64 {
        match self {
            Self::Classes(_, _, Criterion::Gini) => stats.mass - stats.moment / stats.mass,
            Self::Classes(_, _, _) => stats.mass * stats.mass.log2() - stats.moment,
            Self::Numbers(_) => stats.moment - stats.sum / stats.mass * stats.sum,
        }
    }
    fn prediction(self, stats: Stats) -> Vector {
        match self {
            Self::Numbers(values) => {
                Vector::from_vec(vec![values[stats.first] + stats.sum / stats.mass])
            }
            Self::Classes(..) => stats.bins / stats.mass,
        }
    }
    fn pure(self, stats: &Stats) -> bool {
        matches!(self, Self::Classes(..)) && stats.bins.iter().filter(|&&w| w > 0.).nth(1).is_none()
    }
    fn classification(self) -> Option<(Criterion, usize)> {
        match self {
            Self::Classes(_, _, criterion) => Some((criterion, 1)),
            Self::Numbers(_) => None,
        }
    }
    fn unit_gini(&self) -> Option<&Labels> {
        match self {
            Self::Classes(codes, 2..=COUNT_CLASSES, Criterion::Gini) => Some(codes),
            _ => None,
        }
    }
}

/// Two-valued negative gradients for absolute and pinball boosting.
/// Keep the two masses separately: subtracting centered moments can break
/// a gain tie between mirror-image splits.
#[derive(Clone, Copy)]
pub(super) struct PinballGradient<'a> {
    pub values: &'a Vector,
    pub high: f64,
    pub span: f64,
}

impl Objective for PinballGradient<'_> {
    fn rows(self) -> Result<usize> {
        Ok(self.values.len())
    }
    fn empty(self, first: usize) -> Stats {
        Stats::new(0, first)
    }
    fn add(self, stats: &mut Stats, i: usize, w: f64) {
        stats.mass += w;
        if self.values[i] > 0. {
            stats.sum += w;
        } else {
            stats.moment += w;
        }
    }
    fn loss(self, stats: &Stats) -> f64 {
        // Weighted SSE = span² * positive_mass * negative_mass / mass.
        let small = stats.sum.min(stats.moment);
        let large = stats.sum.max(stats.moment);
        small * (large / stats.mass) * self.span * self.span
    }
    fn prediction(self, stats: Stats) -> Vector {
        Vector::from_vec(vec![self.high - self.span * (stats.moment / stats.mass)])
    }
    fn pure(self, stats: &Stats) -> bool {
        stats.sum == 0. || stats.moment == 0.
    }
    fn classification(self) -> Option<(Criterion, usize)> {
        None
    }
}

// Measure how far each child's class probabilities move from the pooled
// probabilities. Both contributions vanish for identical distributions.
// Gini uses squared distance; entropy uses KL divergence in bits. The
// linear terms in the Poisson half-deviance cancel across the two children.
fn class_gain(left: &Stats, right: &Stats, criterion: Criterion) -> f64 {
    let mass = left.mass + right.mass;
    let mut gain = 0.;
    for (&a, &b) in left.bins.iter().zip(&right.bins) {
        let p = a / left.mass;
        let q = b / right.mass;
        if p == q {
            continue;
        }
        gain += match criterion {
            Criterion::Gini => {
                let small = left.mass.min(right.mass);
                small * (left.mass.max(right.mass) / mass) * (p - q).powi(2)
            }
            Criterion::Entropy | Criterion::LogLoss => {
                let pooled = (a + b) / mass;
                if pooled == 0. {
                    // A positive bin can underflow as a proportion. Keep
                    // the counts outside the logarithms in that case.
                    let log_pool = (a + b).log2() - mass.log2();
                    let term = |w: f64, total: f64| {
                        if w == 0. {
                            0.
                        } else {
                            w * (w.log2() - total.log2() - log_pool)
                        }
                    };
                    (term(a, left.mass) + term(b, right.mass)).max(0.)
                } else {
                    (left.mass * half(p, pooled, 1.) + right.mass * half(q, pooled, 1.))
                        * std::f64::consts::LOG2_E
                }
            }
        };
    }
    gain
}

struct Split {
    feature: usize,
    threshold: f64,
    missing_left: bool,
    gain: f64,
}

// Forest workers share the same column index. Only the active tree's
// candidate column needs scratch space, independent of the input width.
pub(crate) enum Training<'a> {
    Dense(&'a Matrix),
    Sparse {
        rows: &'a CsrMatrix,
        columns: CsrMatrix,
    },
}

impl<'a> Training<'a> {
    pub(crate) fn new(x: Features<'a>) -> Self {
        match x {
            Features::Dense(a) => Self::Dense(a),
            Features::Sparse(rows) => Self::Sparse {
                rows,
                columns: rows.transpose(),
            },
        }
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Dense(a) => a.dim(),
            Self::Sparse { rows, .. } => rows.shape(),
        }
    }

    fn column<'b>(
        &'b self,
        feature: usize,
        active: &[usize],
        scratch: &'b mut [f64],
    ) -> Option<ndarray::ArrayView1<'b, f64>> {
        match self {
            Self::Dense(a) => Some(a.column(feature)),
            Self::Sparse { rows, columns } => {
                let stored = columns.row_indices(feature).len();
                if stored == 0 {
                    return None;
                }
                // A small child should not scan the whole training column.
                // Only active rows will be read, in the same order as dense.
                if stored > active.len() {
                    for &i in active {
                        scratch[i] = rows.value(i, feature);
                    }
                } else {
                    for &i in active {
                        scratch[i] = 0.;
                    }
                    for (i, v) in columns.row(feature) {
                        scratch[i] = v;
                    }
                }
                Some(ndarray::ArrayView1::from(&*scratch))
            }
        }
    }
}

struct Search<'a, Y> {
    x: &'a Training<'a>,
    // A bag can draw the same source column at several local positions.
    columns: Option<&'a [usize]>,
    scratch: Vec<f64>,
    y: Y,
    weights: &'a Vector,
    mass: f64,
    options: TreeOptions,
    min_weight: f64,
    random: bool,
    unit_gini: Option<&'a Labels>,
    constant: Vec<bool>,
    marked: Vec<usize>,
    rng: StdRng,
    features: Vec<usize>,
    sorted: Vec<(f64, usize)>,
}

// Random splits need just one histogram, not a pair of mutable Stats
// for every threshold. Keep the scratch bounded for many-class targets.
const COUNT_CLASSES: usize = 32;

fn unit_stats(codes: &Labels, rows: &[usize], stats: &mut Stats) {
    stats.mass = rows.len() as f64;
    if stats.bins.len() == 2 {
        let ones: usize = rows.iter().map(|&i| codes[i]).sum();
        stats.bins[0] = (rows.len() - ones) as f64;
        stats.bins[1] = ones as f64;
    } else {
        for &i in rows {
            stats.bins[codes[i]] += 1.;
        }
    }
    stats.moment = stats.bins.iter().map(|v| v * v).sum();
}

fn count_losses(
    column: ndarray::ArrayView1<'_, f64>,
    rows: &[usize],
    codes: &Labels,
    parent: &Vector,
    threshold: f64,
    missing_left: bool,
    minimum: usize,
) -> Option<(usize, f64, f64)> {
    let mut counts = [0usize; COUNT_CLASSES];
    let mut n = 0;
    if parent.len() == 2 {
        // Keep both counters in registers, even on skewed binary targets.
        let mut ones = 0;
        for &i in rows {
            let left = usize::from(super::raw_left(column[i], threshold, missing_left));
            ones += codes[i] & left;
            n += left;
        }
        counts[0] = n - ones;
        counts[1] = ones;
    } else {
        for &i in rows {
            let left = usize::from(super::raw_left(column[i], threshold, missing_left));
            counts[codes[i]] += left;
            n += left;
        }
    }
    let m = rows.len() - n;
    if n.min(m) < minimum {
        return None;
    }
    let (mut left, mut right) = (0., 0.);
    for (&total, &count) in parent.iter().zip(&counts) {
        let a = count as f64;
        let b = total - a;
        left += a * a;
        right += b * b;
    }
    Some((n, n as f64 - left / n as f64, m as f64 - right / m as f64))
}

impl<Y: Objective> Search<'_, Y> {
    fn best_split(&mut self, rows: &[usize], parent: &Stats, loss: f64) -> Option<Split> {
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        let (started, mut scans) = (std::time::Instant::now(), 0);
        let mut best: Option<Split> = None;
        let budget = self.options.max_features.resolve(self.features.len());
        let mut examined = 0;
        for j in 0..self.features.len() {
            if examined >= budget && best.is_some() {
                break;
            }
            let next = self.rng.random_range(j..self.features.len());
            self.features.swap(j, next);
            let feature = self.features[j];
            let (mut min, mut max, mut missing) = (f64::INFINITY, f64::NEG_INFINITY, 0);
            // Known constants and structurally empty columns must still
            // consume a feature swap, but no budget or threshold draw.
            if self.random && self.constant[feature] {
                continue;
            }
            let source = self.columns.map_or(feature, |ids| ids[feature]);
            let Some(column) = self.x.column(source, rows, &mut self.scratch) else {
                continue;
            };
            if self.random {
                #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
                {
                    scans += 1;
                }
                for &i in rows {
                    let v = column[i] as f32 as f64;
                    missing += usize::from(v.is_nan());
                    min = min.min(v);
                    max = max.max(v);
                }
            } else {
                self.sorted.clear();
                for &i in rows {
                    let mut v = column[i] as f32 as f64;
                    if v.is_nan() {
                        missing += 1;
                        v = f64::INFINITY;
                    } else {
                        min = min.min(v);
                        max = max.max(v);
                    }
                    self.sorted.push((v, i));
                }
            }
            if missing == rows.len() || (missing == 0 && max <= min + 1e-7) {
                if self.random {
                    self.constant[feature] = true;
                    self.marked.push(feature);
                }
                continue;
            }
            examined += 1;
            let large_enough = |n: usize| n.min(rows.len() - n) >= self.options.min_samples_leaf;
            let mut candidate = |threshold: f64, missing_left: bool, n: usize, gain: f64| {
                if gain.is_finite() && best.as_ref().is_none_or(|s| gain > s.gain) {
                    let missing_left = if missing == 0 {
                        n > rows.len() - n
                    } else {
                        missing_left
                    };
                    best = Some(Split {
                        feature,
                        threshold,
                        missing_left,
                        gain,
                    });
                }
            };
            let mut consider =
                |threshold: f64, missing_left: bool, n: usize, left: &Stats, right: &Stats| {
                    if large_enough(n)
                        && left.mass >= self.min_weight
                        && right.mass >= self.min_weight
                    {
                        let gain = loss - self.y.loss(left).max(0.) - self.y.loss(right).max(0.);
                        candidate(threshold, missing_left, n, gain);
                    }
                };
            let move_row = |i: usize, left: &mut Stats, right: &mut Stats| {
                self.y.add(left, i, self.weights[i]);
                self.y.add(right, i, -self.weights[i]);
            };

            if self.random {
                // Extra trees require no sort: one linear partition per feature.
                let threshold = if min == max {
                    f64::INFINITY
                } else {
                    self.rng.random_range(min..max)
                };
                let missing_left = missing > 0 && min != max && self.rng.random();
                if let Some(codes) = self.unit_gini {
                    if let Some((n, left, right)) = count_losses(
                        column,
                        rows,
                        codes,
                        &parent.bins,
                        threshold,
                        missing_left,
                        // With unit weights the mass limit is a row count.
                        self.options
                            .min_samples_leaf
                            .max(self.min_weight.ceil() as usize),
                    ) {
                        candidate(threshold, missing_left, n, loss - left - right);
                    }
                    continue;
                }
                let mut left = self.y.empty(rows[0]);
                let mut right = parent.clone();
                let mut n = 0;
                for &i in rows {
                    if super::raw_left(column[i], threshold, missing_left) {
                        move_row(i, &mut left, &mut right);
                        n += 1;
                    }
                }
                consider(threshold, missing_left, n, &left, &right);
                continue;
            }

            self.sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let (finite, nans) = self.sorted.split_at(rows.len() - missing);
            for missing_left in [false, true] {
                if missing_left && missing == 0 {
                    break;
                }
                let mut left = self.y.empty(rows[0]);
                let mut right = parent.clone();
                if missing_left {
                    for &(_, i) in nans {
                        move_row(i, &mut left, &mut right);
                    }
                }
                for (pos, &(value, i)) in finite.iter().enumerate() {
                    move_row(i, &mut left, &mut right);
                    let threshold = if pos + 1 == finite.len() {
                        if missing_left || missing == 0 {
                            break;
                        }
                        // A cut separating all finite values from missing rows.
                        f64::INFINITY
                    } else {
                        let next = finite[pos + 1].0;
                        if next <= value + 1e-7 {
                            continue;
                        }
                        (value + next) * 0.5
                    };
                    let n = pos + 1 + if missing_left { missing } else { 0 };
                    consider(threshold, missing_left, n, &left, &right);
                }
            }
        }
        // Subtracting the child losses from the parent can give a zero-gain
        // split either sign. Recount only the winning cut, once per node,
        // so the right histogram is independent of row removal roundoff.
        // The threshold selects the calculation; it never discards a gain.
        if let Some(split) = &mut best
            && let Some((criterion, outputs)) = self.y.classification()
            && split.gain <= parent.mass * f64::EPSILON.sqrt()
        {
            let source = self.columns.map_or(split.feature, |ids| ids[split.feature]);
            let column = self.x.column(source, rows, &mut self.scratch)?;
            let mut left = self.y.empty(rows[0]);
            let mut right = left.clone();
            for &i in rows {
                let child = if super::raw_left(column[i], split.threshold, split.missing_left) {
                    &mut left
                } else {
                    &mut right
                };
                self.y.add(child, i, self.weights[i]);
            }
            let gain = class_gain(&left, &right, criterion) / outputs as f64;
            if gain.is_finite() {
                split.gain = gain;
            }
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        trees::search(started, rows.len(), scans, examined);
        best
    }
}

pub(crate) fn validate(
    x: Features<'_>,
    y: impl Objective,
    weights: &Vector,
    options: TreeOptions,
    rules: Rules,
) -> Result<f64> {
    let (n, p) = x.shape();
    if p >= (isize::MAX as usize) / size_of::<f64>() {
        return Err("too many features for tree column storage");
    }
    check_features(x, p)?;
    if y.rows()? != n {
        return Err("expected one target per row");
    }
    let mass = sample_weight::check(Some(weights), n, rules)?;
    if options.max_leaf_nodes.is_some_and(|limit| limit < 2) {
        return Err("max_leaf_nodes must be at least 2");
    }
    if !(0. ..=0.5).contains(&options.min_weight_fraction_leaf) {
        return Err("min_weight_fraction_leaf must be in [0, 0.5]");
    }
    if !options.ccp_alpha.is_finite() || options.ccp_alpha < 0. {
        return Err("ccp_alpha must be finite and nonnegative");
    }
    if options.max_depth == Some(0)
        || options.min_samples_split < 2
        || options.min_samples_leaf == 0
        || options.max_features.resolve(p) == 0
        || !options.min_impurity_decrease.is_finite()
        || options.min_impurity_decrease < 0.
    {
        return Err("invalid tree depth, sample limits, feature count or impurity decrease");
    }
    Ok(mass)
}

pub(super) fn build(
    x: Features<'_>,
    y: impl Objective,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
) -> Result<Tree> {
    validate(x, y, weights, options, Rules::FINITE_MASS)?;
    grow(&Training::new(x), y, weights, options, random)
}

// Ensembles validate the shared matrix once before spawning workers.
pub(crate) fn grow(
    x: &Training<'_>,
    y: impl Objective,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
) -> Result<Tree> {
    grow_selected(x, y, weights, options, random, None)
}

// Keep the shuffle and the split nodes in local feature order. Consult
// the original column only when a candidate or a partition needs values.
pub(crate) fn grow_selected(
    x: &Training<'_>,
    y: impl Objective,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
    columns: Option<&[usize]>,
) -> Result<Tree> {
    let ids = (0..x.shape().0).filter(|&i| weights[i] > 0.).collect();
    grow_rows(x, y, weights, options, random, columns, ids)
}

// AdaBoost.R2 draws n rows with replacement. Repeated row IDs must
// contribute separately to min_samples_leaf and min_samples_split.
pub(crate) fn grow_resampled(
    x: &Training<'_>,
    y: &Vector,
    unit: &Vector,
    options: TreeOptions,
    ids: Vec<usize>,
) -> Result<Tree> {
    debug_assert_eq!(ids.len(), x.shape().0);
    debug_assert!(unit.len() == ids.len() && unit.iter().all(|&w| w == 1.));
    grow_rows(x, Target::Numbers(y), unit, options, false, None, ids)
}

fn grow_rows(
    x: &Training<'_>,
    y: impl Objective,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
    columns: Option<&[usize]>,
    mut ids: Vec<usize>,
) -> Result<Tree> {
    let (n, width) = x.shape();
    let p = columns.map_or(width, <[usize]>::len);
    let mass = weights.sum();
    // Match the reference reduction at inclusive boundaries. Count this
    // tree's bootstrap multiplicities, class adjustments or in-bag weights
    // once, never a fraction of the current node. At zero keep the existing
    // strict positivity check without an additional pass over the weights.
    let min_weight = if options.min_weight_fraction_leaf == 0. {
        0.
    } else {
        super::forest::population_sum(weights.view()) * options.min_weight_fraction_leaf
    };
    // Up to 2^26 rows every squared count and their sum is exact in f64,
    // so integer counts reproduce the scalar split ties.
    let unit_gini = y
        .unit_gini()
        .filter(|_| random && n <= 1 << 26 && weights.iter().all(|&w| w == 1.));
    let mut search = Search {
        x,
        columns,
        scratch: vec![
            0.;
            if matches!(x, Training::Sparse { .. }) {
                n
            } else {
                0
            }
        ],
        y,
        weights,
        mass,
        options,
        min_weight: min_weight.max(0.0_f64.next_up()),
        random,
        unit_gini,
        constant: vec![false; if random { p } else { 0 }],
        marked: Vec::new(),
        rng: StdRng::seed_from_u64(options.random_state),
        features: (0..p).collect(),
        sorted: Vec::with_capacity(if random { 0 } else { n }),
    };
    let mut builder = Builder {
        tree: Tree {
            nodes: Vec::new(),
            importance: Vector::zeros(p),
            impurity_decrease: 0.,
            depth: 0,
        },
        pruning: (options.ccp_alpha > 0.).then(|| pruning::Pruner::new(options.ccp_alpha, mass)),
    };
    if let Some(limit) = options.max_leaf_nodes {
        best_first::grow(&mut search, &mut builder, &mut ids, limit)?;
    } else {
        search.depth_first(&mut builder, &mut ids)?;
    }
    let Builder { mut tree, pruning } = builder;
    if let Some(pruner) = pruning {
        pruner.finish(&mut tree);
    }
    let total = tree.importance.sum();
    tree.impurity_decrease = total / mass;
    if total > 0. {
        tree.importance /= total;
    }
    Ok(tree)
}

impl<Y: Objective> Search<'_, Y> {
    fn evaluate(
        &mut self,
        rows: &[usize],
        depth: usize,
        inherited: usize,
        may_split: bool,
    ) -> Result<(Stats, Option<Split>)> {
        // Constants discovered in one branch must not leak into another.
        // Depth-first growth can reuse the parent's prefix. Best-first
        // candidates can come from unrelated branches and start fresh.
        for feature in self.marked.drain(inherited..) {
            self.constant[feature] = false;
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        let started = std::time::Instant::now();
        let mut stats = self.y.empty(rows[0]);
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        trees::stats(started);
        if let Some(codes) = self.unit_gini {
            unit_stats(codes, rows, &mut stats);
        } else {
            for &i in rows {
                self.y.add(&mut stats, i, self.weights[i]);
            }
        }
        let loss = self.y.loss(&stats);
        if !loss.is_finite() {
            return Err("tree impurity overflow; rescale targets or weights");
        }
        let options = self.options;
        let eligible = may_split
            && depth < options.max_depth.unwrap_or(usize::MAX)
            && rows.len() >= options.min_samples_split
            && rows.len() / 2 >= options.min_samples_leaf
            && stats.mass >= 2. * self.min_weight
            && loss > stats.mass * f64::EPSILON
            && !self.y.pure(&stats);
        let split = eligible
            .then(|| self.best_split(rows, &stats, loss))
            .flatten()
            .filter(|s| s.gain / self.mass + f64::EPSILON >= options.min_impurity_decrease);
        Ok((stats, split))
    }

    fn partition<'a>(
        &mut self,
        rows: &'a mut [usize],
        split: &Split,
    ) -> Result<(&'a mut [usize], &'a mut [usize])> {
        let feature = split.feature;
        let source = self.columns.map_or(feature, |ids| ids[feature]);
        let column = self
            .x
            .column(source, rows, &mut self.scratch)
            .ok_or("cannot split on an empty feature")?;
        let mut cut = 0;
        for j in 0..rows.len() {
            let v = column[rows[j]] as f32 as f64;
            if goes_left(v, split.threshold, split.missing_left) {
                rows.swap(cut, j);
                cut += 1;
            }
        }
        Ok(rows.split_at_mut(cut))
    }

    fn depth_first(&mut self, builder: &mut Builder, ids: &mut [usize]) -> Result<()> {
        // Partition one array of row IDs in place, even in very deep trees.
        let mut stack = vec![(ids, 0, None, 0)];
        while let Some((rows, depth, parent, inherited)) = stack.pop() {
            let (stats, split) = self.evaluate(rows, depth, inherited, true)?;
            let id = builder.push(parent, depth, split.as_ref(), || self.y.prediction(stats));
            if let Some(split) = split {
                let (left, right) = self.partition(rows, &split)?;
                let known = self.marked.len();
                stack.push((right, depth + 1, Some(id), known));
                stack.push((left, depth + 1, None, known));
            }
        }
        Ok(())
    }
}

// Both growth orders emit the same depth-first layout. The right child
// starts just after the (possibly pruned) left subtree.
struct Builder {
    tree: Tree,
    pruning: Option<pruning::Pruner>,
}

impl Builder {
    fn push(
        &mut self,
        parent: Option<usize>,
        depth: usize,
        split: Option<&Split>,
        prediction: impl FnOnce() -> Vector,
    ) -> usize {
        let tree = &mut self.tree;
        let id = tree.nodes.len();
        if let Some(parent) = parent
            && let Node::Split { right, .. } = &mut tree.nodes[parent]
        {
            *right = id;
        }
        tree.depth = tree.depth.max(depth);
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        let storage = trees::Storage::start(tree.nodes.capacity());
        let Some(&Split {
            feature,
            threshold,
            missing_left,
            gain,
        }) = split
        else {
            tree.nodes.push(Node::Leaf(prediction()));
            #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
            storage.record(tree.nodes.capacity());
            if let Some(pruner) = &mut self.pruning {
                pruner.finish_leaf(tree);
            }
            return id;
        };
        if let Some(pruner) = &mut self.pruning {
            pruner.split(id, prediction(), feature, gain);
        } else {
            tree.importance[feature] += gain.max(0.);
        }
        tree.nodes.push(Node::Split {
            feature,
            threshold,
            missing_left,
            right: 0,
        });
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        storage.record(tree.nodes.capacity());
        id
    }
}
