//! Cross-fitted target encoding. Exclude validation rows using integer
//! class counts or, for continuous targets, prefix and suffix moments.
use super::LabelEncoder;
use crate::{
    Array2, Labels, Matrix, Result, Vector, check_folds, mt19937::Mt19937,
    reduction::weighted_mean, stratified_ids, validation_range,
};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TargetType {
    #[default]
    Auto,
    Continuous,
    Binary,
    Multiclass,
}

/// Encode categories by a smoothed conditional mean or class frequency.
/// Use `fit_transform` for training rows: each output excludes its own fold.
/// The returned map uses all rows for future queries. NaNs form a category.
/// With adaptive smoothing, each class has its own weight. The columns for
/// a multiclass feature can sum to less than one.
///
/// ```
/// use sklearn_rust::{array, preprocessing::{TargetEncoder, TargetType}};
/// let x = array![["red"],["blue"],["red"],["blue"]];
/// let y = array![2., 8., 4., 6.];
/// let cfg = TargetEncoder { target_type: TargetType::Continuous, cv: 2,
///     shuffle: false, smooth: Some(0.), ..Default::default() };
/// let (model, train) = cfg.fit_transform(&x, &y)?;
/// assert_eq!(train.column(0), array![4., 6., 2., 8.]);
/// assert_eq!(model.transform(&array![["red"],["green"]])?, array![[3.],[5.]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct TargetEncoder<T = f64> {
    /// Optional sorted vocabularies. Out-of-vocabulary values use the prior.
    pub categories: Option<Vec<Vec<T>>>,
    pub target_type: TargetType,
    /// Prior count, or `None` for variance-adaptive empirical Bayes.
    pub smooth: Option<f64>,
    pub cv: usize,
    pub shuffle: bool,
    pub seed: u32,
}

impl<T> Default for TargetEncoder<T> {
    fn default() -> Self {
        Self {
            categories: None,
            target_type: TargetType::Auto,
            smooth: None,
            cv: 5,
            shuffle: true,
            seed: 0,
        }
    }
}

/// Full-training estimates for future rows. A checkpoint stores the fitted
/// tables and priors, not training rows, fold assignments or held-out values.
/// Use a format that preserves the category keys (including any NaNs).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TargetMap<T = f64> {
    categories: Vec<Vec<T>>,
    encodings: Vec<Matrix>,
    means: Vector,
    classes: Vec<f64>,
    target_type: TargetType,
}

// Missing values sort after all observed categories and match each other.
fn compare<T: PartialOrd>(a: &T, b: &T) -> Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.partial_cmp(a).is_none().cmp(&b.partial_cmp(b).is_none()))
}

fn vocabulary<T: PartialOrd>(keys: &[T]) -> bool {
    !keys.is_empty() && keys.is_sorted_by(|a, b| compare(a, b) == Ordering::Less)
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + PartialOrd> serde::Deserialize<'de> for TargetMap<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;

        #[derive(serde::Deserialize)]
        #[serde(transparent)]
        struct Table(#[serde(deserialize_with = "crate::matrix_state::read")] Matrix);

        #[derive(serde::Deserialize)]
        #[serde(rename = "TargetMap", deny_unknown_fields)]
        struct State<T> {
            categories: Vec<Vec<T>>,
            encodings: Vec<Table>,
            means: Vector,
            classes: Vec<f64>,
            target_type: TargetType,
        }
        let State {
            categories,
            encodings,
            means,
            classes,
            target_type,
        } = State::<T>::deserialize(d)?;
        let width = match target_type {
            TargetType::Continuous if classes.is_empty() => 1,
            TargetType::Binary if matches!(classes.len(), 1 | 2) => 1,
            TargetType::Multiclass if !classes.is_empty() => classes.len(),
            _ => return Err(D::Error::custom("invalid target type or class count")),
        };
        if classes.iter().any(|v| !v.is_finite())
            || !classes.is_sorted_by(|a, b| a < b)
            || means.len() != width
            || categories.is_empty()
            || categories.len() != encodings.len()
            || categories.len() > isize::MAX as usize / size_of::<f64>() / width
        {
            return Err(D::Error::custom("invalid target encoding axes"));
        }
        // One class is legal, even for an explicitly multiclass fit.
        // Adaptive estimates for different classes need not sum to one.
        let valid = |&v: &f64| match (target_type, classes.len()) {
            (TargetType::Continuous, _) => v.is_finite(),
            (TargetType::Binary, 1) => v == 0.,
            (TargetType::Multiclass, 1) => v == 1.,
            _ => (0.0..=1.0).contains(&v),
        };
        if !means.iter().all(valid)
            || categories.iter().zip(&encodings).any(|(keys, Table(m))| {
                !vocabulary(keys) || m.dim() != (keys.len(), width) || !m.iter().all(valid)
            })
        {
            return Err(D::Error::custom("invalid target encoding table or prior"));
        }
        Ok(Self {
            categories,
            encodings: encodings.into_iter().map(|t| t.0).collect(),
            means,
            classes,
            target_type,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    n: usize,
    mean: f64,
    m2: f64,
}

impl Stats {
    fn merge(self, b: Self) -> Self {
        if self.n == 0 {
            return b;
        }
        if b.n == 0 {
            return self;
        }
        let n = self.n + b.n;
        let r = b.n as f64 / n as f64;
        let delta = b.mean - self.mean;
        let mass = self.n as f64 * r;
        let square = delta * delta;
        // Two singletons contribute half the squared gap. The product
        // can fit even when squaring first overflows (or underflows for
        // a large mass). Preserve the ordinary reduction order otherwise.
        let correction = if square.is_normal() || delta == 0. {
            square * mass
        } else {
            delta * (delta * mass)
        };
        Self {
            n,
            mean: self.mean + delta * r,
            m2: self.m2 + b.m2 + correction,
        }
    }

    fn estimate(self, prior: Self, smooth: Option<f64>) -> Result<f64> {
        // Splitting a constant into two weighted terms can round both
        // terms to zero, even when the constant itself is representable.
        if self.n == 0 || self.mean == prior.mean {
            return Ok(prior.mean);
        }
        let n = self.n as f64;
        let (local, global) = if let Some(s) = smooth {
            (n, s)
        } else if prior.m2 == 0. {
            return Ok(prior.mean);
        } else {
            // A suffix or category can round past MAX even when the
            // forward full-data merge fits. Only adaptive weights use it.
            if !prior.m2.is_finite() || !self.m2.is_finite() {
                return Err("target moments overflow");
            }
            let total = prior.n as f64;
            if self.m2 == 0. {
                return Ok(self.mean);
            }
            let variance = prior.m2 / total;
            let penalty = self.m2 / n / n;
            if variance < f64::MIN_POSITIVE || penalty < f64::MIN_POSITIVE {
                // Clear both count denominators before either scatter
                // loses bits. Avoid overflowing the larger mass when
                // the two scatters are at opposite ends of the range.
                let masses = (prior.m2 * n * n, self.m2 * total);
                if masses.0.is_finite() && masses.1.is_finite() {
                    masses
                } else {
                    (variance, penalty)
                }
            } else {
                (variance, penalty)
            }
        };
        if global == 0. {
            return Ok(self.mean);
        }
        // Keep both masses: 1 - local/(local + global) can round to
        // zero even when the prior makes a large contribution.
        let a = self.mean * local;
        let b = prior.mean * global;
        let sum = a + b;
        let mass = local + global;
        let mean = if !sum.is_finite()
            || !mass.is_finite()
            || (self.mean != 0. && !a.is_normal())
            || (prior.mean != 0. && !b.is_normal())
            || sum.abs() < 0.25 * a.abs().max(b.abs())
        {
            weighted_mean([(self.mean, local), (prior.mean, global)].into_iter())
        } else {
            sum / mass
        };
        Ok(mean.clamp(self.mean.min(prior.mean), self.mean.max(prior.mean)))
    }
}

// `rows` is sorted by validation fold, globally or within one category.
// Keep only nonempty runs, even for leave-one-out encoding.
trait Summary: Copy + Default {
    type Scratch: Default;

    fn aggregate(
        t: &Targets<'_>,
        rows: &[usize],
        folds: &Labels,
        all: &mut [Self],
        scratch: &mut Self::Scratch,
        exclude: impl FnMut(usize, &[usize], usize, Self) -> Result<()>,
    ) -> Result<()>;

    fn stats(self) -> Stats;

    fn estimate(self, prior: Self, smooth: Option<f64>) -> Result<f64> {
        self.stats().estimate(prior.stats(), smooth)
    }
}

impl Summary for Stats {
    type Scratch = Vec<(usize, Stats, Stats)>;

    fn stats(self) -> Stats {
        self
    }

    fn aggregate(
        t: &Targets<'_>,
        rows: &[usize],
        folds: &Labels,
        all: &mut [Self],
        scratch: &mut Self::Scratch,
        mut exclude: impl FnMut(usize, &[usize], usize, Self) -> Result<()>,
    ) -> Result<()> {
        scratch.clear();
        let mut total = Stats::default();
        for group in rows.chunk_by(|&i, &j| folds[i] == folds[j]) {
            let mut part = Stats::default();
            for &i in group {
                let v = t.y[i];
                let delta = v - part.mean;
                part.n += 1;
                part.mean += delta / part.n as f64;
                part.m2 += delta * (v - part.mean);
            }
            scratch.push((group.len(), total, part));
            total = total.merge(part);
        }
        let mut suffix = Stats::default();
        let mut end = rows.len();
        for &(size, before, part) in scratch.iter().rev() {
            let start = end - size;
            let held = &rows[start..end];
            exclude(0, held, folds[held[0]], before.merge(suffix))?;
            suffix = part.merge(suffix);
            end = start;
        }
        all[0] = total;
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Count {
    n: usize,
    hits: usize,
}

impl Summary for Count {
    type Scratch = Vec<usize>;

    fn estimate(self, prior: Self, smooth: Option<f64>) -> Result<f64> {
        if self.n != 0
            && self.hits == 0
            && let Some(s) = smooth
            && s > 0.
            && s < 2. * f64::MIN_POSITIVE
        {
            // Here the positive bit pattern is s in units of 2^-1074.
            // The exact answer in those units is a / (b + prior.n*s).
            // With <2^53 units and <2^64 rows, the extra denominator
            // breaks halfway ties down but cannot cross any other midpoint.
            let a = u128::from(s.to_bits()) * prior.hits as u128;
            let b = self.n as u128 * prior.n as u128;
            return Ok(f64::from_bits(((a + (b - 1) / 2) / b) as u64));
        }
        self.stats().estimate(prior.stats(), smooth)
    }

    fn stats(self) -> Stats {
        if self.n == 0 {
            return Stats::default();
        }
        let hits = self.hits as f64;
        Stats {
            n: self.n,
            mean: hits / self.n as f64,
            m2: hits * (self.n - self.hits) as f64 / self.n as f64,
        }
    }

    fn aggregate(
        t: &Targets<'_>,
        rows: &[usize],
        folds: &Labels,
        all: &mut [Self],
        scratch: &mut Self::Scratch,
        mut exclude: impl FnMut(usize, &[usize], usize, Self) -> Result<()>,
    ) -> Result<()> {
        let labels = t.labels.as_ref().unwrap();
        // Binary output is always the indicator of code 1, including
        // when the only observed class has code 0.
        let start = usize::from(t.kind == TargetType::Binary);
        scratch.resize(start + all.len(), 0);
        let histogram = |ids: &[usize], counts: &mut [usize]| {
            counts.fill(0);
            for &i in ids {
                counts[labels[i]] += 1;
            }
        };
        histogram(rows, scratch);
        for (c, total) in all.iter_mut().enumerate() {
            *total = Count {
                n: rows.len(),
                hits: scratch[start + c],
            };
        }
        for held in rows.chunk_by(|&i, &j| folds[i] == folds[j]) {
            if held.len() != rows.len() {
                histogram(held, scratch);
            }
            let n = rows.len() - held.len();
            for (c, total) in all.iter().enumerate() {
                let hits = total.hits - scratch[start + c];
                exclude(c, held, folds[held[0]], Count { n, hits })?;
            }
        }
        Ok(())
    }
}

struct Targets<'a> {
    y: &'a Vector,
    labels: Option<Labels>,
    classes: Vec<f64>,
    kind: TargetType,
}

impl<'a> Targets<'a> {
    fn new(y: &'a Vector, mut kind: TargetType) -> Result<Self> {
        if y.iter().any(|v| !v.is_finite()) {
            return Err("expected finite targets");
        }
        if kind == TargetType::Continuous
            || (kind == TargetType::Auto && y.iter().any(|v| v.fract() != 0.))
        {
            return Ok(Self {
                y,
                labels: None,
                classes: vec![],
                kind: TargetType::Continuous,
            });
        }
        let encoder = LabelEncoder::learn(y.iter())?;
        let classes = encoder.classes().to_vec();
        if kind == TargetType::Auto {
            kind = if classes.len() <= 2 {
                TargetType::Binary
            } else {
                TargetType::Multiclass
            };
        }
        if kind == TargetType::Binary && classes.len() > 2 {
            return Err("expected binary targets");
        }
        let labels = Labels::from_iter(
            y.iter()
                .map(|v| classes.binary_search_by(|x| compare(x, v)).unwrap()),
        );
        Ok(Self {
            y,
            labels: Some(labels),
            classes,
            kind,
        })
    }
}

enum Split<'a> {
    Full,
    Auto,
    Assigned(&'a Labels),
}

impl<T: PartialOrd + Clone> TargetEncoder<T> {
    pub fn fit(&self, x: &Array2<T>, y: &Vector) -> Result<TargetMap<T>> {
        Ok(self.learn(x, y, Split::Full)?.0)
    }

    pub fn fit_transform(&self, x: &Array2<T>, y: &Vector) -> Result<(TargetMap<T>, Matrix)> {
        let (fit, z) = self.learn(x, y, Split::Auto)?;
        Ok((fit, z.unwrap()))
    }

    /// Supply contiguous validation fold IDs starting at zero, e.g. to keep
    /// measurements from the same person together. Overrides `cv` and shuffle.
    pub fn fit_transform_with_folds(
        &self,
        x: &Array2<T>,
        y: &Vector,
        folds: &Labels,
    ) -> Result<(TargetMap<T>, Matrix)> {
        let (fit, z) = self.learn(x, y, Split::Assigned(folds))?;
        Ok((fit, z.unwrap()))
    }

    fn partition(&self, t: &Targets<'_>, split: Split<'_>) -> Result<Labels> {
        let n = t.y.len();
        match split {
            Split::Full => return Ok(Labels::zeros(n)),
            Split::Assigned(ids) => {
                if ids.len() != n || ids.iter().any(|&f| f >= n) {
                    return Err("invalid fold assignments");
                }
                let mut seen = vec![false; ids.iter().max().unwrap() + 1];
                for &f in ids {
                    seen[f] = true;
                }
                if seen.len() < 2 || seen.contains(&false) {
                    return Err("expected at least two nonempty contiguous folds");
                }
                return Ok(ids.clone());
            }
            Split::Auto => (),
        }
        check_folds(n, self.cv)?;
        let mut rng = Mt19937::new(self.seed);
        if let Some(y) = &t.labels {
            return stratified_ids(y, self.cv, self.shuffle.then_some(&mut rng), false);
        }
        let order = if self.shuffle {
            rng.permutation(n)
        } else {
            (0..n).collect()
        };
        let mut ids = Labels::zeros(n);
        for f in 0..self.cv {
            for &i in &order[validation_range(n, self.cv, f)] {
                ids[i] = f;
            }
        }
        Ok(ids)
    }

    fn learn(
        &self,
        x: &Array2<T>,
        y: &Vector,
        split: Split<'_>,
    ) -> Result<(TargetMap<T>, Option<Matrix>)> {
        let (n, p) = x.dim();
        if x.is_empty() || n != y.len() || self.smooth.is_some_and(|s| !s.is_finite() || s < 0.) {
            return Err("expected one target per row and nonnegative finite smoothing");
        }
        if let Some(c) = &self.categories
            && (c.len() != p || c.iter().any(|v| !vocabulary(v)))
        {
            return Err("expected a sorted, distinct vocabulary per feature");
        }
        let t = Targets::new(y, self.target_type)?;
        let training = !matches!(split, Split::Full);
        let folds = self.partition(&t, split)?;
        if t.labels.is_some() {
            self.encode::<Count>(x, t, folds, training)
        } else {
            self.encode::<Stats>(x, t, folds, training)
        }
    }

    fn encode<S: Summary>(
        &self,
        x: &Array2<T>,
        t: Targets<'_>,
        folds: Labels,
        training: bool,
    ) -> Result<(TargetMap<T>, Option<Matrix>)> {
        let (n, p) = x.dim();
        let width = if t.kind == TargetType::Multiclass {
            t.classes.len()
        } else {
            1
        };
        let count = folds.iter().max().unwrap() + 1;
        if width > isize::MAX as usize / size_of::<f64>() / p / n {
            return Err("encoded design too wide");
        }
        let mut output = training.then(|| Matrix::zeros((p * width, n)));
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (folds[i], i));
        let mut means = Vector::zeros(width);
        let mut globals = vec![S::default(); width];
        let mut priors = vec![S::default(); count * width];
        let mut scratch = S::Scratch::default();
        let save_prior = |c: usize, _: &[usize], f: usize, train: S| {
            priors[f * width + c] = train;
            Ok(())
        };
        S::aggregate(&t, &order, &folds, &mut globals, &mut scratch, save_prior)?;
        for (c, global) in globals.iter().enumerate() {
            let stats = global.stats();
            means[c] = stats.mean;
            if !stats.mean.is_finite() || !stats.m2.is_finite() {
                return Err("target moments overflow");
            }
        }
        let mut totals = vec![S::default(); width];
        let mut categories = Vec::with_capacity(p);
        let mut encodings = Vec::with_capacity(p);
        for (j, col) in x.columns().into_iter().enumerate() {
            order.sort_unstable_by(|&a, &b| {
                compare(&col[a], &col[b]).then_with(|| (folds[a], a).cmp(&(folds[b], b)))
            });
            let groups = order.chunk_by(|&a, &b| compare(&col[a], &col[b]) == Ordering::Equal);
            let keys = match &self.categories {
                Some(v) => v[j].clone(),
                None => groups.clone().map(|g| col[g[0]].clone()).collect(),
            };
            let mut table = Matrix::from_shape_fn((keys.len(), width), |(_, c)| means[c]);
            for (idx, rows) in groups.enumerate() {
                let code = if self.categories.is_some() {
                    keys.binary_search_by(|a| compare(a, &col[rows[0]])).ok()
                } else {
                    Some(idx)
                };
                let encode = |c: usize, held: &[usize], f: usize, train: S| {
                    if let Some(z) = &mut output {
                        let prior = priors[f * width + c];
                        let estimate = if code.is_some() {
                            train.estimate(prior, self.smooth)?
                        } else {
                            prior.stats().mean
                        };
                        for &i in held {
                            z[[j * width + c, i]] = estimate;
                        }
                    }
                    Ok(())
                };
                S::aggregate(&t, rows, &folds, &mut totals, &mut scratch, encode)?;
                if let Some(k) = code {
                    for c in 0..width {
                        table[[k, c]] = totals[c].estimate(globals[c], self.smooth)?;
                    }
                }
            }
            categories.push(keys);
            encodings.push(table);
        }
        let fit = TargetMap {
            categories,
            encodings,
            means,
            classes: t.classes,
            target_type: t.kind,
        };
        Ok((fit, output.map(Matrix::reversed_axes)))
    }
}

impl<T: PartialOrd> TargetMap<T> {
    pub fn categories(&self) -> &[Vec<T>] {
        &self.categories
    }
    /// One table per feature, with rows in category order and columns in class order.
    pub fn encodings(&self) -> &[Matrix] {
        &self.encodings
    }
    pub fn target_mean(&self) -> &Vector {
        &self.means
    }
    pub fn classes(&self) -> &[f64] {
        &self.classes
    }
    pub fn target_type(&self) -> TargetType {
        self.target_type
    }

    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        let width = self.means.len();
        if x.is_empty()
            || x.ncols() != self.categories.len()
            || width > isize::MAX as usize / size_of::<f64>() / x.len()
        {
            return Err("invalid target encoding dimensions");
        }
        let mut z = Matrix::zeros((x.nrows(), x.ncols() * width));
        for ((i, j), v) in x.indexed_iter() {
            let row = match self.categories[j].binary_search_by(|a| compare(a, v)) {
                Ok(k) => self.encodings[j].row(k),
                Err(_) => self.means.view(),
            };
            for (c, &y) in row.iter().enumerate() {
                z[[i, j * width + c]] = y;
            }
        }
        Ok(z)
    }
}
