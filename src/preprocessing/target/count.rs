//! Per-feature counts without a response, prior or smoothing.
use super::{check_assignments, check_categories, compare, weighted::rounded_support};
use crate::{
    Array2, Labels, Matrix, Result, Vector,
    binary_units::{common_unit, integer},
    sample_weight::{self, Rules},
};
use num_bigint::BigInt;

/// Encode each category by its training weight in that column.
///
/// Use assigned folds for training rows and the returned [`CountMap`] for
/// future queries. NaNs form one level. Unseen, excluded and zero-weight
/// levels give zero. Counts are raw sums, with no smoothing or normalization.
///
/// ```
/// use sklearn_rust::{array, preprocessing::CountEncoder};
/// let parts = array![["A"], ["A"], ["B"], ["A"], ["C"]];
/// let visits = array![0, 0, 1, 2, 2];
/// let units = array![2., 1., 1., 3., 0.];
/// let (map, train) = CountEncoder::default()
///     .fit_transform_with_folds_weighted(&parts, &visits, &units)?;
/// // Both A rows on visit 0 see only the three units on visit 2.
/// assert_eq!(train.column(0), array![3., 3., 0., 3., 0.]);
/// let future = array![["A"], ["B"], ["C"], ["D"]];
/// assert_eq!(map.transform(&future)?.column(0), array![6., 1., 0., 0.]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct CountEncoder<T = f64> {
    /// Sorted, distinct levels per feature, with missing values last.
    /// `None` learns the observed levels. Other keys are ignored when a
    /// vocabulary is supplied.
    pub categories: Option<Vec<Vec<T>>>,
}

impl<T> Default for CountEncoder<T> {
    fn default() -> Self {
        Self { categories: None }
    }
}

/// Full training counts. The map retains no row indices or fold assignments.
#[derive(Clone, Debug)]
pub struct CountMap<T = f64> {
    categories: Vec<Vec<T>>,
    counts: Vec<Vec<f64>>,
}

struct Weights {
    mass: Vec<BigInt>,
    unit: i32,
}

impl Weights {
    fn new(w: &Vector, n: usize, folds: Option<&Labels>) -> Result<Self> {
        sample_weight::check(Some(w), n, Rules::POSITIVE)?;
        if let Some(ids) = folds {
            // Every complement is positive iff positive rows occupy at
            // least two folds. No global floating-point sum is needed.
            let mut contributing = ids
                .iter()
                .zip(w)
                .filter_map(|(&f, &v)| (v > 0.).then_some(f));
            let first = contributing.next().unwrap();
            if !contributing.any(|f| f != first) {
                return Err("every training fold complement must have positive weight mass");
            }
        }
        let unit = common_unit(w.iter().copied()).unwrap();
        let mass = w.iter().map(|&v| integer(v, unit)).collect();
        Ok(Self { mass, unit })
    }

    fn sum(&self, rows: &[usize]) -> BigInt {
        rows.iter().map(|&i| &self.mass[i]).sum()
    }
}

impl<T: PartialOrd + Clone> CountEncoder<T> {
    /// Count training rows with unit weight.
    pub fn fit(&self, x: &Array2<T>) -> Result<CountMap<T>> {
        Ok(self.learn(x, None, None)?.0)
    }

    /// Sum finite, nonnegative weights. At least one weight must be positive.
    /// Fitting fails if a retained category total exceeds `f64::MAX`.
    pub fn fit_weighted(&self, x: &Array2<T>, weights: &Vector) -> Result<CountMap<T>> {
        Ok(self.learn(x, None, Some(weights))?.0)
    }

    /// Count matches outside each row's entire fold. Supply at least two
    /// nonempty folds with contiguous IDs starting at zero.
    pub fn fit_transform_with_folds(
        &self,
        x: &Array2<T>,
        folds: &Labels,
    ) -> Result<(CountMap<T>, Matrix)> {
        let (map, held) = self.learn(x, Some(folds), None)?;
        Ok((map, held.unwrap()))
    }

    /// As in [`Self::fit_transform_with_folds`], using the weights of
    /// [`Self::fit_weighted`]. Each training complement must have positive
    /// weight overall. A particular category may have no remaining weight.
    pub fn fit_transform_with_folds_weighted(
        &self,
        x: &Array2<T>,
        folds: &Labels,
        weights: &Vector,
    ) -> Result<(CountMap<T>, Matrix)> {
        let (map, held) = self.learn(x, Some(folds), Some(weights))?;
        Ok((map, held.unwrap()))
    }

    fn learn(
        &self,
        x: &Array2<T>,
        folds: Option<&Labels>,
        weights: Option<&Vector>,
    ) -> Result<(CountMap<T>, Option<Matrix>)> {
        let (n, p) = x.dim();
        if x.is_empty() || x.len() > isize::MAX as usize / size_of::<f64>() {
            return Err("expected a nonempty design with representable count dimensions");
        }
        check_categories(self.categories.as_deref(), p)?;
        if let Some(ids) = folds {
            check_assignments(ids, n)?;
        }
        let weights = weights.map(|w| Weights::new(w, n, folds)).transpose()?;
        let mut held = folds.map(|_| Matrix::zeros((p, n)));
        let mut order: Vec<_> = (0..n).collect();
        let mut categories = Vec::with_capacity(p);
        let mut counts = Vec::with_capacity(p);
        for (j, col) in x.columns().into_iter().enumerate() {
            // Consecutive runs are the only (category, fold) pairs we need.
            order.sort_unstable_by(|&a, &b| {
                compare(&col[a], &col[b]).then_with(|| {
                    folds.map_or(std::cmp::Ordering::Equal, |ids| ids[a].cmp(&ids[b]))
                })
            });
            let groups = order.chunk_by(|&a, &b| compare(&col[a], &col[b]).is_eq());
            let keys: Vec<_> = match &self.categories {
                Some(c) => c[j].clone(),
                None => groups.clone().map(|rows| col[rows[0]].clone()).collect(),
            };
            let mut totals = vec![0.; keys.len()];
            let mut k = 0;
            for rows in groups {
                let key = &col[rows[0]];
                while k < keys.len() && compare(&keys[k], key).is_lt() {
                    k += 1;
                }
                if k == keys.len() || !compare(&keys[k], key).is_eq() {
                    continue;
                }
                let exact = weights.as_ref().map(|w| (w, w.sum(rows)));
                totals[k] = match &exact {
                    Some((w, mass)) => rounded_support(mass, w.unit)?,
                    None => rows.len() as f64,
                };
                if let (Some(ids), Some(out)) = (folds, &mut held) {
                    for group in rows.chunk_by(|&a, &b| ids[a] == ids[b]) {
                        // Subtract in exact binary units before rounding.
                        // A single subnormal can be all that remains.
                        let count = match &exact {
                            Some((w, mass)) => rounded_support(&(mass - w.sum(group)), w.unit)?,
                            None => (rows.len() - group.len()) as f64,
                        };
                        for &i in group {
                            out[[j, i]] = count;
                        }
                    }
                }
                k += 1;
            }
            categories.push(keys);
            counts.push(totals);
        }
        Ok((
            CountMap { categories, counts },
            held.map(Matrix::reversed_axes),
        ))
    }
}

impl<T: PartialOrd> CountMap<T> {
    /// Category levels per feature, in lookup order.
    pub fn categories(&self) -> &[Vec<T>] {
        &self.categories
    }

    /// Full training weights, in the order of [`Self::categories`].
    pub fn counts(&self) -> &[Vec<f64>] {
        &self.counts
    }

    /// Look up each cell independently. Queries never contribute weight.
    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        if x.is_empty()
            || x.ncols() != self.categories.len()
            || x.len() > isize::MAX as usize / size_of::<f64>()
        {
            return Err("invalid category count dimensions");
        }
        let mut result = Matrix::zeros(x.dim());
        for ((i, j), key) in x.indexed_iter() {
            if let Ok(k) = self.categories[j].binary_search_by(|candidate| compare(candidate, key))
            {
                result[[i, j]] = self.counts[j][k];
            }
        }
        Ok(result)
    }
}
