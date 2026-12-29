//! Optional training support for fixed-smoothing continuous targets.
use super::{
    Array2, Labels, Matrix, Moments, Result, Retained, Split, TargetEncoder, TargetMap, Vector,
    common_unit, integer, ratio, scalbn,
};

/// Continuous encodings and the matching category weight before smoothing.
/// Both matrices have the same shape as the input. Zero support denotes
/// a fallback, including an unknown or explicitly excluded level.
pub struct TargetEncoding {
    pub values: Matrix,
    pub support: Matrix,
}

/// A full-data target map with exact training sums and weights per category.
/// Storage grows with the number of categories, independent of fold count.
pub struct WeightedTargetMap<T = f64> {
    map: TargetMap<T>,
    stats: Retained,
}

impl Moments {
    pub(super) fn support(&self, unit: i32) -> Result<f64> {
        // Also reject MAX + a tiny weight, which would round back to MAX.
        if self.mass.bits() as i32 + unit >= 1024 && self.mass > integer(f64::MAX, unit) {
            return Err("category support exceeds f64::MAX");
        }
        // Preserve the rounding bit and whether any lower bits were set.
        // A single tiny weight can break a halfway tie in a much larger sum.
        let shift = self.mass.bits().saturating_sub(55);
        let mut high = u64::try_from(self.mass.magnitude() >> shift).unwrap();
        if shift > 0 && self.mass.trailing_zeros().is_some_and(|z| z < shift) {
            high |= 1;
        }
        Ok(scalbn(high as f64, unit + shift as i32))
    }
}

impl<T: PartialOrd + Clone> TargetEncoder<T> {
    /// Like [`Self::fit_weighted`], retaining exact category statistics for
    /// future queries. Requires continuous targets and fixed smoothing.
    pub fn fit_weighted_with_stats(
        &self,
        x: &Array2<T>,
        y: &Vector,
        weights: &Vector,
    ) -> Result<WeightedTargetMap<T>> {
        let mut stats = Retained::default();
        let (map, _) = self.learn_weighted(x, y, weights, Split::Full, Some(&mut stats))?;
        Ok(WeightedTargetMap { map, stats })
    }

    /// Like [`Self::fit_transform_with_folds_weighted`], also returning the
    /// weight of the matching category outside each row's entire fold.
    /// An error is returned if a requested support exceeds `f64::MAX`.
    /// The map uses all training rows; use it only for future observations.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::{TargetEncoder, TargetType}};
    /// let cfg = TargetEncoder {
    ///     target_type: TargetType::Continuous, smooth: Some(2.),
    ///     ..Default::default()
    /// };
    /// let x = array![["A"], ["A"], ["A"], ["B"]];
    /// let (map, train) = cfg.fit_transform_with_folds_and_support(
    ///     &x, &array![4., 4., 4., 4.], &array![0, 0, 1, 1], &array![0.25, 0.75, 2., 1.]
    /// )?;
    /// assert_eq!(train.support.column(0), array![2., 2., 1., 0.]);
    /// let test = map.transform_with_support(&array![["A"], ["C"]])?;
    /// assert_eq!(test.values.column(0), array![4., 4.]);
    /// assert_eq!(test.support.column(0), array![3., 0.]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_transform_with_folds_and_support(
        &self,
        x: &Array2<T>,
        y: &Vector,
        folds: &Labels,
        weights: &Vector,
    ) -> Result<(WeightedTargetMap<T>, TargetEncoding)> {
        let mut stats = Retained::default();
        let (map, values) =
            self.learn_weighted(x, y, weights, Split::Assigned(folds), Some(&mut stats))?;
        let training = TargetEncoding {
            values: values.unwrap(),
            support: stats.held_support.take().unwrap(),
        };
        Ok((WeightedTargetMap { map, stats }, training))
    }
}

impl<T: PartialOrd> WeightedTargetMap<T> {
    /// The ordinary fitted map for mean-only queries and vocabulary access.
    pub fn map(&self) -> &TargetMap<T> {
        &self.map
    }

    /// Return the usual full-data means and the sum of matching training
    /// weights, excluding smoothing. Unseen categories have zero support.
    /// Fails if a requested support exceeds `f64::MAX`; [`Self::map`] can
    /// still be used to obtain the means.
    pub fn transform_with_support(&self, x: &Array2<T>) -> Result<TargetEncoding> {
        self.map.check_input(x)?;
        let mut values = Matrix::from_elem(x.dim(), self.map.means[0]);
        let mut support = Matrix::zeros(x.dim());
        for ((i, j), key) in x.indexed_iter() {
            if let Some(k) = self.map.lookup(j, key) {
                values[[i, j]] = self.map.encodings[j][[k, 0]];
                support[[i, j]] = self.stats.columns[j][k].support(self.stats.weight_unit)?;
            }
        }
        Ok(TargetEncoding { values, support })
    }

    /// Shrink each category toward a supplied estimate for this query.
    ///
    /// For a training weight `W > 0`, weighted target sum `S`, smoothing
    /// `a` and prior `p`, the result is `(S + a * p) / (W + a)`. Unknown,
    /// excluded and zero-weight categories return `p` even when `a` is zero.
    /// Priors must be finite and match the shape of `x`.
    ///
    /// This is a full-map inference method. Supply only information available
    /// at prediction time. To build training features, exclude the entire
    /// held fold from both the map fit and the prior calculation.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::{TargetEncoder, TargetType}};
    /// let cfg = TargetEncoder {
    ///     target_type: TargetType::Continuous, smooth: Some(2.),
    ///     ..Default::default()
    /// };
    /// let fit = cfg.fit_weighted_with_stats(
    ///     &array![[0], [0], [1]], &array![2., 4., 15.], &array![0.5, 1.5, 1.]
    /// )?;
    /// let z = fit.transform_with_priors(
    ///     &array![[0], [0], [9]], &array![[8.], [12.], [29.]]
    /// )?;
    /// assert_eq!(z.column(0), array![5.75, 7.75, 29.]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn transform_with_priors(&self, x: &Array2<T>, priors: &Matrix) -> Result<Matrix> {
        self.map.check_input(x)?;
        if priors.dim() != x.dim() {
            return Err("expected one prior per query row and feature");
        }
        let prior_unit = common_unit(priors.iter().copied()).ok_or("expected finite priors")?;
        let unit = prior_unit.min(self.stats.target_unit);
        let shift = (self.stats.target_unit - unit) as usize;
        let mut values = priors.clone();
        for ((i, j), key) in x.indexed_iter() {
            let Some(k) = self.map.lookup(j, key) else {
                continue;
            };
            let category = &self.stats.columns[j][k];
            if category.empty() {
                continue;
            }
            // Combine the exact products in one unit. Adjusting a rounded,
            // already-smoothed estimate could cancel the entire signal.
            let prior = integer(priors[[i, j]], unit);
            let num = (&category.sum << shift) + &self.stats.smooth * prior;
            let den = &category.mass + &self.stats.smooth;
            values[[i, j]] = ratio(&num, &den, unit);
        }
        Ok(values)
    }
}
