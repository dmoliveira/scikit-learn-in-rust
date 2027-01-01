use super::{Split, validate_partitions};
use crate::{Matrix, Result, neighbors::partition};

const LEAF_SIZE: usize = 16;

/// Retained split and removed training rows, each in original order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferedSplit {
    pub split: Split,
    pub excluded: Vec<usize>,
}

/// Validation locations indexed for repeated distance buffers on a fixed split.
///
/// Supply finite Cartesian `(x, y)` rows. Radii use the coordinate units:
/// degrees are not metres. Project geographic coordinates before applying
/// a physical radius. Choose the folds separately, for example with
/// [`super::group_k_fold`]. No labels are needed.
///
/// ```
/// use sklearn_rust::{array, model_selection::{SpatialBuffer, Split}};
/// let xy = array![[0., 0.], [1., 0.], [2., 0.], [3., 0.], [4., 0.], [2., 2.]];
/// let fold = Split { train: vec![5, 0, 3, 1, 4], test: vec![2] };
/// let index = SpatialBuffer::new(&xy, &fold)?;
/// let buffered = index.filter(1.)?;
/// assert_eq!(buffered.split.train, [5, 0, 4]);
/// assert_eq!(buffered.excluded, [3, 1]);
/// assert_eq!(buffered.split.test, fold.test);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub struct SpatialBuffer<'a> {
    xy: &'a Matrix,
    fold: &'a Split,
    order: Vec<usize>,
}

impl<'a> SpatialBuffer<'a> {
    /// Index only the validation IDs. Coordinates and split are borrowed.
    pub fn new(xy: &'a Matrix, fold: &'a Split) -> Result<Self> {
        if xy.ncols() != 2 || !xy.iter().all(|v| v.is_finite()) {
            return Err("expected two finite Cartesian coordinates per row");
        }
        validate_partitions(xy.nrows(), std::slice::from_ref(fold))?;
        let mut order = fold.test.clone();
        partition(xy, &mut order, 0, LEAF_SIZE);
        Ok(Self { xy, fold, order })
    }

    /// Exclude each training location at most `radius` from any validation
    /// location, including coincident points at zero. Require at least one
    /// retained training row. The validation rows never change.
    pub fn filter(&self, radius: f64) -> Result<BufferedSplit> {
        if !radius.is_finite() || radius < 0. {
            return Err("expected a finite nonnegative buffer radius");
        }
        let (excluded, train): (Vec<_>, Vec<_>) = self
            .fold
            .train
            .iter()
            .copied()
            .partition(|&i| self.near(i, &self.order, 0, radius));
        if train.is_empty() {
            return Err("distance buffer removed all training rows");
        }
        Ok(BufferedSplit {
            split: Split {
                train,
                test: self.fold.test.clone(),
            },
            excluded,
        })
    }

    // Short-circuit at the first match. A difference overflowing to infinity
    // is outside every finite radius. Avoid squaring large or tiny distances.
    fn near(&self, i: usize, ids: &[usize], axis: usize, radius: f64) -> bool {
        let matches = |j| {
            let dx = self.xy[[i, 0]] - self.xy[[j, 0]];
            let dy = self.xy[[i, 1]] - self.xy[[j, 1]];
            dx.hypot(dy) <= radius
        };
        if ids.len() <= LEAF_SIZE {
            return ids.iter().any(|&j| matches(j));
        }
        let (left, rest) = ids.split_at(ids.len() / 2);
        let (&pivot, right) = rest.split_first().unwrap();
        let gap = self.xy[[i, axis]] - self.xy[[pivot, axis]];
        let (near, far) = if gap <= 0. {
            (left, right)
        } else {
            (right, left)
        };
        self.near(i, near, 1 - axis, radius)
            || (gap.abs() <= radius && (matches(pivot) || self.near(i, far, 1 - axis, radius)))
    }
}
