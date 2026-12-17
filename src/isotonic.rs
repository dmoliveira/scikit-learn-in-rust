//! Weighted monotone least squares. The pool-adjacent-violators step is
//! linear after sorting; only the ends of each plateau survive in the fit.
use crate::{
    Result, Vector,
    sample_weight::{self, Rules},
};

#[cfg(feature = "full")]
pub use ferrolearn_linear::isotonic as backend;

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OutOfBounds {
    Nan,
    Clip,
    Raise,
}

#[derive(Clone, Copy, Debug)]
pub struct IsotonicRegression {
    /// `None` chooses the direction using Spearman rank correlation.
    pub increasing: Option<bool>,
    pub y_min: Option<f64>,
    pub y_max: Option<f64>,
    pub out_of_bounds: OutOfBounds,
}

impl Default for IsotonicRegression {
    fn default() -> Self {
        Self {
            increasing: Some(true),
            y_min: None,
            y_max: None,
            out_of_bounds: OutOfBounds::Nan,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct IsotonicModel {
    x: Vector,
    y: Vector,
    pub increasing: bool,
    bounds: OutOfBounds,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for IsotonicModel {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "IsotonicModel", deny_unknown_fields)]
        struct State {
            x: Vector,
            y: Vector,
            increasing: bool,
            bounds: OutOfBounds,
        }
        let State {
            x,
            y,
            increasing,
            bounds,
        } = State::deserialize(d)?;
        if x.is_empty()
            || x.len() != y.len()
            || x.iter().chain(&y).any(|v| !v.is_finite())
            || !x.iter().is_sorted_by(|a, b| a < b)
            || !y
                .iter()
                .is_sorted_by(|a, b| if increasing { a <= b } else { a >= b })
        {
            return Err(serde::de::Error::custom("invalid isotonic thresholds"));
        }
        Ok(Self {
            x,
            y,
            increasing,
            bounds,
        })
    }
}

fn order(x: &Vector) -> Vec<usize> {
    let mut ids: Vec<_> = (0..x.len()).collect();
    ids.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]).then(i.cmp(&j)));
    ids
}

// Twice the centered mid-rank, assigning the average rank to ties.
fn ranks(x: &Vector, ids: &[usize]) -> Vector {
    let mut r = Vector::zeros(ids.len());
    let mut start = 0;
    while start < ids.len() {
        let mut end = start + 1;
        while end < ids.len() && x[ids[end]] == x[ids[start]] {
            end += 1;
        }
        let rank = (start + end) as f64 - ids.len() as f64;
        for &i in &ids[start..end] {
            r[i] = rank;
        }
        start = end;
    }
    r
}

#[derive(Clone, Copy)]
struct Block {
    start: usize,
    end: usize,
    value: f64,
    weight: f64,
}

struct Pool {
    blocks: Vec<Block>,
    increasing: bool,
    binary: bool,
}

impl Pool {
    fn new(y: &Vector, weights: Option<&Vector>, increasing: bool) -> Self {
        Self {
            blocks: Vec::new(),
            increasing,
            binary: y.iter().enumerate().all(|(i, &v)| {
                let weight = weights.map_or(1., |w| w[i]);
                weight == 0. || (weight == 1. && (v == 0. || v == 1.))
            }),
        }
    }

    // For unit-weight indicators, store the number of events instead of a
    // rounded mean. A one-ULP shift can move a whole plateau to another bin.
    fn height(&self, block: Block) -> f64 {
        if self.binary {
            block.value / block.weight
        } else {
            block.value
        }
    }

    fn merge(&self, left: Block, right: Block) -> Result<Block> {
        let weight = left.weight + right.weight;
        if !weight.is_finite() {
            return Err("sample weight overflow");
        }
        let value = if self.binary {
            left.value + right.value
        } else {
            blend(left.value, right.value, right.weight / weight)
        };
        Ok(Block {
            start: left.start,
            end: right.end,
            value,
            weight,
        })
    }

    // A new observation can only violate the last ordering constraint.
    // Each pop permanently removes a boundary, so at most n-1 merges occur.
    fn push(&mut self, mut next: Block) -> Result<()> {
        while let Some(&left) = self.blocks.last() {
            let (a, b) = (self.height(left), self.height(next));
            if (self.increasing && a < b) || (!self.increasing && a > b) {
                break;
            }
            next = self.merge(left, next)?;
            self.blocks.pop();
        }
        self.blocks.push(next);
        Ok(())
    }
}

fn blend(a: f64, b: f64, t: f64) -> f64 {
    if a.is_sign_positive() == b.is_sign_positive() {
        a + (b - a) * t
    } else {
        a * (1. - t) + b * t
    }
}

fn validate(y: &Vector, weights: Option<&Vector>) -> Result<()> {
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected finite nonempty targets");
    }
    sample_weight::check(weights, y.len(), Rules::POSITIVE)?;
    Ok(())
}

/// Project an already ordered series onto a monotone sequence in O(n).
/// Use [`IsotonicRegression::fit_with_sample_weight`] for unordered data or zero weights.
pub fn isotonic_regression(
    y: &Vector,
    weights: Option<&Vector>,
    increasing: bool,
) -> Result<Vector> {
    validate(y, weights)?;
    let mut pool = Pool::new(y, weights, increasing);
    for (i, &value) in y.iter().enumerate() {
        let weight = weights.map_or(1., |w| w[i]);
        if weight == 0. {
            return Err("ordered projection needs strictly positive weights");
        }
        pool.push(Block {
            start: i,
            end: i,
            value,
            weight,
        })?;
    }
    let mut out = Vector::zeros(y.len());
    for &b in &pool.blocks {
        out.slice_mut(ndarray::s![b.start..=b.end])
            .fill(pool.height(b));
    }
    Ok(out)
}

impl IsotonicRegression {
    pub fn fit(&self, x: &Vector, y: &Vector) -> Result<IsotonicModel> {
        self.train(x, y, None)
    }
    pub fn fit_with_sample_weight(
        &self,
        x: &Vector,
        y: &Vector,
        w: &Vector,
    ) -> Result<IsotonicModel> {
        self.train(x, y, Some(w))
    }
    fn train(&self, x: &Vector, y: &Vector, w: Option<&Vector>) -> Result<IsotonicModel> {
        validate(y, w)?;
        let lo = self.y_min.unwrap_or(f64::NEG_INFINITY);
        let hi = self.y_max.unwrap_or(f64::INFINITY);
        if x.len() != y.len()
            || x.iter().any(|v| !v.is_finite())
            || lo > hi
            || [self.y_min, self.y_max]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("expected finite matching input and ordered finite bounds");
        }
        let mut ids = order(x);
        let increasing = self
            .increasing
            .unwrap_or_else(|| ranks(x, &ids).dot(&ranks(y, &order(y))) >= 0.);
        if let Some(w) = w {
            ids.retain(|&i| w[i] > 0.);
        }
        let mut pool = Pool::new(y, w, increasing);
        let mut i = 0;
        while i < ids.len() {
            let point = |row| Block {
                start: row,
                end: row,
                value: y[row],
                weight: w.map_or(1., |w| w[row]),
            };
            let mut block = point(ids[i]);
            i += 1;
            // All observations at the same location share one fitted value.
            while i < ids.len() && x[ids[i]] == x[block.start] {
                block = pool.merge(block, point(ids[i]))?;
                i += 1;
            }
            pool.push(block)?;
        }
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &b in &pool.blocks {
            let height = pool.height(b).clamp(lo, hi);
            for v in [x[b.start], x[b.end]] {
                if xs.last() == Some(&v) {
                    continue;
                }
                let n = ys.len();
                if n >= 2 && ys[n - 1] == height && ys[n - 2] == height {
                    xs[n - 1] = v;
                } else {
                    xs.push(v);
                    ys.push(height);
                }
            }
        }
        Ok(IsotonicModel {
            x: xs.into(),
            y: ys.into(),
            increasing,
            bounds: self.out_of_bounds,
        })
    }
}

impl IsotonicModel {
    pub fn x_thresholds(&self) -> &Vector {
        &self.x
    }
    pub fn y_thresholds(&self) -> &Vector {
        &self.y
    }

    #[cfg(feature = "serde")]
    pub(crate) fn clips(&self) -> bool {
        matches!(self.bounds, OutOfBounds::Clip)
    }

    /// Linearly interpolate adjacent thresholds. A single observed location
    /// yields a constant predictor for all finite queries.
    pub fn predict(&self, x: &Vector) -> Result<Vector> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err("expected finite queries");
        }
        let knots = self.x.as_slice().unwrap();
        let last = knots.len() - 1;
        if last == 0 {
            return Ok(Vector::from_elem(x.len(), self.y[0]));
        }
        let mut out = Vector::zeros(x.len());
        for (pred, &v) in out.iter_mut().zip(x) {
            if v < knots[0] || v > knots[last] {
                *pred = match self.bounds {
                    OutOfBounds::Clip => self.y[if v < knots[0] { 0 } else { last }],
                    OutOfBounds::Nan => f64::NAN,
                    OutOfBounds::Raise => return Err("query outside training domain"),
                };
                continue;
            }
            let j = knots.partition_point(|&k| k < v);
            if knots[j] == v {
                *pred = self.y[j];
                continue;
            }
            let (a, b) = (knots[j - 1], knots[j]);
            let t = if (b - a).is_finite() {
                (v - a) / (b - a)
            } else {
                (v / 2. - a / 2.) / (b / 2. - a / 2.)
            };
            *pred = blend(self.y[j - 1], self.y[j], t);
        }
        Ok(out)
    }
    pub fn transform(&self, x: &Vector) -> Result<Vector> {
        self.predict(x)
    }
}
