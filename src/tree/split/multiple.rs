//! Every candidate shares a row partition across all outputs. Use one
//! histogram per class vocabulary and one translated sum per response.
use super::{Criterion, Objective, Stats};
use crate::{Array2, Matrix, Result, Vector};

pub(in crate::tree) struct ClassTargets {
    pub(in crate::tree) classes: Vec<Vec<usize>>,
    // Entries index non-overlapping sections of a flat leaf vector.
    pub(in crate::tree) codes: Array2<usize>,
    pub(in crate::tree) width: usize,
}

impl ClassTargets {
    pub(in crate::tree) fn encode(y: &Array2<usize>) -> Result<Self> {
        if y.is_empty() {
            return Err("expected a nonempty matrix of class labels");
        }
        let mut classes = Vec::with_capacity(y.ncols());
        let mut codes = Array2::zeros(y.dim());
        let mut width = 0;
        for (mut ids, column) in codes.columns_mut().into_iter().zip(y.columns()) {
            let mut names = column.to_vec();
            names.sort_unstable();
            names.dedup();
            for (code, label) in ids.iter_mut().zip(column) {
                *code = width + names.binary_search(label).unwrap();
            }
            width += names.len();
            classes.push(names);
        }
        Ok(Self {
            classes,
            codes,
            width,
        })
    }
}

#[derive(Clone, Copy)]
pub(in crate::tree) enum Multiple<'a> {
    Classes(&'a ClassTargets, Criterion),
    Numbers(&'a Matrix),
}

impl Objective for Multiple<'_> {
    fn classification(self) -> Option<(Criterion, usize)> {
        match self {
            Self::Classes(y, criterion) => Some((criterion, y.classes.len())),
            Self::Numbers(_) => None,
        }
    }

    fn rows(self) -> Result<usize> {
        match self {
            Self::Classes(y, _) => Ok(y.codes.nrows()),
            Self::Numbers(y) => {
                crate::check(y, y.ncols())?;
                Ok(y.nrows())
            }
        }
    }

    fn empty(self, first: usize) -> Stats {
        match self {
            Self::Classes(y, _) => Stats::new(y.width, first),
            Self::Numbers(y) => Stats::new(y.ncols(), first),
        }
    }

    fn add(self, s: &mut Stats, i: usize, w: f64) {
        s.mass += w;
        match self {
            Self::Classes(y, criterion) => {
                for &code in y.codes.row(i) {
                    s.vote(code, criterion, w);
                }
            }
            Self::Numbers(y) => {
                for ((sum, &v), &origin) in s.bins.iter_mut().zip(y.row(i)).zip(y.row(s.first)) {
                    let d = v - origin;
                    *sum += w * d;
                    s.moment += w * d * d;
                }
            }
        }
    }

    fn loss(self, s: &Stats) -> f64 {
        // Averaging makes the impurity threshold invariant to duplicating
        // all output columns. The row weights enter the mass only once.
        match self {
            Self::Classes(y, criterion) => {
                let mean = s.moment / y.classes.len() as f64;
                match criterion {
                    Criterion::Gini => s.mass - mean / s.mass,
                    Criterion::Entropy | Criterion::LogLoss => s.mass * s.mass.log2() - mean,
                }
            }
            Self::Numbers(y) => {
                let correction = s.bins.iter().map(|v| v / s.mass * v).sum::<f64>();
                (s.moment - correction) / y.ncols() as f64
            }
        }
    }

    fn prediction(self, s: Stats) -> Vector {
        let mut prediction = s.bins / s.mass;
        if let Self::Numbers(y) = self {
            prediction += &y.row(s.first);
        }
        prediction
    }

    fn pure(self, s: &Stats) -> bool {
        match self {
            Self::Numbers(_) => false,
            // Each output has at least one populated bin in a nonempty node.
            Self::Classes(y, _) => s
                .bins
                .iter()
                .filter(|&&v| v > 0.)
                .nth(y.classes.len())
                .is_none(),
        }
    }
}
