//! Use each draw while its multiplicities and local column map are available.
use super::{Axis, Features, Labels, Matrix, Member, OutOfBag, Result, Target, Vector, argmax};
use crate::{
    impute::Mean,
    metrics::native::{accuracy_score, r2_score},
};

enum Totals<'a> {
    Classes(&'a Labels, Matrix),
    Numbers(&'a Vector, Vec<Mean>),
}

pub(super) struct Votes<'a> {
    counts: Labels,
    totals: Totals<'a>,
}

impl<'a> Votes<'a> {
    pub fn new(target: Target<'a>) -> Self {
        let (n, totals) = match target {
            Target::Classes(y, k, _) => (y.len(), Totals::Classes(y, Matrix::zeros((y.len(), k)))),
            Target::Numbers(y) => (y.len(), Totals::Numbers(y, vec![Mean::EMPTY; y.len()])),
        };
        Self {
            counts: Labels::zeros(n),
            totals,
        }
    }

    pub fn record(&mut self, x: Features<'_>, member: &Member, drawn: &Vector) {
        for (i, &copies) in drawn.iter().enumerate() {
            if copies == 0. {
                let leaf = member.leaf(x, i);
                self.counts[i] += 1;
                match &mut self.totals {
                    Totals::Classes(_, votes) => {
                        let mut row = votes.row_mut(i);
                        row += leaf;
                    }
                    Totals::Numbers(_, means) => means[i].observe(leaf[0]),
                }
            }
        }
    }

    pub fn finish(self) -> Result<OutOfBag> {
        let counts = self.counts;
        let (predictions, score) = match self.totals {
            Totals::Classes(y, mut votes) => {
                // Use raw totals for argmax, before normalization could
                // turn a narrow lead into a tie. Empty rows select class 0.
                let score = accuracy_score(y, &votes.map_axis(Axis(1), argmax))?;
                for mut row in votes.rows_mut() {
                    let mass = row.sum();
                    if mass > 0. {
                        row /= mass;
                    }
                }
                (votes, score)
            }
            Totals::Numbers(y, means) => {
                // Divide once so extreme finite leaves survive averaging.
                let values = Vector::from_iter(
                    means.iter().zip(&counts).map(
                        |(mean, &n)| {
                            if n == 0 { 0. } else { mean.finish(n) }
                        },
                    ),
                );
                let score = r2_score(y, &values)?;
                (values.insert_axis(Axis(1)), score)
            }
        };
        Ok(OutOfBag {
            predictions,
            counts,
            score,
        })
    }
}
