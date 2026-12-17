//! Test the exact upper limit without representing a mean or taking a root.
use super::{Loss, Vector};
use crate::reduction::Products;

#[cold]
pub(super) fn exceeded(loss: Loss, actual: &Vector, predicted: &Vector) -> bool {
    let mut gap = Products::ZERO;
    for (&a, &b) in actual.iter().zip(predicted) {
        if loss == Loss::Mae {
            let sign = if a < b { -1. } else { 1. };
            gap.add(a, sign);
            gap.add(b, -sign);
            gap.add(-f64::MAX, 1.);
        } else {
            gap.add(a, a);
            gap.add_twice(-a, b);
            gap.add(b, b);
            gap.add(-f64::MAX, if loss == Loss::Mse { 1. } else { f64::MAX });
        }
    }
    gap.positive()
}
