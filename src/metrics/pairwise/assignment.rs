use crate::{
    Matrix, Result,
    binary_units::{common_unit, integer},
};
use std::ops::{AddAssign, SubAssign};

/// Optimize the sum of the matched entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignmentGoal {
    Minimize,
    Maximize,
}

/// Match exactly `min(rows, columns)` distinct row and column indices in a
/// finite score matrix. Returns `(row, column)` pairs in ascending row order.
/// An empty axis gives an empty assignment. Unmatched entries have no cost.
///
/// A rectangular shortest augmenting path algorithm uses O(long) scratch
/// entries and O(short² × long) arithmetic operations. Ties are deterministic:
/// process the shorter axis in order (rows for a square matrix), keeping the
/// first shortest path found and scanning the longer axis in index order.
/// Other solvers may choose different pairs with the same optimal sum.
///
/// ```
/// use sklearn_rust::{array, metrics::pairwise::{AssignmentGoal, Kernel, linear_sum_assignment}};
/// let x = array![[1., 0.], [0., 1.]];
/// let y = array![[0., 1.], [1., 0.], [1., 1.]];
/// let similarities = Kernel::Cosine.matrix(&x, &y)?;
/// let pairs = linear_sum_assignment(&similarities, AssignmentGoal::Maximize)?;
/// assert_eq!(pairs, [(0, 1), (1, 0)]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn linear_sum_assignment(scores: &Matrix, goal: AssignmentGoal) -> Result<Vec<(usize, usize)>> {
    if scores.is_empty() {
        return Ok(Vec::new());
    }
    let tall = scores.nrows() > scores.ncols();
    let x = if tall { scores.t() } else { scores.view() };
    let (n, m) = x.dim();
    let unit = common_unit(x.iter().copied()).ok_or("expected finite assignment scores")?;
    let sign = match goal {
        AssignmentGoal::Minimize => 1.,
        AssignmentGoal::Maximize => -1.,
    };
    // Work in exact binary units: even a tiny score can break a tie between
    // sums that both overflow f64. The usual path reserves over 64 guard
    // bits for potential updates. Wide exponent ranges use arbitrary precision.
    let scale = libm::scalbn(sign, -unit);
    let mut pairs =
        if scale.is_finite() && x.iter().all(|v| (v * scale).abs() < (1_u64 << 60) as f64) {
            solve(n, m, |i, j| (x[[i, j]] * scale) as i128)
        } else {
            solve(n, m, |i, j| integer(sign * x[[i, j]], unit))
        };
    if tall {
        for (i, j) in &mut pairs {
            std::mem::swap(i, j);
        }
    } else {
        pairs.sort_unstable_by_key(|&(i, _)| i);
    }
    Ok(pairs)
}

fn solve<T>(n: usize, m: usize, cost: impl Fn(usize, usize) -> T) -> Vec<(usize, usize)>
where
    T: Default + Clone + Ord + for<'a> AddAssign<&'a T> + for<'a> SubAssign<&'a T>,
{
    // Column zero holds the incoming row. All real indices are one-based;
    // owner[j] == 0 marks a free column.
    let mut owner = vec![0; m + 1];
    let mut previous = vec![0; m + 1];
    let mut u = vec![T::default(); n + 1];
    let mut v = vec![T::default(); m + 1];
    let mut slack = vec![T::default(); m + 1];
    let mut seen = vec![false; m + 1];
    for row in 1..=n {
        owner[0] = row;
        seen.fill(false);
        let mut j = 0;
        loop {
            seen[j] = true;
            let i = owner[j];
            let mut next = 0;
            for k in 1..=m {
                if seen[k] {
                    continue;
                }
                let mut reduced = cost(i - 1, k - 1);
                reduced -= &u[i];
                reduced -= &v[k];
                if j == 0 || reduced < slack[k] {
                    slack[k] = reduced;
                    previous[k] = j;
                }
                if next == 0 || slack[k] < slack[next] {
                    next = k;
                }
            }
            // Make the nearest unvisited column tight without changing
            // reduced costs inside the alternating tree.
            let delta = slack[next].clone();
            for k in 0..=m {
                if seen[k] {
                    u[owner[k]] += &delta;
                    v[k] -= &delta;
                } else {
                    slack[k] -= &delta;
                }
            }
            j = next;
            if owner[j] == 0 {
                break;
            }
        }
        while j != 0 {
            let from = previous[j];
            owner[j] = owner[from];
            j = from;
        }
    }
    let mut pairs = Vec::with_capacity(n);
    for (j, &i) in owner[1..].iter().enumerate() {
        if i != 0 {
            pairs.push((i - 1, j));
        }
    }
    pairs
}
