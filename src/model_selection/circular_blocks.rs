use crate::Result;
use std::ops::Range;

/// Circular block bootstrap with a fixed number of group slots per stratum.
///
/// Lay out the strata consecutively, with groups in temporal order inside
/// each stratum. A start is a zero-based position in this entire sequence.
/// Supply starts in stratum order, normally sampled independently and
/// uniformly with replacement within each stratum. A run wraps at its own
/// boundary. Only the final run in a stratum can be short.
///
/// For [`PairedRegressionBootstrap`](crate::metrics::PairedRegressionBootstrap),
/// assign keys so that `plan.groups()` (ascending distinct keys) has this
/// order. Give simultaneous observations the same key even if the rows are
/// shuffled. Every appearance of a group brings all its rows into the draw.
/// Choose a block length and windows where dependence within a block and
/// approximate stationarity within each window are scientifically plausible.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedRegressionBootstrap,
///     model_selection::StratifiedCircularBlocks};
///
/// let blocks = StratifiedCircularBlocks::new(&[3, 3], 2)?;
/// let counts = blocks.counts(&[2, 0, 3, 4])?;
/// // Positions [2, 0, 0] and [3, 4, 4]. Position 0 has two readings.
/// assert_eq!(counts, [2, 0, 1, 1, 2, 0]);
/// let zero = array![0., 0., 0., 0., 0., 0., 0.];
/// let first = array![1., 2., 3., 4., 5., 6., 7.];
/// let plan = PairedRegressionBootstrap::new(
///     &zero, &first, &zero, &[10, 10, 11, 12, 20, 21, 22])?;
/// assert_eq!(plan.groups(), [10, 11, 12, 20, 21, 22]);
/// assert_eq!(plan.difference(&counts)?.mae, 27. / 8.);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct StratifiedCircularBlocks<'a> {
    widths: &'a [usize],
    block_len: usize,
    groups: usize,
    starts: usize,
}

impl<'a> StratifiedCircularBlocks<'a> {
    /// Each width counts distinct groups. At least one stratum is required,
    /// and each must accommodate a full block of positive length.
    pub fn new(widths: &'a [usize], block_len: usize) -> Result<Self> {
        if widths.is_empty() || block_len == 0 || widths.iter().any(|&w| w < block_len) {
            return Err("expected a positive block length no larger than any stratum");
        }
        let groups = widths
            .iter()
            .try_fold(0_usize, |n, &w| n.checked_add(w))
            .filter(|&n| n <= isize::MAX as usize / size_of::<usize>())
            .ok_or("too many groups for circular block counts")?;
        // Every start supplies at least one slot, so this sum fits too.
        let starts = widths.iter().map(|w| w.div_ceil(block_len)).sum();
        Ok(Self {
            widths,
            block_len,
            groups,
            starts,
        })
    }

    /// Length and sum of each output vector of multiplicities.
    pub fn n_groups(&self) -> usize {
        self.groups
    }

    /// Number of required starts: sum of `ceil(width / block_len)` over strata.
    pub fn n_starts(&self) -> usize {
        self.starts
    }

    // Pair each block's allowed start range with its number of output slots.
    fn blocks(&self) -> impl Iterator<Item = (Range<usize>, usize)> {
        let mut end = 0;
        self.widths.iter().flat_map(move |&width| {
            let first = end;
            end += width;
            (first..end)
                .step_by(self.block_len)
                .map(move |slot| (first..end, self.block_len.min(end - slot)))
        })
    }

    /// Convert one draw to group multiplicities in the declared order.
    pub fn counts(&self, starts: &[usize]) -> Result<Vec<usize>> {
        let mut counts = Vec::new();
        self.counts_into(starts, &mut counts)?;
        Ok(counts)
    }

    /// Replace `out` with one draw, reusing its capacity. A missing, extra
    /// or out-of-stratum start returns an error and leaves `out` unchanged.
    /// Takes linear time in the group count and constant extra space.
    pub fn counts_into(&self, starts: &[usize], out: &mut Vec<usize>) -> Result<()> {
        if starts.len() != self.starts {
            return Err("expected one start per circular block");
        }
        if self
            .blocks()
            .zip(starts)
            .any(|((window, _), start)| !window.contains(start))
        {
            return Err("circular block start outside its stratum");
        }
        out.try_reserve_exact(self.groups.saturating_sub(out.len()))
            .map_err(|_| "cannot allocate circular block counts")?;
        out.clear();
        out.resize(self.groups, 0);
        for ((window, take), &start) in self.blocks().zip(starts) {
            let offset = start - window.start;
            let (head, tail) = out[window].split_at_mut(offset);
            for count in tail.iter_mut().chain(head).take(take) {
                *count += 1;
            }
        }
        Ok(())
    }
}
