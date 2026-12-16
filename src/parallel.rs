use crate::Result;
use rayon::prelude::*;
use std::num::NonZeroUsize;

/// Map `0..len` in batches and merge the successful prefix in index order.
/// Finish the current batch on error, but never start the next one.
pub(crate) fn try_map_bounded<T: Send>(
    len: usize,
    width: NonZeroUsize,
    map: impl Fn(usize) -> Result<T> + Sync,
    mut merge: impl FnMut(usize, T),
) -> Result<()> {
    let width = width.get();
    let mut batch = Vec::new();
    for start in (0..len).step_by(width) {
        let end = start.saturating_add(width).min(len);
        // Indexed collection preserves positions. Parallel Result collection
        // could instead return whichever failure a worker observes first.
        (start..end)
            .into_par_iter()
            .map(&map)
            .collect_into_vec(&mut batch);
        for (i, result) in (start..end).zip(batch.drain(..)) {
            merge(i, result?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::ThreadPoolBuilder;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    #[test]
    fn bounded_buffers_merge_in_order() -> Result<()> {
        const BYTES: usize = 64 * 1024;
        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for width in [1, 2] {
            let live = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let mut merged = Vec::new();
            pool.install(|| {
                try_map_bounded(
                    7,
                    NonZeroUsize::new(width).unwrap(),
                    |i| {
                        // Count completed buffers until merge as well as active jobs.
                        let buffer = vec![i as u8; BYTES];
                        let bytes = live.fetch_add(BYTES, Relaxed) + BYTES;
                        peak.fetch_max(bytes, Relaxed);
                        Ok(buffer)
                    },
                    |i, buffer| {
                        assert_eq!(i, merged.len());
                        merged.push(buffer[BYTES - 1]);
                        drop(buffer);
                        live.fetch_sub(BYTES, Relaxed);
                    },
                )
            })?;
            assert_eq!(merged, [0, 1, 2, 3, 4, 5, 6]);
            assert_eq!(live.into_inner(), 0);
            assert_eq!(peak.into_inner(), width * BYTES);
        }
        Ok(())
    }

    #[test]
    fn first_error_by_index_stops_later_batches() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (ready, later) = mpsc::channel();
        let later = Mutex::new(later);
        let mut merged = Vec::new();
        let result = pool.install(|| {
            try_map_bounded(
                7,
                NonZeroUsize::new(2).unwrap(),
                |i| match i {
                    0..=3 => Ok(i),
                    4 => {
                        // The later index reaches its failure first.
                        later
                            .lock()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .unwrap();
                        Err("first")
                    }
                    5 => {
                        ready.send(()).unwrap();
                        Err("second")
                    }
                    _ => panic!("started a batch after failure"),
                },
                |_, value| merged.push(value),
            )
        });
        assert_eq!(result, Err("first"));
        assert_eq!(merged, [0, 1, 2, 3]);
    }

    #[test]
    fn every_failure_mask_drains_only_the_successful_prefix() {
        // The first failure chooses the error and the last batch started.
        // All jobs in that batch finish, even ones past the first error.
        for workers in [1, 3] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                for len in 0..=8 {
                    for mask in 0..1_usize << len {
                        let failed = |i: usize| mask & (1 << i) != 0;
                        let first = (0..len).find(|&i| failed(i)).unwrap_or(len);
                        for width in [1, 2, 3, 4, 5, 7, 9, usize::MAX] {
                            let calls: Vec<_> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                            let mut merged = Vec::new();
                            let result = try_map_bounded(
                                len,
                                NonZeroUsize::new(width).unwrap(),
                                |i| {
                                    calls[i].fetch_add(1, Relaxed);
                                    if failed(i) {
                                        Err(if i == first { "first" } else { "later" })
                                    } else {
                                        Ok(2 * i + 1)
                                    }
                                },
                                |i, value| merged.push((i, value)),
                            );
                            assert_eq!(result, if first < len { Err("first") } else { Ok(()) });
                            assert!(merged.into_iter().eq((0..first).map(|i| (i, 2 * i + 1))));
                            let stop = (first + 1..len).find(|i| i % width == 0).unwrap_or(len);
                            for (i, count) in calls.into_iter().enumerate() {
                                assert_eq!(count.into_inner(), usize::from(i < stop));
                            }
                        }
                    }
                }
            });
        }
    }
}
