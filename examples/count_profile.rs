//! Synthetic, one-fold-per-visit comparison. Time and heap use separate builds:
//! ```text
//! cargo run --release --locked --example count_profile
//! COUNT_ALLOCATIONS=1 cargo run --release --locked --example count_profile
//! ```
//! Prepared inputs include the dummy target. Fit includes the training matrix
//! and full map; query starts with that map. Both clocks stop before drops.
use sklearn_rust::{
    Array2, Labels, Matrix, Result, Vector,
    preprocessing::{CountEncoder, TargetEncoder, TargetType},
};
use std::{hint::black_box, time::Instant};

mod heap {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicUsize, Ordering::Relaxed},
    };

    pub const ENABLED: bool = option_env!("COUNT_ALLOCATIONS").is_some();
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    struct Meter;
    #[global_allocator]
    static ALLOCATOR: Meter = Meter;

    fn record(ptr: *mut u8, old: usize, new: usize) -> *mut u8 {
        if ENABLED && !ptr.is_null() {
            CALLS.fetch_add(1, Relaxed);
            let delta = new.wrapping_sub(old);
            let live = LIVE.fetch_add(delta, Relaxed).wrapping_add(delta);
            PEAK.fetch_max(live, Relaxed);
        }
        ptr
    }

    // SAFETY: forward the original pointer, layout and size to System.
    // The counters cannot allocate. A failed realloc leaves the old block live.
    unsafe impl GlobalAlloc for Meter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(unsafe { System.alloc(layout) }, 0, layout.size())
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record(unsafe { System.alloc_zeroed(layout) }, 0, layout.size())
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            record(
                unsafe { System.realloc(ptr, layout, size) },
                layout.size(),
                size,
            )
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            if ENABLED {
                LIVE.fetch_sub(layout.size(), Relaxed);
            }
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    pub fn reset() -> usize {
        let start = LIVE.load(Relaxed);
        PEAK.store(start, Relaxed);
        CALLS.store(0, Relaxed);
        start
    }

    // Extra peak live requested bytes, excluding allocator overhead, and
    // successful allocations (including reallocations). Neither is RSS.
    pub fn read(start: usize) -> (usize, usize) {
        (PEAK.load(Relaxed) - start, CALLS.load(Relaxed))
    }
}

fn measure<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, String)> {
    let base = heap::reset();
    let start = Instant::now();
    let value = black_box(f()?);
    let ns = start.elapsed().as_nanos();
    let (bytes, calls) = heap::read(base);
    let record = if heap::ENABLED {
        format!(",{bytes},{calls}")
    } else {
        format!("{ns},,")
    };
    Ok((value, record))
}

fn main() -> Result<()> {
    const N: usize = 16_384;
    let x = Array2::from_shape_fn((N, 4), |(i, j)| [i % 3, i * 137 % 257, i / 4, i][j]);
    let w = Vector::from_shape_fn(N, |i| ((i * 13) % 17) as f64 / 8.);
    let y = Vector::zeros(N);
    let q = Array2::from_shape_fn(
        (4096, 4),
        |(i, j)| {
            if i % 11 == 0 { N } else { x[[i * 79 % N, j]] }
        },
    );
    let count = CountEncoder::default();
    let target = TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(0.),
        ..Default::default()
    };
    println!("visits,pair,method,operation,ns,peak_bytes,allocations");
    for size in [4, 1] {
        let folds = Labels::from_shape_fn(N, |i| i / size);
        let visits = N / size;
        let direct = || {
            let ((map, train), fit) =
                measure(|| count.fit_transform_with_folds_weighted(&x, &folds, &w))?;
            let (future, query) = measure(|| map.transform(&q))?;
            Ok((train, future, fit, query))
        };
        let dummy = || {
            let ((map, train), fit) =
                measure(|| target.fit_transform_with_folds_and_support(&x, &y, &folds, &w))?;
            let (future, query) = measure(|| map.transform_with_support(&q))?;
            Ok((train.support, future.support, fit, query))
        };
        type Trial<'a> = &'a dyn Fn() -> Result<(Matrix, Matrix, String, String)>;
        let mut order: [(&str, Trial<'_>); 2] = [("direct", &direct), ("dummy", &dummy)];
        let (train, future, _, _) = dummy()?;
        for pair in 0..=8 {
            for (name, run) in order {
                let (held, full, fit, query) = run()?;
                assert_eq!(train, held);
                assert_eq!(future, full);
                if pair > 0 {
                    println!("{visits},{pair},{name},fit,{fit}");
                    println!("{visits},{pair},{name},query,{query}");
                }
            }
            order.reverse();
        }
    }
    Ok(())
}
