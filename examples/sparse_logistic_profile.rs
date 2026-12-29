//! One-thread, fixed-design comparison for the experimental CSR L2 solver.
//! Run with `RAYON_NUM_THREADS=1 cargo run --locked --release --example sparse_logistic_profile`.
use sklearn_rust::{
    Labels, Matrix, Result,
    csr::{CsrMatrix, Features},
    linear_model::{
        LogisticModel,
        LogisticPreconditioner::{self, CenteredDiagonal, Identity},
        LogisticRegression,
    },
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Meter;
#[global_allocator]
static ALLOCATOR: Meter = Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegate the original layout and pointer to System. The counters
// cannot allocate. Realloc uses GlobalAlloc's default allocate-copy-free.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let size = layout.size();
            PEAK.fetch_max(LIVE.fetch_add(size, Relaxed) + size, Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn indicators(n: usize) -> Result<(CsrMatrix, Labels)> {
    let dims = [2, 3, 4, 5, 7, 9, 11, 23, 59, 149, 907, 4001];
    let step = [1, 2, 7, 11, 19, 23, 27, 31, 37, 43, 47, 53];
    let mut columns = Vec::with_capacity(12 * n);
    let y = Labels::from_shape_fn(n, |i| {
        let mut offset = 0;
        let raw: [usize; 12] = std::array::from_fn(|j| {
            let key = (i * step[j] + i / 17) % dims[j];
            columns.push(offset + key);
            offset += dims[j];
            key
        });
        let risk = 22
            + 95 * usize::from(raw[0] == 0)
            + 72 * usize::from(raw[1] == 2)
            + 50 * usize::from(raw[10] % 7 == 1);
        usize::from((103 * i + 17) % 389 < risk)
    });
    let offsets = (0..=n).map(|i| 12 * i).collect();
    Ok((
        CsrMatrix::new((n, dims.iter().sum()), offsets, columns, vec![1.; 12 * n])?,
        y,
    ))
}

// Check the gradient independently using the original input, public weights,
// unit sample weights and alpha=1. Prediction does not use the optimizer.
fn verify(x: Features<'_>, y: &Labels, fit: &LogisticModel) -> Result<()> {
    let beta = fit.weight_matrix().row(0);
    let n = y.len() as f64;
    let mut loss = beta.dot(&beta) / 2.;
    let mut grad = beta.to_vec();
    let mut bias = 0.;
    let scores = fit.decision_function(x)?;
    for (i, &z) in scores.column(0).iter().enumerate() {
        let error = (1. + (-z).exp()).recip() - y[i] as f64;
        bias += error;
        loss += z.exp().ln_1p() - y[i] as f64 * z;
        match x {
            Features::Sparse(s) => {
                for (j, v) in s.row(i) {
                    grad[j] += error * v;
                }
            }
            Features::Dense(d) => {
                for (g, v) in grad.iter_mut().zip(d.row(i)) {
                    *g += error * v;
                }
            }
        }
    }
    let norm = grad.into_iter().fold(bias.abs(), |m, v| m.max(v.abs())) / n;
    assert!((fit.loss - loss / n).abs() <= 2e-12);
    assert!((fit.gradient_norm - norm).abs() <= 2e-12);
    Ok(())
}

fn gap(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn compare(name: &str, x: Features<'_>, y: &Labels) -> Result<()> {
    let cfg = LogisticRegression::new().with_max_iter(1200).with_tol(1e-9);
    let reference = cfg.fit(x, y)?;
    let alternative = cfg.fit_with_preconditioner(x, y, None, 0., None, CenteredDiagonal)?;
    verify(x, y, &reference)?;
    verify(x, y, &alternative.model)?;
    let (n, p) = x.shape();
    let expected = reference.predict_proba(x)?;
    let delta = (reference.loss - alternative.model.loss).abs();
    let prediction = gap(&expected, &alternative.model.predict_proba(x)?);
    let coefficient = gap(reference.weight_matrix(), alternative.model.weight_matrix());
    let intercept = (reference.intercept_vec()[0] - alternative.model.intercept_vec()[0]).abs();
    println!(
        "check,{name},{n},{p},{delta:e},{prediction:e},{coefficient:e},{intercept:e},{:e},{:e}",
        reference.gradient_norm, alternative.model.gradient_norm
    );
    assert!(reference.converged && alternative.model.converged);
    assert!(delta <= 1e-10 && prediction <= 2e-5);

    let cfg = cfg.with_max_iter(500).with_tol(1e-6);
    let run =
        |choice: LogisticPreconditioner| cfg.fit_with_preconditioner(x, y, None, 0., None, choice);
    for choice in [Identity, CenteredDiagonal] {
        let fit = run(choice)?;
        verify(x, y, &fit.model)?;
        black_box(fit.model.predict_proba(x)?);
    }
    for round in 0..4 {
        for pass in 0..2 {
            let request = [Identity, CenteredDiagonal][(round + pass) % 2];
            let baseline = LIVE.load(Relaxed);
            PEAK.store(baseline, Relaxed);
            let start = Instant::now();
            let fit = black_box(run(request)?);
            let elapsed = start.elapsed().as_nanos();
            let peak = PEAK.load(Relaxed).saturating_sub(baseline);
            let start = Instant::now();
            let proba = black_box(fit.model.predict_proba(x)?);
            let latency = start.elapsed().as_nanos();
            println!(
                "fit,{name},{n},{p},{round},{request:?},{:?},{},{},{elapsed},{latency},{peak},{:e},{:e},{:e},{:?}",
                fit.preconditioner,
                fit.model.n_iter,
                fit.evaluations,
                fit.model.loss,
                fit.model.gradient_norm,
                gap(&expected, &proba),
                fit.model.stop_reason()
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    if rayon::current_num_threads() != 1 {
        return Err("set RAYON_NUM_THREADS=1 for this comparison");
    }
    let control = Matrix::from_shape_fn((2048, 8), |(i, j)| {
        if i % 8 == j {
            if i % 16 < 8 { 1. } else { -1. }
        } else {
            0.
        }
    });
    let y = Labels::from_shape_fn(2048, |i| usize::from((17 * i + 3) % 31 < 11 + i % 8));
    let csr = Features::from(&control).to_csr()?;
    compare("dense", (&control).into(), &y)?;
    compare("balanced", (&csr).into(), &y)?;
    for n in [8192, 12288, 24576] {
        let (csr, y) = indicators(n)?;
        compare("indicators", (&csr).into(), &y)?;
    }
    Ok(())
}
