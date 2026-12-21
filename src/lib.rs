//! An experimental, community-driven Rust library for studying machine learning
//! algorithms. Developed with AI assistance to support scientific learning,
//! exploration, and collaboration.
//!
//! Explore the [interactive playbook](https://dmoliveira.github.io/scikit-learn-in-rust/)
//! or try a fitted model on your own data:
//! ```
//! use sklearn_rust::{array, linear_model::Ridge};
//! let x = array![[0.], [1.], [2.]];
//! let fit = Ridge::new(0.5).fit(&x, &array![1., 3., 5.])?;
//! assert!((fit.predict(&array![[3.]])?[0] - 6.2).abs() < 1e-10);
//! # Ok::<_, sklearn_rust::Error>(())
//! ```

pub use ndarray::{Array1, Array2, Axis, array};
pub type Matrix = Array2<f64>;
pub type Vector = Array1<f64>;
pub type Labels = Array1<usize>;
pub type Error = &'static str;
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(target_os = "macos")]
mod accelerate;
pub mod calibration;
pub mod cluster;
pub mod compose;
pub mod covariance;
pub mod cross_decomposition;
pub mod csr;
pub mod decomposition;
pub mod discriminant_analysis;
pub mod dummy;
pub mod ensemble;
pub mod feature_extraction;
pub mod feature_selection;
#[cfg(feature = "serde")]
mod float_bits;
mod folds;
pub mod frozen;
pub mod gaussian_process;
mod holdout;
pub mod impute;
pub mod isotonic;
pub mod kernel_approximation;
pub mod kernel_ridge;
mod krylov;
mod lbfgs;
pub mod linear_model;
mod logit;
pub mod manifold;
#[cfg(feature = "serde")]
mod matrix_state;
pub mod metrics;
pub mod mixture;
pub mod model_selection;
mod mt19937;
pub mod multiclass;
pub mod multioutput;
pub mod naive_bayes;
pub mod neighbors;
pub mod neural_network;
#[cfg(feature = "serde")]
mod nullable;
mod parallel;
mod patience;
pub mod pipeline;
pub mod preprocessing;
pub mod random_projection;
mod reduction;
mod sample_weight;
pub mod semi_supervised;
pub mod svm;
pub mod tree;
pub mod workflow;

use folds::{check_folds, kfold, stratified_ids, stratified_kfold, validation_range};

#[cfg(feature = "full")]
mod catalog;
#[cfg(feature = "full")]
pub use catalog::*;

// Check packed values in blocks so the inner loop can compare several
// values at a time. Only the block boundary needs a short-circuit branch.
fn array_all<D: ndarray::Dimension>(
    x: ndarray::ArrayView<'_, f64, D>,
    valid: impl Fn(f64) -> bool,
) -> bool {
    if let Some(values) = x.as_slice_memory_order() {
        values
            .chunks(256)
            .all(|block| block.iter().fold(true, |ok, &v| ok & valid(v)))
    } else {
        x.iter().all(|&v| valid(v))
    }
}

fn finite_matrix(x: ndarray::ArrayView2<'_, f64>) -> bool {
    array_all(x, f64::is_finite)
}

fn check_shape(x: &Matrix, width: usize) -> Result<()> {
    if x.is_empty() || x.ncols() != width {
        return Err("expected non-empty X with matching feature count");
    }
    Ok(())
}

fn check(x: &Matrix, width: usize) -> Result<()> {
    check_shape(x, width)?;
    if !finite_matrix(x.view()) {
        return Err("X must be finite");
    }
    Ok(())
}

fn supervised(x: &Matrix, y: &Vector) -> Result<()> {
    check(x, x.ncols())?;
    if x.nrows() != y.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite target per sample");
    }
    Ok(())
}

fn distance2(a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

fn euclidean(a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> f64 {
    let squared = distance2(a, b);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        // Squaring can overflow or erase a small nonzero separation.
        a.iter()
            .zip(b)
            .fold(0.0_f64, |norm, (x, y)| norm.hypot(x - y))
    }
}

fn classes(x: &Matrix, y: &Labels) -> Result<Vec<usize>> {
    check(x, x.ncols())?;
    if x.nrows() != y.len() {
        return Err("expected one label per sample");
    }
    let mut labels = y.to_vec();
    labels.sort_unstable();
    labels.dedup();
    Ok(labels)
}

fn argmax(scores: ndarray::ArrayView1<f64>) -> usize {
    let Some(row) = scores.as_slice() else {
        // Compare in logical order for strided or reversed views.
        return (1..scores.len())
            .fold(0, |best, j| if scores[j] > scores[best] { j } else { best });
    };
    let Some((&first, rest)) = row.split_first() else {
        return 0;
    };
    // Carry the score so each comparison needs only the next input load.
    let (mut best, mut high) = (0, first);
    for (i, &value) in rest.iter().enumerate() {
        if value > high {
            best = i + 1;
            high = value;
        }
    }
    best
}

#[test]
fn argmax_keeps_the_first_winner_in_view_order() {
    use ndarray::{array, s};

    let scores = array![0., 9., 3., f64::NAN, 3., 9., -1.];
    assert_eq!(argmax(scores.view()), 1);
    assert_eq!(argmax(scores.slice(s![..;2])), 1);
    assert_eq!(argmax(scores.slice(s![..5;-1])), 3);
    assert_eq!(argmax(scores.slice(s![2..5])), 0);
    assert_eq!(argmax(scores.slice(s![3..])), 0);
    assert_eq!(argmax(array![-0., 0.].view()), 0);
    assert_eq!(argmax(array![0., f64::INFINITY, f64::INFINITY].view()), 1);
    assert_eq!(argmax(scores.slice(s![..1])), 0);
    assert_eq!(argmax(scores.slice(s![..0])), 0);
}
