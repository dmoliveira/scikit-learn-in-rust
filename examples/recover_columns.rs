//! Measure the price of putting a high-cardinality field back in input order.
use sklearn_rust::{
    Array2, Matrix, Result,
    compose::{Column, ColumnTransformer, MixedData, Output},
    preprocessing::DropCategory,
};
use std::time::Instant;

fn main() -> Result<()> {
    let output = match std::env::args().nth(1).as_deref() {
        Some("dense") => Output::Dense,
        Some("sparse") | None => Output::Sparse,
        _ => return Err("expected dense or sparse"),
    };
    let n = 4096;
    let x = MixedData {
        numerical: Matrix::from_shape_fn((n, 2), |(i, j)| (i + j) as f64),
        categorical: Array2::from_shape_fn((n, 1), |(i, _)| (i * 73) % n),
    };
    let keep = |j| Column::Numerical {
        columns: vec![j],
        impute: None,
        scale: false,
    };
    let encode = Column::Categorical {
        columns: vec![0],
        drop: DropCategory::None,
        ignore_unknown: true,
    };
    let fitted = ColumnTransformer::new(vec![keep(1), encode, keep(0)], output).fit(&x)?;
    let z = fitted.transform(&x)?;
    assert_eq!(z.features().shape(), (n, n + 2));
    let start = Instant::now();
    let recovered = fitted.inverse_transform(&z)?;
    let millis = start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(recovered.numerical, x.numerical);
    assert_eq!(recovered.categorical, x.categorical);
    println!(
        "{output:?}: recovered all {} cells in {millis:.6} ms",
        3 * n
    );
    Ok(())
}
