use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    multiclass::{self, PairwiseVotes},
};

#[pyfunction]
pub fn pairwise_decisions<'py>(
    py: Python<'py>,
    rows: usize,
    classes: usize,
    responses: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut votes = PairwiseVotes::new(rows, classes).map_err(invalid)?;
    for pair in responses.try_iter()? {
        let pair = pair?;
        let (labels, scores): (Classes<'_>, Y<'_>) = pair.extract()?;
        votes
            .push(labels.as_array(), scores.as_array())
            .map_err(invalid)?;
    }
    Ok(py
        .detach(|| votes.finish())
        .map_err(invalid)?
        .into_pyarray(py))
}

#[pyfunction]
pub fn output_code_book(
    py: Python<'_>,
    classes: usize,
    size: f64,
    signed: bool,
    seed: u32,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    Ok(py
        .detach(|| multiclass::output_code_book(classes, size, signed, seed))
        .map_err(invalid)?
        .into_pyarray(py))
}

#[pyfunction]
pub fn decode_output_codes<'py>(
    py: Python<'py>,
    rows: usize,
    book: X<'_>,
    responses: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let book = book.as_array().to_owned();
    if book.is_empty() || rows == 0 || rows > isize::MAX as usize / book.ncols() / size_of::<f64>()
    {
        return Err(invalid(
            "expected a nonempty code book and prediction batch",
        ));
    }
    // Consume each bit directly into the Rust workspace. Even a model
    // that reuses its response buffer cannot overwrite an earlier bit.
    let mut scores = Matrix::zeros((rows, book.ncols()));
    let mut responses = responses.try_iter()?;
    for mut column in scores.columns_mut() {
        let response = responses
            .next()
            .ok_or_else(|| invalid("missing bit response"))??;
        let values: Y<'_> = response.extract()?;
        let values = values.as_array();
        if values.len() != rows {
            return Err(invalid("expected one bit response per sample"));
        }
        column.assign(&values);
    }
    if responses.next().transpose()?.is_some() {
        return Err(invalid("too many bit responses"));
    }
    Ok(py
        .detach(|| multiclass::decode_output_codes(&scores, &book))
        .map_err(invalid)?
        .into_pyarray(py))
}
