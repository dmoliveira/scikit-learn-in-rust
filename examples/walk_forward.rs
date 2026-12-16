//! Compare forecasts from the same origins, with a one-row reporting delay.
use ndarray::s;
use sklearn_rust::{
    Matrix, Result, Vector, linear_model::Ridge, metrics::native::mean_squared_error,
    model_selection::walk_forward, preprocessing::StandardScaler,
};
use std::ops::Range;

fn ridge(x: &Matrix, y: &Vector, train: Range<usize>, query: &Matrix) -> Result<Vector> {
    let inputs = x.slice(s![train.clone(), ..]).to_owned();
    let labels = y.slice(s![train]).to_owned();
    let scaler = StandardScaler::fit(&inputs)?;
    let fit = Ridge::new(1.).fit(&scaler.transform(&inputs)?, &labels)?;
    fit.predict(&scaler.transform(query)?)
}

fn main() -> Result<()> {
    // The alternating shift schedule is known before forecasting. On day 15
    // the high-demand shift changes. Neither learner is told when this happens.
    let days: Vec<_> = (0..31).map(f64::from).collect();
    let x = Matrix::from_shape_fn((days.len(), 1), |(i, _)| (i % 2) as f64);
    let y = Vector::from_shape_fn(days.len(), |i| {
        let shift = 2. * x[[i, 0]] - 1.;
        10. + if i < 15 { 3. * shift } else { -3. * shift }
    });
    let mut totals = [[0.; 3]; 3];
    let mut counts = [0; 3];
    println!("Test days | six-day Ridge | expanding Ridge | persistence (MSE)");
    for window in walk_forward(&days, 6, 1, 2, 2)? {
        let start = window.test.start;
        let query = x.slice(s![window.test.clone(), ..]).to_owned();
        let actual = y.slice(s![window.test]).to_owned();
        let end = window.train.end;
        let rolling = ridge(&x, &y, window.train, &query)?;
        let expanding = ridge(&x, &y, 0..end, &query)?;
        // The day immediately before the test is still unreported.
        let last = Vector::from_elem(actual.len(), y[end - 1]);
        let scores = [
            mean_squared_error(&actual, &rolling)?,
            mean_squared_error(&actual, &expanding)?,
            mean_squared_error(&actual, &last)?,
        ];
        println!("{start:2}–{:2}     {scores:.4?}", start + 1);
        let phase = match start {
            ..15 => 0,
            15..23 => 1,
            _ => 2,
        };
        counts[phase] += actual.len();
        for (total, score) in totals[phase].iter_mut().zip(scores) {
            *total += score * actual.len() as f64;
        }
    }
    for ((name, total), n) in ["Before", "Change", "Later"]
        .into_iter()
        .zip(totals)
        .zip(counts)
    {
        let means = total.map(|x| x / n as f64);
        println!("{name} ({n} forecasts): {means:.4?}");
    }
    Ok(())
}
