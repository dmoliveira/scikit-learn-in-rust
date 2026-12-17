use super::{Chart, GRID, MINT, MUTED, ORANGE, Plot, TEXT};
use sklearn_rust::{Result, metrics::BinaryCalibration};

/// Draw the nonempty bins at their measured mean and frequency. Consecutive
/// frames can use different bin counts while keeping the axes fixed.
pub fn reliability(state: &BinaryCalibration) -> Result<Chart> {
    let count = state.bins().len();
    let ece = state.mean_absolute_gap()?;
    let loss = state.brier_score_loss()?;
    let mut plot = Plot::default();
    let x = |v| 55. + v * 390.;
    let y = |v| 235. - v * 176.;
    for v in [0., 0.5, 1.] {
        plot.grid(y(v), &format!("{v:.1}"));
        plot.label(x(v), 260., "middle", MUTED, &format!("{v:.1}"));
    }
    for j in 0..=count {
        let at = x(j as f64 / count as f64);
        plot.line((at, y(0.)), (at, y(1.)), GRID, 1.);
    }
    plot.line((x(0.), y(0.)), (x(1.), y(1.)), MINT, 2.);
    for bin in state.bins() {
        if let (Some(p), Some(event)) = (bin.mean_prediction, bin.observed_fraction) {
            plot.line((x(p), y(p)), (x(p), y(event)), ORANGE, 3.);
            plot.dot(x(p), y(event), 7., ORANGE);
        }
    }
    let bins = format!("{count} bin{}", if count == 1 { "" } else { "s" });
    plot.label(23., 30., "start", MINT, &bins);
    plot.label(
        455.,
        30.,
        "end",
        TEXT,
        &format!("ECE {ece:.2}   Brier {loss:.2}"),
    );
    plot.label(250., 289., "middle", MUTED, "Mean probability of rain");
    Ok(plot.finish(format!(
        "Observed rain frequency versus predicted probability. {bins}, ECE {ece:.2}, Brier loss {loss:.2}."
    )))
}
