//! Keep model-specific reference tables next to the charts without executing
//! Python in the publishing job. The archived reference binds the fixture
//! bytes and every formatted value to one revision.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs};

pub(super) fn question(id: &str) -> &'static str {
    match id {
        "kde" => "If you double the bandwidth, do the peaks move closer or farther apart?",
        "kmeans" => "Would another starting stop change the final cost?",
        "repeat-sensor" => "Does an identical reading halve the uncertainty?",
        "target-encoding" => "Can a held-out review change its own encoded value?",
        "ridge-cv" => "Which line can move when only the covered reading changes?",
        "rfecv-step" => "Which subset size will a two-at-a-time removal skip?",
        "select-fdr" => "Can a second small p-value rescue the first sensor?",
        "variance-layout" => "Will changing only the storage order affect a strict cutoff?",
        "blank-note" => "What is the score of zero after subtracting the mean?",
        "sigmoid-step" => "Which constraint stops the next update?",
        "batch-loss" => "Will scoring the final model reproduce the loss seen during updates?",
        "fourth-row" => "Can a zero-weight row change the number of allowed leaves?",
        "signed-votes" => "Could a zero total beat every label that received a vote?",
        "rain-rule" => "Can changing the threshold recover yesterday's raw readings?",
        "calibration-gap" => "How many bins does it take to expose the two errors?",
        _ => "What changes when you move the slider one step?",
    }
}

#[derive(Deserialize)]
pub(super) struct Archive {
    revision: String,
    checker_sha256: String,
    books: BTreeMap<String, Reference>,
}

#[derive(Deserialize)]
struct Reference {
    sha256: String,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    values: Vec<String>,
    summary: String,
}

fn digest(path: &str) -> Result<String> {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(fs::read(path)?) {
        write!(hex, "{byte:02x}")?;
    }
    Ok(hex)
}

pub(super) fn load() -> Result<Archive> {
    let archive: Archive =
        serde_json::from_slice(&fs::read("docs/research/notebook-anchors.json")?)?;
    ensure!(
        archive.revision.len() == 40 && archive.revision.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid notebook revision"
    );
    ensure!(
        archive.books.len() == super::BOOKS.len()
            && archive.checker_sha256 == digest("benchmarks/notebook_anchors.py")?,
        "notebook set or independent checker changed; regenerate the Python anchors"
    );
    Ok(archive)
}

// Some captions also mention the input, e.g. "Sensor 5 read 5.0".
// Check the specific numbers for each column: a label or cutoff elsewhere
// in the same sentence must not pass for a result.
fn matches_cells(id: &str, summary: &str, values: &[String]) -> bool {
    let positions: &[usize] = match id {
        "ridge-cv" | "rain-rule" => &[1, 2, 3],
        "variance-layout" => &[0, 2, 3],
        "kmeans" => &[1, 2],
        "sigmoid-step" => &[0, 1, 3],
        "blank-note" => &[0, 3, 6],
        "signed-votes" => &[2, 5, 8],
        "fourth-row" => &[0, 6, 7],
        _ => &[0, 1, 2, 3],
    };
    let tokens: Vec<_> = summary
        .split(|c: char| !c.is_ascii_digit() && !matches!(c, '-' | '+' | '.'))
        .map(|token| token.trim_end_matches('.'))
        .filter(|token| token.bytes().any(|c| c.is_ascii_digit()))
        .collect();
    values.len() <= positions.len()
        && values.iter().zip(positions).all(|(v, &index)| {
            v.parse::<f64>().is_ok_and(f64::is_finite) && tokens.get(index) == Some(&v.as_str())
        })
}

pub(super) fn table(archive: &Archive, id: &str, frames: &[(&str, &str)]) -> Result<String> {
    let (model, setup, headings, interpretation) = match id {
        "kde" => (
            "KernelDensity",
            "Twelve arrival times, a Gaussian kernel and 201 grid points from 06:00 to 16:00.",
            &["Bandwidth (h)", "Peaks"][..],
            "At 1.90 hours two peaks first appear as one on this grid. The arrival times did not change.",
        ),
        "kmeans" => (
            "KMeans",
            "Fifteen sites. Take the first k starting centers from rows 0, 5, 10, 1, 6.",
            &["Stops", "Squared distance (km²)"][..],
            "Three stops cost 0.171 km². Start them at rows 0, 1, 2 instead and the reference fit stops at 0.601 km².",
        ),
        "target-encoding" => (
            "TargetEncoder",
            "One café has one five-star rating, another has sixty. The city mean is three.",
            &["Prior reviews", "One rating", "Sixty ratings"][..],
            "These are full-data mappings. Hold out the first café's only rating and its key is unseen: use the remaining mean, 2.99, even with no smoothing.",
        ),
        "ridge-cv" => (
            "RidgeCV",
            "Six rows, x = 0…5, y = x + 1. Change only the fifth reading. Penalty 1.",
            &["Reading", "All rows", "Held out"][..],
            "The five-row prediction stays at 386/79 ≈ 4.89. Each extra unit in the reading raises its own full-data prediction by 32/111. Using that fit to estimate the error makes the reading look less surprising.",
        ),
        "select-fdr" => (
            "SelectFdr",
            "Five p-values: 0.018, 0.090, 0.018, 0.042, 0.031.",
            &["FDR level", "Sensors kept"][..],
            "At 0.05 the first rank misses 0.01, but the second meets 0.02. Stopping at the first miss would reject neither null.",
        ),
        "sigmoid-step" => (
            "OneClassSVM",
            "Split one unit of weight between (2, 0) and (1, d). Sigmoid kernel with γ = 0.5.",
            &["d", "Share on B (%)", "Twice cost"][..],
            "Compare both endpoints and any feasible stationary point. A flat or downward-curving quadratic cannot have a strict interior minimum.",
        ),
        "variance-layout" => (
            "VarianceThreshold",
            "Alternate one trillion and one trillion plus one. Keep a sensor only above 0.4.",
            &["Rows", "By row", "By column"][..],
            "The exact variance is 0.25. Between 35,000 and 40,000 rows the row-major estimate crosses 0.4. Subtract the trillion first: both layouts give 0.25 at every setting.",
        ),
        "batch-loss" => (
            "MLPRegressor",
            "Zero input, targets 1, 3, 5. No hidden layer. Each epoch uses two batches in order.",
            &["Rate", "During epoch 2", "After epoch 2"][..],
            "At rate 1 the last row moves the bias to 5. Earlier errors were recorded before that move. Rescoring changes the loss even with the same data.",
        ),
        "rfecv-step" => (
            "RFECV",
            "Four folds of eight rows. Sensor C's slope changes sign between folds.",
            &["d", "R² · 1", "R² · 2", "R² · 3"][..],
            "Two sensors give the best score at every setting. Removing two at a time compares only columns 1 and 3 of scores; at d = 2.4 the winner switches to one sensor.",
        ),
        "blank-note" => (
            "PCA",
            "Fit one component to (4, 0), (0, 3) and additional blank notes. Transform a new blank note.",
            &["Blank notes", "Score", "Reconstruction error"][..],
            "Centering takes the origin away from zero. The sign of the score depends on the orientation of the component, but the reconstruction does not.",
        ),
        "repeat-sensor" => (
            "GaussianProcessRegressor",
            "All observations are 1 at position 0. Both the prior variance and independent observation noise variance are 1.",
            &["Count", "Mean", "SD here", "SD at 2"][..],
            "The signal variance here is 1/(1 + count). Seven readings halve the standard deviation of one. A new noisy reading is less certain than the underlying signal.",
        ),
        "signed-votes" => (
            "VotingClassifier",
            "The prior votes for 7 with weight −1. The tree votes for either 12 or 41.",
            &["Tree weight", "Tree votes 12", "Tree votes 41"][..],
            "Only the second tally includes a zero for the intervening class 12. When both votes are negative that zero can win.",
        ),
        "fourth-row" => (
            "HistGradientBoostingRegressor",
            "One tree, cut at 0.5, minimum two rows per leaf. The fourth row has zero weight.",
            &["Row 4", "Prediction at 0", "Prediction at 1"][..],
            "The row cannot move the weighted mean, but crossing the cut changes whether the right leaf has enough rows to split.",
        ),
        "rain-rule" => (
            "BernoulliNB",
            "Wet then dry: first signals 1, 0, later signals 1, 2. Query at 3 with smoothing 0.5.",
            &["Cutoff", "Keep counts (%)", "Replay (%)"][..],
            "At cutoff 1 the early wet hit remains in the stored count. Rebuilding from the raw readings removes it.",
        ),
        "calibration-gap" => (
            "BinaryCalibration",
            "Rain probabilities 0.1 and 0.9, outcomes 1 and 0, equal-width bins.",
            &["Bins", "ECE", "Brier loss"][..],
            "Both errors cancel inside one bin. Two bins expose the gap. The individual squared errors are unchanged.",
        ),
        _ => anyhow::bail!("missing reproduction instructions for {id}"),
    };
    let reference = archive
        .books
        .get(id)
        .context("missing notebook reference")?;
    let revision = &archive.revision;
    let hash = digest(&format!("notebooks/{id}.ipynb"))?;
    ensure!(
        reference.sha256 == hash && frames.len() == reference.rows.len(),
        "stale {id} reference; regenerate the Python anchors"
    );
    let mut table = format!(
        r#"<section class="anchors" id="reproduce">
<h2>Reproduce this result</h2>
<p><strong>{model}</strong> · {setup} {interpretation}</p>
<p>Run the <a href="https://github.com/dmoliveira/scikit-learn-in-rust/blob/{revision}/notebooks/{id}.ipynb">notebook fixture</a> or compare the table with
<a href="https://github.com/dmoliveira/scikit-learn-in-rust/blob/{revision}/benchmarks/notebook_anchors.py">the independent calculation</a>.
Calculation revision <code>{revision}</code>; scikit-learn 1.10.0, NumPy 2.3.5, SciPy 1.18.1.
Notebook SHA-256: <code>{hash}</code>.</p>
<p>From the checkout containing this table, with Rust and <code>uv</code>:</p>
<pre><code>cargo xtask notebooks
cargo xtask notebook-check {id}</code></pre>
<table><caption>Expected output at each slider setting</caption><thead><tr>"#
    );
    for heading in headings {
        write!(table, r#"<th scope="col">{heading}</th>"#)?;
    }
    table.push_str("</tr></thead><tbody>");
    for (i, (row, &(summary, svg))) in reference.rows.iter().zip(frames).enumerate() {
        ensure!(
            summary == row.summary
                && svg.contains(&format!("<title>{summary}</title>"))
                && row.values.len() == headings.len()
                && matches_cells(id, summary, &row.values),
            "stale {id} result at frame {i}; check the Python anchors"
        );
        let (setting, outputs) = row.values.split_first().context("missing chart setting")?;
        write!(
            table,
            r#"<tr tabindex="-1" id="result-{id}-{i}"><th scope="row">{setting}</th>"#
        )?;
        for value in outputs {
            write!(table, "<td>{value}</td>")?;
        }
        table.push_str("</tr>");
    }
    table.push_str(r##"</tbody></table><p><a href="#reproduce">Reproduction steps ↑</a> · <a href="#chart">Return to chart ↑</a></p></section>"##);
    Ok(table)
}

#[test]
fn reject_truncated_reordered_or_unsigned_table_values() {
    let caption = "Sensor 5 read 10.2. Predictions: +1.00 and -0.20.";
    for cells in [
        ["5", "+1.00", "-0.20"],
        ["0.2", "+1.00", "-0.20"],
        ["10.2", "-0.20", "+1.00"],
        ["10.2", "+1.00", "0.20"],
        ["10.2", "+1.0", "-0.20"],
    ] {
        assert!(!matches_cells(
            "ridge-cv",
            caption,
            &cells.map(String::from)
        ));
    }
    assert!(matches_cells(
        "ridge-cv",
        caption,
        &["10.2", "+1.00", "-0.20"].map(String::from)
    ));
    let tied = "Zero-weight row at 1.00. The cut at 0.5 puts 2 rows on the left and 2 on the right. Split. Predictions at 0 and 1: 0 and 9.";
    assert!(!matches_cells(
        "fourth-row",
        tied,
        &["1.00", "2", "9"].map(String::from)
    ));
}
