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
struct Archive {
    revision: String,
    books: BTreeMap<String, Reference>,
}

#[derive(Deserialize)]
struct Reference {
    sha256: String,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    values: [String; 3],
    summary: String,
}

pub(super) fn table(id: &str, frames: &[(&str, &str)], refresh: bool) -> Result<String> {
    let (model, setup, headings, interpretation) = match id {
        "ridge-cv" => (
            "RidgeCV",
            "Six rows, x = 0…5, y = x + 1. Change only the fifth reading. Penalty 1.",
            ["Reading", "All rows", "Held out"],
            "The five-row prediction stays at 4.89. The full fit moves toward the altered reading and understates its error.",
        ),
        "variance-layout" => (
            "VarianceThreshold",
            "Alternate one trillion and one trillion plus one. Keep a sensor only above 0.4.",
            ["Rows", "By row", "By column"],
            "The exact variance is 0.25. At 40,000 rows a rounded running sum changes the row-major decision. The readings did not become more variable.",
        ),
        _ => return Ok(String::new()),
    };
    let archive: Archive =
        serde_json::from_slice(&fs::read("docs/research/notebook-anchors.json")?)?;
    let reference = archive
        .books
        .get(id)
        .context("missing notebook reference")?;
    let revision = archive.revision;
    let digest = Sha256::digest(fs::read(format!("notebooks/{id}.ipynb"))?);
    let hash = digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let matched = reference.sha256 == hash
        && frames.len() == reference.rows.len()
        && frames
            .iter()
            .zip(&reference.rows)
            .all(|((summary, _), row)| {
                let mut tail = *summary;
                *summary == row.summary
                    && row.values.iter().all(|v| {
                        let Some((_, rest)) = tail.split_once(v) else {
                            return false;
                        };
                        tail = rest;
                        true
                    })
            });
    if refresh && !matched {
        return Ok(String::new());
    }
    ensure!(
        matched,
        "stale {id} reference; regenerate and verify the Python anchors"
    );
    ensure!(
        revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid notebook revision"
    );
    let mut table = format!(
        r#"<section class="anchors" id="reproduce">
<h2>Reproduce this result</h2>
<p><strong>{model}</strong> · {setup} {interpretation}</p>
<p>Run the <a href="{id}.ipynb" download>notebook fixture</a> or compare the table with
<a href="https://github.com/dmoliveira/scikit-learn-in-rust/blob/{revision}/benchmarks/notebook_anchors.py">the independent calculation</a>.
Reference revision <code>{revision}</code>; scikit-learn 1.10.0, NumPy 2.3.5.</p>
<pre><code>cargo xtask notebooks
python -m pip install -r benchmarks/requirements.txt
python benchmarks/notebook_anchors.py --record</code></pre>
<table><caption>Expected output at each slider setting</caption><thead><tr>"#
    );
    for heading in headings {
        write!(table, r#"<th scope="col">{heading}</th>"#)?;
    }
    table.push_str("</tr></thead><tbody>");
    for (i, row) in reference.rows.iter().enumerate() {
        let [a, b, c] = &row.values;
        ensure!(
            row.values
                .iter()
                .all(|v| v.parse::<f64>().is_ok_and(f64::is_finite)),
            "non-numeric reference value"
        );
        write!(
            table,
            r##"<tr tabindex="-1" id="result-{id}-{i}"><th scope="row">{a}</th><td>{b}</td><td>{c}</td></tr>"##
        )?;
    }
    table.push_str(r##"</tbody></table><p><a href="#reproduce">Reproduction steps ↑</a> · <a href="#chart">Return to chart ↑</a></p></section>"##);
    Ok(table)
}
