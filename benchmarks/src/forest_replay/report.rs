//! Only explain the selected query after checking the full comparison.
use super::{
    Capture, ForestPair, TEST, TREES,
    archive::{Row, Trial},
    rmse,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write};

fn differences(a: &[Trial; 8], b: &[Trial; 8]) -> Value {
    let pairs = a.iter().zip(b);
    json!({
        "structure_sha256": pairs.clone().filter(|(a,b)| a.structure_sha256 != b.structure_sha256).count(),
        "predictions_sha256": pairs.clone().filter(|(a,b)| a.predictions_sha256 != b.predictions_sha256).count(),
        "rmse": pairs.filter(|(a,b)| a.rmse != b.rmse).count(),
    })
}

pub(super) fn check(
    [linux, apple]: &[Capture; 2],
    pair: &ForestPair,
    mut saved: Value,
) -> Result<()> {
    let cuts = &pair.changed;
    let (ids, gap, peak) = pair.gaps();
    // NumPy can group additions differently. All other fields, including
    // both prediction hashes and the complete list of cuts, are exact.
    let stored = saved
        .pointer_mut("/seed42/prediction_rmse")
        .context("missing prediction RMSE")?;
    ensure!(
        (stored.as_f64().context("invalid prediction RMSE")? - gap).abs() < 1e-12,
        "wrong prediction RMSE"
    );
    *stored = json!(gap);
    let expected = json!({
        "original": differences(&linux.original, &apple.original),
        "rounded": differences(&linux.rounded, &apple.rounded),
        "seed42": {
            "changed_predictions": ids, "largest_change": peak, "prediction_rmse": gap,
            "changed_trees": cuts.iter().map(|c| c.tree).collect::<BTreeSet<_>>().len(),
            "aligned_leaves": pair.leaves, "nested_changes": cuts.iter().filter(|c| c.nested).count(),
            "reversed_children": cuts.iter().filter(|c| c.reversed_children).count(),
            "switched_tree_queries": cuts.iter().map(|c| c.switched.len()).sum::<usize>(),
            "changed_cuts": cuts
        }
    });
    ensure!(saved == expected, "comparison does not match the replay");
    Ok(())
}

impl ForestPair {
    fn gaps(&self) -> (Vec<usize>, f64, f64) {
        let [a, b] = &self.predictions;
        let ids: Vec<_> = (0..TEST).filter(|&i| a[i] != b[i]).collect();
        let peak = ids.iter().map(|&i| (a[i] - b[i]).abs()).fold(0., f64::max);
        (ids, rmse(a, b), peak)
    }

    pub(super) fn explain(&self, query: usize, row: &Row) -> Result<String> {
        let [a, b] = &self.predictions;
        let (ids, gap, peak) = self.gaps();
        let candidates: usize = self.changed.iter().map(|c| c.exact.candidates).sum();
        let mut text = format!(
            "Seed 42: {TREES} trees, {} matched leaves, {} changed cuts, {candidates} exact candidates.\n\
             {} of {TEST} predictions differ. Between-host RMSE {gap:.5}; largest change {peak:.5}.\n\
             Query {query}: Linux {:.5}, macOS {:.5}, Linux − macOS {:+.5}.\n",
            self.leaves,
            self.changed.len(),
            ids.len(),
            a[query],
            b[query],
            a[query] - b[query]
        );
        let mut switches = 0;
        for c in self.changed.iter().filter(|c| c.switched.contains(&query)) {
            switches += 1;
            let orientation = if c.reversed_children {
                "reversed"
            } else {
                "aligned"
            };
            let nested = if c.nested {
                " below an earlier change"
            } else {
                ""
            };
            writeln!(
                text,
                "Tree {}{nested}: {} of {} cuts tie on {} training rows. Children {orientation}.",
                c.tree, c.exact.optima, c.exact.candidates, c.train
            )?;
            if c.sample.len() == c.train {
                write!(text, "Training rows × draws:")?;
                for (i, w) in &c.sample {
                    write!(text, " {i}×{w}")?;
                }
                text.push('\n');
            }
            let votes = self.votes[c.tree];
            for (k, host) in ["Linux", "macOS"].into_iter().enumerate() {
                let (j, cut) = c.cuts[k];
                let x = row[j];
                let (test, side) = if x <= cut {
                    ("≤", "left")
                } else {
                    (">", "right")
                };
                writeln!(
                    text,
                    "{host} {}: x[{j}] = {x:.5} {test} {cut:.5} → {side}, leaf {:.5}",
                    c.paths[k], votes[k]
                )?;
            }
            writeln!(
                text,
                "Tree contribution: ({:.5} − {:.5}) / {TREES} = {:+.5}.",
                votes[0],
                votes[1],
                (votes[0] - votes[1]) / TREES as f64
            )?;
        }
        if switches == 0 {
            writeln!(
                text,
                "All {TREES} trees sent this query to matching training groups."
            )?;
        }
        Ok(text)
    }
}
