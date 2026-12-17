//! Tables for fixed-grid comparisons. Preserve both launch order and
//! baseline/current orientation until the last per-round calculation.
use super::{Measurement, median, ratios};
use anyhow::{Context, Result, ensure};
use std::fmt::Write;

#[derive(Default)]
pub(super) struct Case {
    pairs: Vec<[Measurement; 2]>,
    order: Vec<(u64, usize)>,
}

impl Case {
    pub fn rounds(&self) -> usize {
        self.pairs.len()
    }

    pub fn push(&mut self, pair: [Measurement; 2], first: usize) {
        self.pairs.push(pair);
        let n = self.rounds() as u64;
        self.order.extend([(n, first), (n, 1 - first)]);
    }

    fn render(&self, key: &str, times: &mut String, memory: &mut String) -> Result<()> {
        let n = self.rounds();
        ensure!(
            ratios::balanced(&self.order, n),
            "incomplete reversed blocks for {key}"
        );
        let values =
            |side: usize, k: usize| self.pairs.iter().map(|p| p[side][k]).collect::<Vec<_>>();
        let delta = |k: usize| median(self.pairs.iter().map(|[a, b]| b[k] - a[k]).collect());
        let (a, b) = (values(0, 0), values(1, 0));
        let wins = self.pairs.iter().filter(|[a, b]| b[0] < a[0]).count();
        let ratio = ratios::describe(&a, &b, Some(&self.order))?;
        let position = ratios::by_position(&a, &b, &self.order).context("missing launch ratio")?;
        let split = |first| {
            median(
                self.pairs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.order[2 * i].1 == first)
                    .map(|(_, [a, b])| a[0] / b[0])
                    .collect(),
            )
        };
        writeln!(
            times,
            "| {key} | {:.4} | {:.4} | {:+.4} | {wins}/{n} | {ratio} | {:.4} | {:.4} | {position:.4} |",
            median(a),
            median(b),
            delta(0),
            split(0),
            split(1)
        )?;
        write!(memory, "| {key} |")?;
        for k in 1..=3 {
            write!(
                memory,
                " {:.3} → {:.3} ({:+.3}) |",
                median(values(0, k)),
                median(values(1, k)),
                delta(k)
            )?;
        }
        writeln!(memory)?;
        Ok(())
    }
}

pub(super) fn tables(
    column: &str,
    cases: &[Case],
    tasks: &[&str],
    variants: &[&str],
) -> Result<String> {
    ensure!(
        cases.len() == tasks.len() * variants.len(),
        "incomplete grid"
    );
    let mut times = String::new();
    let mut memory = String::new();
    for (i, case) in cases.iter().enumerate() {
        let key = format!(
            "{} | {}",
            tasks[i / variants.len()],
            variants[i % variants.len()]
        );
        case.render(&key, &mut times, &mut memory)?;
    }
    Ok(format!(
        "### Time (ms)\n\n\
        Medians of paired baseline/current ratios; above 1 favors current. Brackets cover the middle 95% of all resampled reversed blocks. \
        Wins count faster current workers. Split columns keep the same ratio by launch order. \
        First/second mixes both builds; even a constant 4× speedup gives (4 + ¼)/2 = 2.125.\n\n\
        | Operation | {column} | Baseline | Current | Paired Δ | Wins | Ratio [range] | Baseline first | Current first | First/second |\n\
        |---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n{times}\n\
        ### RSS (MiB)\n\n\
        Baseline → current (median paired change). Extra is measured from each worker’s own start.\n\n\
        | Operation | {column} | Start | Peak | Extra |\n\
        |---|---|---:|---:|---:|\n{memory}"
    ))
}
