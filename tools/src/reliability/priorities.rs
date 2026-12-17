//! Cross-check the human-maintained priority tables against the scoped
//! dashboard. An example in a grouped row need not apply to every member.
use super::DashboardEstimator;
use anyhow::{Context, Result, bail, ensure};
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag};
use std::collections::{BTreeMap, BTreeSet};

fn priority(title: &str) -> Result<Option<usize>> {
    let key = title.split([':', ' ', ']']).next().unwrap_or_default();
    match key.as_bytes() {
        b"P1" => Ok(Some(0)),
        b"P2" => Ok(Some(1)),
        b"P3" => Ok(Some(2)),
        [b'P', b'0'..=b'9', ..] => bail!("unexpected priority {key}"),
        _ => Ok(None),
    }
}

fn identifiers(cell: &str) -> Result<Vec<&str>> {
    cell.split(',')
        .map(|s| {
            s.trim()
                .strip_prefix('`')
                .and_then(|s| s.strip_suffix('`'))
                .with_context(|| format!("expected a backticked identifier in {cell}"))
        })
        .collect()
}

pub(super) fn check(text: &str, rows: &[DashboardEstimator]) -> Result<[usize; 3]> {
    let mut remaining: BTreeMap<_, _> = rows
        .iter()
        .map(|row| ((row.module.as_str(), row.name.as_str()), &row.theorems))
        .collect();
    let mut totals = [0; 3];
    let mut summary = [None; 3];
    let mut section = None;
    let mut sections = 0;
    // Use real Markdown boundaries so fenced examples and table headers
    // cannot add paths. Only the first three columns have a fixed format.
    let events = Parser::new_ext(text, Options::ENABLE_TABLES).into_offset_iter();
    for (event, range) in events {
        match event {
            Event::Start(Tag::Heading {
                level: HeadingLevel::H2,
                ..
            }) => {
                section = priority(text[range].trim_start_matches('#').trim())?;
                if let Some(i) = section {
                    ensure!(i == sections, "expected P1, P2, P3 exactly once in order");
                    sections += 1;
                }
            }
            Event::Start(Tag::TableRow) => {
                let mut cells = text[range]
                    .trim_start_matches('|')
                    .split('|')
                    .map(str::trim);
                let module = cells.next().context("empty priority row")?;
                let Some(i) = section else {
                    if let Some(j) = priority(module.trim_start_matches('['))? {
                        let paths = cells
                            .next()
                            .context("missing path count")?
                            .parse::<usize>()?;
                        let links = cells
                            .next()
                            .context("missing linked count")?
                            .parse::<usize>()?;
                        ensure!(
                            summary[j].replace((paths, links)).is_none(),
                            "duplicate {module}"
                        );
                    }
                    continue;
                };
                let names = identifiers(cells.next().context("missing estimators")?)?;
                let examples = identifiers(cells.next().context("missing theorem examples")?)?;
                let mut used = BTreeSet::new();
                for name in names {
                    let links = remaining.remove(&(module, name)).with_context(|| {
                        format!("unknown or repeated priority path {module}.{name}")
                    })?;
                    let mut found = false;
                    for link in links {
                        if examples.contains(&link.name.as_str()) {
                            found = true;
                            used.insert(link.name.as_str());
                        }
                    }
                    ensure!(found, "no scoped example for {module}.{name} in its row");
                    totals[i] += 1;
                }
                for example in examples {
                    ensure!(
                        used.contains(example),
                        "unlinked {module} example: {example}"
                    );
                }
            }
            _ => {}
        }
    }
    if let Some(((module, name), _)) = remaining.first_key_value() {
        bail!("missing priority for {module}.{name}");
    }
    for (i, n) in totals.iter().copied().enumerate() {
        ensure!(
            n > 0 && summary[i] == Some((n, n)),
            "P{} needs {n} paths and {n} linked paths",
            i + 1
        );
    }
    Ok(totals)
}

#[test]
fn grouped_examples_cannot_hide_a_missing_estimator_or_scope() -> Result<()> {
    let map = std::fs::read_to_string(super::root()?.join("proofs/README.md"))?;
    let rows = super::build()?.estimators;
    check(&map, &rows)?;
    // The original grouped row mentioned only the neighboring PLS models.
    // The total path count and every displayed theorem still looked valid.
    for (from, to, error) in [
        (
            "`deflated_pseudoinverse`, `deflated_score`",
            "`deflated_score`",
            "no scoped example for cross_decomposition.CCA",
        ),
        (
            "`CCA`, `PLSCanonical`",
            "`PLSCanonical`, `PLSCanonical`",
            "repeated priority path",
        ),
        (
            "`CCA`, `PLSCanonical`",
            "`PLSCanonical`",
            "unlinked cross_decomposition example",
        ),
        ("## P3:", "## P4:", "unexpected priority P4"),
    ] {
        let changed = map.replace(from, to);
        let message = check(&changed, &rows).unwrap_err().to_string();
        assert!(message.contains(error), "{message}");
    }
    let missing = map
        .replace("`CCA`, `PLSCanonical`", "`PLSCanonical`")
        .replace(
            "`deflated_pseudoinverse`, `deflated_score`",
            "`deflated_score`",
        );
    let error = check(&missing, &rows).unwrap_err().to_string();
    assert!(
        error.contains("missing priority for cross_decomposition.CCA"),
        "{error}"
    );
    Ok(())
}
