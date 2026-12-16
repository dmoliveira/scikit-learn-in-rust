//! Publish the reviewed Markdown verbatim, without older releases or the index.
use anyhow::{Context, Result, ensure};
use pulldown_cmark::{Event, HeadingLevel, Parser, Tag};
use std::fs;

pub fn write() -> Result<()> {
    let version = env!("CARGO_PKG_VERSION");
    let changelog = fs::read_to_string("CHANGELOG.md")?;
    let body = extract(&changelog, version)?;
    let path = format!("target/release-notes-v{version}.md");
    fs::write(&path, format!("{body}\n"))?;
    println!("Review {path} for v{version}");
    Ok(())
}

fn extract<'a>(text: &'a str, version: &str) -> Result<&'a str> {
    // Use real heading boundaries: a code example can contain `##` too.
    let mut headings =
        Parser::new(text)
            .into_offset_iter()
            .filter_map(|(event, range)| match event {
                Event::Start(Tag::Heading {
                    level: HeadingLevel::H2,
                    ..
                }) => Some(range.start),
                _ => None,
            });
    let pending = headings.next().context("missing ## Unreleased")?;
    let start = headings.next().context("missing versioned release notes")?;
    ensure!(
        text[pending..start].trim() == "## Unreleased",
        "move all Unreleased entries into the new version before publishing"
    );
    let end = headings.next().unwrap_or(text.len());
    let (title, body) = text[start..end].split_once('\n').context("empty release")?;
    let date = title.trim_end().strip_prefix(&format!("## {version} — "));
    ensure!(
        date.is_some_and(|d| d.replace(|c: char| c.is_ascii_digit(), "0") == "0000-00-00"),
        "expected ## {version} — YYYY-MM-DD as the newest release, found {title}"
    );
    let body = body.trim();
    ensure!(
        !body.starts_with('#') && body.contains("\n### "),
        "start with a short introduction followed by categorized changes"
    );
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_markdown_and_stops_before_previous_release() -> Result<()> {
        let body = "Try it.\n\n### Added\n\n```text\n## Example\n```";
        let text = format!(
            "# Notes\n\n## Unreleased\n\n## 0.2.0 — 2026-12-16\n\n{body}\n\n## 0.1.0 — 2026-11-01\n\nOld."
        );
        assert_eq!(extract(&text, "0.2.0")?, body);
        assert!(extract(&text, "0.1.0").is_err());
        let pending = text.replace("Unreleased", "Unreleased\n\n- Still pending");
        assert!(extract(&pending, "0.2.0").is_err());
        let undated = text.replace("2026-12-16", "YYYY-MM-DD");
        assert!(extract(&undated, "0.2.0").is_err());
        Ok(())
    }
}
