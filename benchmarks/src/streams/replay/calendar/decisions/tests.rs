use super::*;
use std::fs;

fn pilot(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../docs/streams")
        .join(name)
}

#[test]
fn pilots_stay_separate_and_never_decide_the_study() -> Result<()> {
    for (name, scored) in [
        ("capture", 2022),
        ("pilot-2026-12-16", 398),
        ("pilot-2026-12-16-long", 1978),
    ] {
        let run = replay(&[pilot(name)], Mode::Pilot, None)?;
        let rows = run
            .feeds
            .values()
            .flat_map(|f| f.horizons.values())
            .collect::<Vec<_>>();
        assert_eq!(
            rows.iter()
                .map(|r| r.issues_all_periods.warmup)
                .sum::<usize>(),
            86
        );
        assert_eq!(rows.iter().map(|r| r.descriptive.n).sum::<usize>(), scored);
        assert!(
            rows.iter()
                .all(|r| !r.improvement && r.block_intervals.is_empty())
        );
        let weather = &run.feeds[&Feed::Weather].horizons[&3];
        if name == "capture" {
            assert_eq!(weather.descriptive.n, 74);
            assert!((weather.descriptive.mae["residual"] - 0.1917).abs() < 0.00005);
        }
    }
    let overlap = [pilot("pilot-2026-12-16"), pilot("pilot-2026-12-16-long")];
    assert!(replay(&overlap, Mode::Pilot, None).is_err());
    assert!(replay(&overlap[..1], Mode::Evaluation, None).is_err());
    Ok(())
}

#[test]
fn a_late_wake_or_a_hole_in_development_cannot_complete_follow_up() {
    let mut days: Vec<_> = (0..36)
        .map(|_| Day {
            attempted: 1440,
            meets_daily_minima: true,
            ..Day::default()
        })
        .collect();
    let window =
        |days: &[Day], n| Window::new(&days.iter().collect::<Vec<_>>(), n, Mode::Evaluation);
    assert!(!window(&days, 28).full);
    assert!(window(&days, 29).full);
    days[1].attempted = 0;
    assert!(!window(&days, 36).full);
    days[1].attempted = 1440;
    for day in &mut days[14..16] {
        day.meets_daily_minima = false;
    }
    let complete = window(&days, 29);
    assert_eq!(
        (complete.full, complete.end, complete.complete),
        (true, 28, 12)
    );
    days[16].meets_daily_minima = false;
    days[28].meets_daily_minima = false;
    let extension = window(&days[..29], 29);
    assert_eq!(
        (extension.full, extension.end, extension.complete),
        (false, 35, 11)
    );
    assert!(window(&days, 36).full);
}

#[test]
fn the_first_unscored_forecast_still_has_to_agree() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("pairs.jsonl");
    let inputs = [pilot("capture")];
    // Independent first line from the 600-minute reference replay.
    let line = r#"{"feed":"weather","horizon":3,"measured_ms":1797282000000,"issued_ms":1797282615166,"features":[0.294,0.0],"transition":false,"ready":false,"prediction":{"last":14.7,"ewma":14.7,"level":0.0,"residual":14.7,"seasonal":null},"absolute_error":{"last":0.0,"ewma":0.0,"level":14.7,"residual":0.0},"target_ms":1797283080000,"available_ms":1797283515440,"value":14.7}"#;
    for (text, expected) in [
        (line.to_owned(), "missing or oversized answer"),
        (
            line.replace("\"residual\":14.7", "\"residual\":14.700000000000001"),
            "different answer at line 1",
        ),
        (
            line.replace("\"ready\":false", "\"ready\":false,\"ready\":false"),
            "duplicate field",
        ),
        (line.replace(",\"seasonal\":null", ""), "missing field"),
        (
            line.replace(
                r#"{"last":14.7,"ewma":14.7,"level":0.0,"residual":14.7,"seasonal":null}"#,
                "[14.7,14.7,0.0,14.7,null]",
            ),
            "named fields",
        ),
        (format!("{line} {line}"), "trailing data"),
        (
            line.replace("\"ready\":false", "\"ready\":0"),
            "invalid type",
        ),
    ] {
        fs::write(&path, text)?;
        let error = replay(&inputs, Mode::Pilot, Some(&path))
            .err()
            .context("accepted a truncated log")?;
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
    Ok(())
}

#[test]
fn synthetic_outage_extends_only_the_bike_window() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = rehearsal::record(dir.path())?;
    let study = replay(&paths, Mode::Rehearsal, None)?;
    assert_eq!(
        study.feeds[&Feed::Traffic].missing["repeat_across_captures"],
        1
    );
    assert_eq!(study.feeds[&Feed::Bikes].missing["network"], 3 * 1440);
    // Five steps ahead, the last block contributes only one date. Removing
    // the three holes before drawing changes both reference percentiles.
    assert_eq!(
        study.feeds[&Feed::Bikes].horizons[&5].block_intervals[&4],
        [0.002727585630432954, 0.003472932261336537]
    );
    let mut answered = 0;
    for (feed, result) in &study.feeds {
        let bikes = *feed == Feed::Bikes;
        assert!(result.full_window);
        assert_eq!(result.complete_days, if bikes { 18 } else { 14 });
        for (&h, row) in &result.horizons {
            answered += row.issues_all_periods.warmup + row.issues_all_periods.scored;
            assert_eq!(row.daily.len(), if bikes { 21 } else { 14 });
            assert_eq!(row.block_intervals.len(), 3);
            let (_, last) = row.daily.last_key_value().unwrap();
            assert_eq!(last.scored_received_later_day, h);
            assert!(!row.improvement);
            if bikes {
                assert_eq!(row.descriptive.n, 18 * 1440 - h);
            } else {
                let n = if *feed == Feed::Weather { 240 } else { 1440 };
                assert_eq!(row.descriptive.mae["last"], h as f64 / n as f64);
                assert_eq!(row.seasonal_intersection.mae["seasonal"], 1.);
            }
        }
    }
    assert_eq!(answered, 215_972);
    Ok(())
}

#[test]
fn one_skipped_failure_withholds_two_wins_without_changing_the_forecasts() -> Result<()> {
    let run = |attempts| -> Result<ResultByFeed> {
        let dir = tempfile::tempdir()?;
        let paths = rehearsal::weather(dir.path(), attempts)?;
        Ok(replay(&paths, Mode::WeatherControl, None)?
            .feeds
            .remove(&Feed::Weather)
            .unwrap())
    };
    let a = run(384)?;
    let b = run(383)?;
    assert_eq!((a.accepted, b.accepted), (493, 493));
    assert_eq!(a.missing["network"], b.missing["network"] + 1);
    assert_eq!(a.missing["missed"] + 1, b.missing["missed"]);
    assert_eq!((a.complete_days, b.complete_days), (12, 11));
    for (h, worst) in [(3, -0.1827744696641104), (5, -0.16281010719823538)] {
        let before = &a.horizons[&h];
        let after = &b.horizons[&h];
        assert_eq!(before.issues_all_periods.warmup, 17 - h);
        assert_eq!(before.issues_all_periods.scored, 28 * (17 - h));
        // Decimal 15.3 ↔ 15.6 is exactly at the inclusive transition cutoff.
        // The first issue after each gap is steady; both fits keep learning.
        assert_eq!(before.transitions.n, 14 * (16 - h));
        assert_eq!(before.seasonal_intersection.mae["seasonal"], 0.);
        assert_eq!(before.block_intervals[&4][1], worst);
        assert!(before.improvement && !after.improvement);
        assert_eq!((before.daily.len(), after.daily.len()), (14, 21));
        assert!(after.block_intervals.is_empty());
        assert!(after.complete_day_mean_delta.unwrap() < -0.02);
        assert_eq!(before.descriptive.n, 14 * (17 - h));
        assert_eq!(after.descriptive.n, 15 * (17 - h));
        for (date, original) in &before.daily {
            let changed = &after.daily[date];
            assert_eq!(original.scored_clocks_sha256, changed.scored_clocks_sha256);
            assert_eq!(original.scores, changed.scores);
            if date == "2027-01-02" {
                assert_eq!((original.polls, changed.polls), (384, 383));
                assert!(original.complete && !changed.complete);
            }
        }
    }
    Ok(())
}
