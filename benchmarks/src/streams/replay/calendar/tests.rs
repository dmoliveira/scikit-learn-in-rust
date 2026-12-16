use super::*;
use crate::streams::{Failure, Poll, Reading, Track};
use std::fs;

#[test]
fn calendar_and_recorder_still_ask_the_frozen_questions() -> Result<()> {
    // Pin the pre-collection bytes, then check the actual recorder and the
    // independent calendar against them. Do not use the file to configure either.
    let bytes = include_bytes!("../../../../../docs/streams/replication.json");
    assert_eq!(
        digest(bytes),
        "08c6dc557bcb6b88765bdb6194df86815bf97ed757971b410bf07cdd71cab44f"
    );
    let plan: serde_json::Value = serde_json::from_slice(bytes)?;
    assert_eq!(plan["warmup_answers"], WARMUP);
    assert_eq!(plan["minimum_day_fraction"], MIN_POLL_FRACTION);
    assert_eq!(plan["step"], sklearn_bench::online::RATE);
    assert_eq!(plan["feeds"].as_object().unwrap().len(), FEEDS.len());
    for feed in FEEDS {
        let name = serde_json::to_value(feed)?;
        let cfg = &plan["feeds"][name.as_str().unwrap()];
        let period: u32 = serde_json::from_value(cfg["poll_minutes"].clone())?;
        let gap: i64 = serde_json::from_value(cfg["gap_s"].clone())?;
        let [level, change]: [f64; 2] = serde_json::from_value(cfg["scales"].clone())?;
        let calendar = Series::default().finish(feed, 0, 0)?;
        let horizons = &calendar.days["1970-01-01"].by_issue_horizon;
        assert_eq!(cfg["unit"], calendar.unit);
        assert_eq!(
            cfg["horizons"],
            serde_json::to_value(horizons.keys().collect::<Vec<_>>())?
        );
        assert!((0..1440).all(|m| feed.due(m) == m.is_multiple_of(period)));
        assert!(feed.contiguous(gap) && !feed.contiguous(gap + 1));
        assert_eq!(feed.contiguous(gap - 1), feed != Feed::Weather);
        assert_eq!(feed.features(level / 2., -change / 4.), [0.5, -0.25]);
        assert_eq!(feed.features(2. * level, -2. * change), [1., -1.]);
    }
    Ok(())
}

// Each directory comes from a new recorder. The local warm-up and predictions
// are valid for that file, but not for the continuous multi-day comparison.
fn capture(start: i64, minutes: u32, repeat_first: bool, valid: u32) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let mut track = Track::default();
    let mut events = vec![];
    for minute in 0..minutes {
        let timestamp = start + i64::from(minute) * MINUTE;
        let received_ms = timestamp + 1_000;
        let source = if minute == 0 && repeat_first {
            timestamp - MINUTE
        } else {
            timestamp
        };
        let reading = (minute < valid)
            .then_some(Reading {
                event_s: source / 1000,
                value: (source / MINUTE % 1000) as f64,
            })
            .ok_or(Failure::Network);
        let feed = Feed::Bikes;
        let step = track.observe(feed, reading, received_ms, || Ok(received_ms))?;
        let poll = Poll {
            minute,
            feed,
            received_ms,
            reading,
            forecast: step.forecast,
            rss_bytes: 1000,
            fetch_us: 300,
        };
        serde_json::to_writer(&mut events, &poll)?;
        events.push(b'\n');
    }
    let meta = Manifest {
        version: 1,
        system: "test".into(),
        start_ms: start,
        end_ms: start + i64::from(minutes - 1) * MINUTE + 2_000,
        minutes,
        polls: minutes as usize,
        sha256: digest(&events),
        resumed: None,
    };
    write_new(&dir.path().join("manifest.json"), &meta)?;
    fs::write(dir.path().join("events.jsonl"), events)?;
    Ok(dir)
}

#[test]
fn midnight_retains_questions_and_warmup_but_not_a_repeated_tick() -> Result<()> {
    let midnight = 20_802 * DAY;
    let a = capture(midnight - 21 * MINUTE, 21, false, 21)?;
    let b = capture(midnight, 7, true, 7)?;
    let c = capture(midnight + 2 * DAY, 2, false, 2)?;
    let paths = [&a, &b, &c].map(|dir| dir.path().to_owned());
    let report = audit(&paths)?;
    let days = &report.feeds[&Feed::Bikes].days;
    let before = &days["2026-12-14"].by_issue_horizon;
    assert_eq!((before[&1].warmup, before[&1].scored), (12, 9));
    assert_eq!(before[&1].scored_received_later_day, 1);
    assert_eq!((before[&5].warmup, before[&5].scored), (16, 5));
    assert_eq!(before[&5].scored_received_later_day, 5);
    let after = &days["2026-12-15"];
    assert_eq!(
        (after.attempted, after.repeated_at_join, after.accepted),
        (7, 1, 6)
    );
    assert_eq!(after.by_issue_horizon[&5].scored, 1);
    assert_eq!(after.by_issue_horizon[&5].discarded_at_gap, 5);
    let missing = &days["2026-12-16"];
    assert!(!missing.meets_daily_minima);
    assert_eq!(missing.attempted, 0);
    assert_eq!(missing.by_issue_horizon[&1].persistence_mae, None);
    let last = &days["2026-12-17"].by_issue_horizon;
    assert_eq!((last[&1].scored, last[&1].pending), (1, 1));
    assert_eq!(last[&5].pending, 2);
    assert!(audit(&[paths[1].clone(), paths[0].clone()]).is_err());
    assert!(audit(&[paths[0].clone(), paths[0].clone()]).is_err());
    Ok(())
}

#[test]
fn daily_denominator_includes_the_entire_day_and_requires_both_horizons() -> Result<()> {
    let midnight = 20_802 * DAY;
    let a = capture(midnight, 1151, false, 1151)?;
    let b = capture(midnight + DAY, 1152, false, 1152)?;
    // Twelve scored short leads but only eight long leads after the outage.
    let c = capture(midnight + 2 * DAY, 1440, false, 13)?;
    let report = audit(&[
        a.path().to_owned(),
        b.path().to_owned(),
        c.path().to_owned(),
    ])?;
    let bikes = &report.feeds[&Feed::Bikes].days;
    assert!(!bikes["2026-12-15"].meets_daily_minima);
    assert!(bikes["2026-12-16"].meets_daily_minima);
    let partial = &bikes["2026-12-17"];
    assert_eq!((partial.attempted, partial.rejected), (1440, 1427));
    assert_eq!(partial.by_issue_horizon[&1].scored, 12);
    assert_eq!(partial.by_issue_horizon[&5].scored, 8);
    assert!(!partial.meets_daily_minima);
    let weather = &report.feeds[&Feed::Weather].days["2026-12-16"];
    assert_eq!((weather.planned, weather.skipped), (384, 384));
    assert!(!weather.meets_daily_minima);
    Ok(())
}

#[test]
fn original_restarted_capture_recovers_both_horizons_by_issue_day() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams/capture");
    let report = audit(&[path])?;
    for (feed, short, long, mae) in [
        (Feed::Weather, 74, 68, 0.1770270270270273),
        (Feed::Traffic, 375, 361, 35.424),
        (Feed::Bikes, 578, 566, 0.384083044982699),
    ] {
        let days = &report.feeds[&feed].days;
        assert_eq!(days.len(), 2);
        assert_eq!(days["2026-12-14"].skipped, 0);
        assert_eq!(
            days["2026-12-15"].skipped,
            if feed == Feed::Weather { 3 } else { 8 }
        );
        for (h, expected) in [(feed.horizon(), short), (5, long)] {
            let mut n = 0;
            let mut total = 0.;
            for day in days.values() {
                let a = &day.by_issue_horizon[&h];
                assert_eq!(
                    a.issued,
                    a.scored + a.pending + a.discarded_at_gap + a.nonpositive_lead + a.warmup
                );
                n += a.scored;
                total += a.persistence_mae.unwrap() * a.scored as f64;
            }
            assert_eq!(n, expected);
            if h == feed.horizon() {
                assert!((total / n as f64 - mae).abs() < 1e-12);
            }
        }
    }
    Ok(())
}
