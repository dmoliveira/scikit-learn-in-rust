//! The daily study assigns a poll to its scheduled UTC minute. An elapsed
//! monotonic minute can finish before that boundary after a clock correction.
use anyhow::{Result, ensure};
use chrono::NaiveDate;
use std::time::Duration;

const MINUTE_MS: i64 = 60_000;
const PREPARATION_MS: i64 = 15 * MINUTE_MS;
const GRACE_MS: i64 = 30_000;

fn midnight(day: NaiveDate) -> i64 {
    day.and_time(chrono::NaiveTime::MIN)
        .and_utc()
        .timestamp_millis()
}

pub(super) fn check_start(day: NaiveDate, now: i64) -> Result<()> {
    ensure!(
        (0..=GRACE_MS).contains(&(now - midnight(day))),
        "outside the first 30 seconds of {day} UTC; cannot start a complete day"
    );
    Ok(())
}

// Wall time can advance slightly less than the monotonic sleep. Allow a
// bounded correction, never a poll before its slot or an unbounded wait.
fn wait_until(
    due: i64,
    now: i64,
    mut clock: impl FnMut() -> Result<i64>,
    mut sleep: impl FnMut(Duration),
) -> Result<i64> {
    if now >= due {
        return Ok(now);
    }
    sleep(Duration::from_millis((due - now) as u64));
    let mut wake = clock()?;
    if wake < due {
        ensure!(due - wake <= 1000, "UTC clock moved backwards during sleep");
        sleep(Duration::from_millis((due - wake) as u64));
        wake = clock()?;
        ensure!(wake >= due, "UTC clock still behind after correction");
    }
    Ok(wake)
}

pub(super) fn begin(
    day: NaiveDate,
    mut clock: impl FnMut() -> Result<i64>,
    sleep: impl FnMut(Duration),
) -> Result<()> {
    let now = clock()?;
    let due = midnight(day);
    ensure!(
        due - now <= PREPARATION_MS,
        "start the recorder at most 15 minutes before {day} UTC"
    );
    if now < due {
        eprintln!("First poll due at {day} 00:00 UTC");
    }
    check_start(day, wait_until(due, now, clock, sleep)?)
}

pub(super) fn poll(
    day: NaiveDate,
    minute: u32,
    mut clock: impl FnMut() -> Result<i64>,
    sleep: impl FnMut(Duration),
) -> Result<bool> {
    // A late first fetch must not shift the 23:59 slot towards the next day.
    let due = midnight(day) + i64::from(minute) * MINUTE_MS;
    let now = clock()?;
    ensure!(
        due - now <= MINUTE_MS + 1000,
        "UTC clock moved backwards between polls"
    );
    Ok(wait_until(due, now, clock, sleep)? - due <= GRACE_MS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::Command;
    use clap::Parser;
    use std::cell::Cell;

    #[test]
    fn a_daily_window_cannot_replace_a_restart_or_a_partial_duration() {
        let parse = |options: &[&str]| {
            Command::try_parse_from(
                ["streams", "capture", "--output", "fresh"]
                    .into_iter()
                    .chain(options.iter().copied()),
            )
        };
        assert!(parse(&[]).is_err());
        assert!(parse(&["--utc-day", "2026-02-29"]).is_err());
        assert!(parse(&["--utc-day", "2026-12-17", "--minutes", "5"]).is_err());
        assert!(parse(&["--utc-day", "2026-12-17", "--resume", "saved"]).is_err());
        assert!(parse(&["--utc-day", "2026-12-17"]).is_ok());
        assert!(parse(&["--minutes", "1440", "--resume", "saved"]).is_ok());
    }

    #[test]
    fn no_poll_before_midnight_or_backdated_after_a_late_wake() -> Result<()> {
        let day = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let boundary = 1_797_465_600_000;
        let now = Cell::new(boundary - 900_000);
        let clock = || Ok(now.get());
        let advance = |d: Duration| now.set(now.get() + d.as_millis() as i64);
        begin(day, clock, advance)?;
        assert_eq!(now.get(), boundary);
        for delta in [-900_001, 30_001, 86_400_000] {
            now.set(boundary + delta);
            assert!(begin(day, clock, |_| panic!("unexpected wait")).is_err());
        }
        for delta in [-1001, -1, 30_001] {
            now.set(boundary - 1000);
            assert!(begin(day, clock, |_| now.set(boundary + delta)).is_err());
        }
        Ok(())
    }

    #[test]
    fn slight_clock_slew_does_not_issue_early_or_abort_the_study() -> Result<()> {
        let day = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let now = Cell::new(midnight(day) + 30_000);
        let clock = || Ok(now.get());
        begin(day, clock, |_| unreachable!())?;
        let mut waits = Vec::new();
        assert!(poll(day, 1, clock, |d| {
            waits.push(d.as_millis());
            now.set(now.get() + d.as_millis() as i64 - i64::from(waits.len() == 1));
        })?);
        assert_eq!(waits, [30_000, 1]);
        assert_eq!(now.get(), midnight(day) + MINUTE_MS);
        now.set(midnight(day) + 1439 * MINUTE_MS + GRACE_MS + 1);
        assert!(!poll(day, 1439, clock, |_| unreachable!())?);
        Ok(())
    }

    #[test]
    fn a_suspend_skips_slots_instead_of_bursting_or_shifting_the_next_day() -> Result<()> {
        let day = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let now = Cell::new(midnight(day));
        let mut attempts = Vec::new();
        for minute in 0..1440 {
            if poll(
                day,
                minute,
                || Ok(now.get()),
                |d| now.set(now.get() + d.as_millis() as i64),
            )? {
                attempts.push(now.get() - midnight(day));
            }
            if minute == 1 {
                now.set(midnight(day) + 4 * 60_000 + 30_000);
            }
        }
        assert_eq!(&attempts[..4], &[0, 60_000, 270_000, 300_000]);
        assert_eq!(attempts.len(), 1438);
        assert_eq!(attempts.last(), Some(&(86_400_000 - 60_000)));
        Ok(())
    }
}
