//! Artificial captures run through the same manifest and recorder checks
//! as ordinary inputs. The fixtures never contact a live source.
use super::{DAY, Feed, MINUTE, Manifest, START, digest, write_new};
use crate::streams::{FEEDS, Failure, Forecast, Poll, Reading};
use anyhow::Result;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Default)]
struct Recording {
    events: Vec<u8>,
    polls: usize,
}

impl Recording {
    fn add(&mut self, poll: Poll) -> Result<()> {
        serde_json::to_writer(&mut self.events, &poll)?;
        self.events.push(b'\n');
        self.polls += 1;
        Ok(())
    }

    fn save(self, path: PathBuf, start_ms: i64, minutes: u32, end_ms: i64) -> Result<PathBuf> {
        fs::create_dir(&path)?;
        let meta = Manifest {
            version: 1,
            system: "synthetic calendar test".into(),
            minutes,
            start_ms,
            end_ms,
            polls: self.polls,
            sha256: digest(&self.events),
            resumed: None,
        };
        fs::write(path.join("events.jsonl"), self.events)?;
        write_new(&path.join("manifest.json"), &meta)?;
        Ok(path)
    }
}

// Each fresh recorder sees a constant. Only the continuous replay can
// learn the one-unit jumps across midnight.
pub(super) fn record(root: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for day in 0..36 {
        let path = root.join(format!("{day:02}"));
        let start = START + day * DAY;
        let mut file = Recording::default();
        for minute in 0..1440 {
            for (i, feed) in FEEDS.into_iter().enumerate().filter(|(_, f)| f.due(minute)) {
                let slot = start + i64::from(minute) * MINUTE;
                let received_ms = slot + (i as i64 + 1) * 1000;
                let weather = feed == Feed::Weather;
                let lag = if weather {
                    minute % 6
                } else {
                    u32::from(feed == Feed::Traffic && day == 10 && minute == 0)
                };
                let value = day as f64;
                let reading = Reading {
                    event_s: (slot - i64::from(lag) * MINUTE) / 1000,
                    value,
                };
                let outage = feed == Feed::Bikes && (15..18).contains(&day);
                let updates = if weather {
                    (minute / 6).saturating_sub(2)
                } else {
                    minute
                };
                let forecast = (!outage && (!weather || lag == 0)).then_some(Forecast {
                    issued_ms: received_ms + 10,
                    online: value,
                    frozen: (updates >= 12).then_some(value),
                    predict_ns: (updates > 0).then_some(1),
                    update_ns: (updates > 0).then_some(1),
                });
                file.add(Poll {
                    minute,
                    feed,
                    received_ms,
                    fetch_us: 1,
                    reading: if outage {
                        Err(Failure::Network)
                    } else {
                        Ok(reading)
                    },
                    forecast,
                    rss_bytes: 1024,
                })?;
            }
        }
        paths.push(file.save(path, start, 1440, start + DAY - 50_000)?);
    }
    Ok(paths)
}

// See test_replication_coverage.py. Six fragments per day, at most three
// readings per fragment: neither horizon can learn in a single file.
pub(super) fn weather(root: &Path, jan_2_attempts: u16) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for day in 0..29 {
        let attempts = match day {
            14 | 15 | 28 => 383,
            16 => u32::from(jan_2_attempts),
            _ => 384,
        };
        for first in (0..36).step_by(6) {
            let mut file = Recording::default();
            let start = START + day * DAY + i64::from(first) * 3 * MINUTE;
            let end = if first == 30 { 480 } else { first + 6 };
            for slot in first..end.min(attempts) {
                let minute = (slot - first) * 3;
                let time = start + i64::from(minute) * MINUTE;
                let reading = (slot < 34 && slot % 2 == 0).then_some(Reading {
                    event_s: time / 1000,
                    value: if slot % 4 == 0 { 15.3 } else { 15.6 },
                });
                file.add(Poll {
                    minute,
                    feed: Feed::Weather,
                    received_ms: time + 1000,
                    fetch_us: 1,
                    reading: reading.ok_or(Failure::Network),
                    forecast: reading.map(|r| Forecast {
                        issued_ms: time + 1010,
                        online: r.value,
                        frozen: None,
                        predict_ns: None,
                        update_ns: None,
                    }),
                    rss_bytes: 1024,
                })?;
            }
            let path = root.join(format!("{day:02}-{first:02}"));
            let minutes = (end - first) * 3;
            paths.push(file.save(
                path,
                start,
                minutes,
                start + i64::from(minutes) * MINUTE - 1000,
            )?);
        }
    }
    Ok(paths)
}
