"""Offline end-to-end rehearsal: use a real Rust calendar, never a feed.

Build sklearn-bench first. All artificial recordings and output stay in
a temporary directory. No synthetic score is evidence for a model.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from replication import DAY, ROOT, START, day
from check_replication import check as check_answers


def synthetic_capture(directory, index):
    """Constant within each file, increasing by one across midnight.

    An independent daily recorder sees no change, so its stored residuals
    are exactly zero. The continuous replay has to learn across the joins.
    """
    directory.mkdir()
    start = START + index * DAY
    events = bytearray()
    for minute in range(1440):
        for offset, feed in enumerate(("weather", "traffic", "bikes"), 1):
            if feed == "weather" and minute % 3:
                continue
            scheduled = start + 60000 * minute
            received = scheduled + 1000 * offset
            weather = feed == "weather"
            source = scheduled - (minute % 6 * 60000 if weather else 0)
            if feed == "traffic" and index == 10 and minute == 0:
                source -= 60000  # The last tick from the previous capture.
            reading = {"Ok": dict(event_s=source // 1000, value=index)}
            forecast = None
            if feed == "bikes" and index in (15, 16, 17):
                reading = {"Err": "network"}
            elif not weather or minute % 6 == 0:
                updates = max(0, minute // 6 - 2) if weather else minute
                forecast = dict(issued_ms=received + 10, online=index,
                                frozen=index if updates >= 12 else None,
                                predict_ns=1 if updates else None, update_ns=1 if updates else None)
            row = dict(minute=minute, feed=feed, received_ms=received, fetch_us=1,
                       reading=reading, forecast=forecast, rss_bytes=1024)
            events.extend((json.dumps(row) + "\n").encode())
    manifest = dict(version=1, system="synthetic calendar test", minutes=1440,
                    start_ms=start, end_ms=start + DAY - 50000, polls=events.count(b"\n"),
                    sha256=sha256(events).hexdigest())
    (directory / "events.jsonl").write_bytes(events)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


class CalendarStudy(unittest.TestCase):
    def test_full_window_extension_and_training_history(self):
        binary = os.environ.get("SKLEARN_BENCH", ROOT / "target/release/sklearn-bench")
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            base = Path(tmp)
            series = [synthetic_capture(base / f"day-{i}", i) for i in range(36)]
            calendar = base / "rust.json"
            subprocess.run([binary, "streams", "calendar", *series, "--output", calendar],
                           check=True, timeout=90)
            report = base / "scores.json"
            answers = base / "answers.jsonl"
            command = [sys.executable, ROOT / "benchmarks/replication.py", *series,
                       "--calendar", calendar, "--evaluation", "--output", report]
            subprocess.run([*command, "--pairs", answers], check=True, timeout=120)
            check_answers(series, calendar, report, answers)
            result = json.loads(report.read_bytes())
            self.assertEqual(result["calendar"]["checked_days_by_feed_horizon"], 36 * 6)
            weather, traffic, bikes = (result["feeds"][f] for f in ("weather", "traffic", "bikes"))
            self.assertEqual(traffic["missing"]["repeat_across_captures"], 1)
            for feed, count, complete in ((weather, 240, 14), (traffic, 1440, 14), (bikes, 1440, 18)):
                self.assertTrue(feed["full_window"])
                self.assertEqual(feed["complete_days"], complete)
                for h, row in feed["horizons"].items():
                    self.assertEqual(len(row["daily"]), 21 if feed is bikes else 14)
                    self.assertEqual(set(row["block_intervals"]), {"1", "2", "4"})
                    if feed is bikes:
                        self.assertEqual(feed["missing"]["network"], 3 * 1440)
                        self.assertEqual(row["descriptive"]["n"], count * complete - int(h))
                    else:
                        self.assertEqual(row["descriptive"]["n"], count * complete)
                        self.assertAlmostEqual(row["descriptive"]["mae"]["last"], int(h) / count)
                        self.assertEqual(row["seasonal_intersection"]["mae"]["seasonal"], 1.)
                    last = list(row["daily"].values())[-1]
                    self.assertEqual(last["scored_received_later_day"], int(h))
            # The calendar alone has no seasonal baseline. A wrong seasonal
            # loss can still have the right issue times and paired difference.
            seasonal = weather["horizons"]["3"]["seasonal_intersection"]
            for key in ("mae", "paired_minus_last"):
                seasonal[key]["seasonal"] -= 1.
            report.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "seasonal_intersection seasonal MAE"):
                check_answers(series, calendar, report, answers)
            # Alter a development cohort only. Correct evaluation clocks and
            # counts alone cannot establish that the model saw the same past.
            altered = json.loads(calendar.read_bytes())
            first = altered["feeds"]["weather"]["days"][day(START)]
            first["by_issue_horizon"]["3"]["scored_clocks_sha256"] = "f" * 64
            calendar.write_text(json.dumps(altered))
            pairs = base / "bad.jsonl"
            failed = subprocess.run([*command[:-1], base / "bad.json", "--pairs", pairs],
                                    text=True, capture_output=True, timeout=120)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(f"weather horizon 3 on {day(START)}", failed.stderr)
            self.assertFalse((base / "bad.json").exists())
            self.assertFalse(pairs.exists())


if __name__ == "__main__":
    unittest.main()
