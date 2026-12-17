"""Can one missed poll change the decision without changing a single forecast?

Artificial weather only. Build sklearn-bench first, as for test_replication_calendar.py.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from check_replication import check
from replication import DAY, ROOT, START


def weather_series(root, short_days):
    """Seventeen readings per day. No individual recorder ever receives a label."""
    paths = []
    for index in range(29):
        attempts = 383 if index in short_days else 384
        # Five fragments of six slots and one longer fragment cover a day.
        # Each has at most three readings. Only a continuous replay can
        # learn or score at horizons three and five, even within one day.
        for first in range(0, 36, 6):
            start = START + index * DAY + first * 180_000
            stop = 480 if first == 30 else first + 6
            minutes = (stop - first) * 3
            events = bytearray()
            for slot in range(first, min(stop, attempts)):
                minute = 3 * (slot - first)
                time = start + minute * 60_000
                reading = {"Err": "network"}
                forecast = None
                if slot % 2 == 0 and slot // 2 < 17:
                    value = (15.3, 15.6)[slot // 2 % 2]
                    reading = {"Ok": {"event_s": time // 1000, "value": value}}
                    forecast = {"issued_ms": time + 1010, "online": value, "frozen": None,
                                "predict_ns": None, "update_ns": None}
                event = {"feed": "weather", "minute": minute, "received_ms": time + 1000,
                         "reading": reading, "forecast": forecast, "rss_bytes": 1024, "fetch_us": 1}
                events.extend((json.dumps(event) + "\n").encode())
            meta = {"version": 1, "system": "synthetic weather coverage", "minutes": minutes,
                    "start_ms": start, "end_ms": start + minutes * 60_000 - 1000,
                    "polls": events.count(b"\n"), "sha256": sha256(events).hexdigest()}
            path = root / f"{index:02}-{first:02}"
            path.mkdir()
            (path / "events.jsonl").write_bytes(events)
            (path / "manifest.json").write_text(json.dumps(meta))
            paths.append(path)
    return paths


def replay(root, short_days):
    paths = weather_series(root, short_days)
    binary = os.environ.get("SKLEARN_BENCH", ROOT / "target/release/sklearn-bench")
    calendar, summary, pairs = root / "calendar.json", root / "summary.json", root / "pairs.jsonl"
    subprocess.run([binary, "streams", "calendar", *paths, "--output", calendar],
                   check=True, timeout=60)
    subprocess.run([sys.executable, ROOT / "benchmarks/replication.py", *paths,
                    "--calendar", calendar, "--evaluation", "--check-sgd",
                    "--output", summary, "--pairs", pairs], check=True, timeout=90)
    check(paths, calendar, summary, pairs)
    return json.loads(summary.read_bytes())["feeds"]["weather"], pairs.read_bytes()


class CoverageControl(unittest.TestCase):
    def test_failed_attempt_and_missed_slot_leave_predictions_identical(self):
        # Indices start at zero. The last attempted poll on January 2
        # failed: removing it cannot remove a reading or change a label.
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            full, pairs = replay(Path(a), {14, 15, 28})
            short, fewer = replay(Path(b), {14, 15, 16, 28})
        self.assertEqual(pairs, fewer)
        self.assertEqual(pairs.count(b"\n"), 29 * (14 + 12))
        self.assertEqual(full["accepted"], 29 * 17)
        self.assertEqual(short["accepted"], full["accepted"])
        self.assertEqual(short["missing"]["network"], full["missing"]["network"] - 1)
        self.assertEqual(short["missing"]["missed"], full["missing"]["missed"] + 1)
        self.assertEqual((full["full_window"], full["complete_days"]), (True, 12))
        self.assertEqual((short["full_window"], short["complete_days"]), (False, 11))
        date, follow_up = "2027-01-02", "2027-01-14"
        for h in ("3", "5"):
            before, after = full["horizons"][h], short["horizons"][h]
            n = 17 - int(h)
            self.assertEqual(before["issues_all_periods"], after["issues_all_periods"])
            self.assertEqual(before["issues_all_periods"]["warmup"], n)
            self.assertEqual(before["issues_all_periods"]["scored"], 28 * n)
            self.assertEqual(before["sgd_reference"]["answered"], 29 * n)
            a, b = before["daily"][date], after["daily"][date]
            self.assertEqual((a["planned"], a["polls"], a["n"], a["complete"]), (480, 384, n, True))
            self.assertEqual((b["planned"], b["polls"], b["n"], b["complete"]), (480, 383, n, False))
            self.assertEqual(a["mae"], b["mae"])
            self.assertEqual(a["scored_clocks_sha256"], b["scored_clocks_sha256"])
            self.assertEqual(before["transitions"]["n"], 14 * (n - 1))
            self.assertAlmostEqual(before["descriptive"]["mae"]["last"], 0.3)
            self.assertEqual(before["seasonal_intersection"]["n"], 14 * n)
            self.assertEqual(before["seasonal_intersection"]["mae"]["seasonal"], 0.)
            self.assertEqual(len(before["daily"]), 14)
            self.assertEqual(before["outside_evaluation"][follow_up]["n"], n)
            self.assertEqual(set(before["block_intervals"]), {"1", "2", "4"})
            self.assertTrue(all(hi < -0.02 for _, hi in before["block_intervals"].values()))
            self.assertTrue(before["improvement"])
            self.assertEqual(len(after["daily"]), 21)
            self.assertEqual(after["daily"][follow_up]["n"], n)
            self.assertFalse(after["daily"][follow_up]["complete"])
            self.assertLess(after["complete_day_mean_delta"], -0.02)
            self.assertEqual(after["block_intervals"], {})
            self.assertFalse(after["improvement"])


if __name__ == "__main__":
    unittest.main()
