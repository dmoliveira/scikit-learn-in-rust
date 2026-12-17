"""Offline regression checks for the delayed evaluation protocol."""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
from statistics import quantiles
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from check_replication import block_intervals, check as check_answers
from replication import (DAY, PLAN, ROOT, START, Delayed, Reading, captures, check_calendar, check_sgd,
                         day, evaluate, intervals, primary_delta, replay, summarize)


class ReplicationTests(unittest.TestCase):
    def test_reproduce_all_eligible_scores_including_subgroups(self):
        self.check_pilot("capture", 12, "replay-72d8c14.json")
        self.check_pilot("pilot-2026-12-16", 6)
        self.check_pilot("pilot-2026-12-16-long", 6)

    def test_december_16_recordings_overlap_and_cannot_form_one_series(self):
        root = ROOT / "docs/streams"
        small, large = root / "pilot-2026-12-16", root / "pilot-2026-12-16-long"
        before, _, _, first = captures([root / "capture"])
        short, _, _, second = captures([small])
        long, _, _, third = captures([large])
        self.assertLess(first[0]["end_ms"], third[0]["start_ms"])
        self.assertLess(third[0]["start_ms"], second[0]["start_ms"])
        self.assertLess(second[0]["end_ms"], third[0]["end_ms"])
        self.assertLess(third[0]["end_ms"], START)
        for feed, shared in (("weather", 23), ("traffic", 91), ("bikes", 0)):
            self.assertLess(before[feed][-1].measured, long[feed][0].measured)
            a = {r.measured: r.value for r in short[feed]}
            b = {r.measured: r.value for r in long[feed]}
            common = a.keys() & b.keys()
            self.assertEqual(len(common), shared)
            self.assertTrue(all(a[t] == b[t] for t in common))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            captures([large, small])

    def check_pilot(self, name, cells, filename="replay.json"):
        path = ROOT / "docs/streams" / name
        saved = json.loads((path / filename).read_bytes())
        args = SimpleNamespace(captures=[path], calendar=path / "calendar.json",
                               check_sgd=True, evaluation=False)
        log = BytesIO()
        replayed = evaluate(args, log)
        count = sum(s["sgd_reference"]["answered"] for f in saved["feeds"].values()
                    for s in f["horizons"].values())
        self.assertEqual(log.getvalue().count(b"\n"), count)
        self.assertEqual(replayed["pair_log"], {"answered": count, "sha256": sha256(log.getvalue()).hexdigest()})
        with tempfile.TemporaryDirectory() as tmp:
            summary, pairs = Path(tmp) / "scores.json", Path(tmp) / "pairs.jsonl"
            summary.write_text(json.dumps(replayed))
            pairs.write_bytes(log.getvalue())
            check_answers([path], args.calendar, summary, pairs)
        for key in ("mode", "protocol_sha256", "transition_rule", "captures", "calendar", "reference_version"):
            self.assertEqual(replayed[key], saved[key])
        self.assertEqual(replayed["mode"], "pilot")
        self.assertEqual(replayed["calendar"]["checked_days_by_feed_horizon"], cells)
        for feed, run in replayed["feeds"].items():
            archived = saved["feeds"][feed]
            self.assertEqual(run["missing"], archived["missing"])
            self.assertEqual(run["accepted"], archived["accepted"])
            self.assertFalse(run["full_window"])
            for horizon, scores in run["horizons"].items():
                expected = archived["horizons"][str(horizon)]
                self.assertFalse(scores["improvement"])
                self.assertFalse(scores["block_intervals"])
                self.assertEqual(scores["issues_all_periods"], expected["issues_all_periods"])
                self.assertEqual(scores["sgd_reference"]["answered"], expected["sgd_reference"]["answered"])
                self.assertEqual(scores["daily"].keys(), expected["daily"].keys())
                for date, daily in scores["daily"].items():
                    for field in ("planned", "polls", "missed", "outside_recordings", "complete",
                                  "scored_clocks_sha256", "scored_received_later_day"):
                        self.assertEqual(daily[field], expected["daily"][date][field])
                subsets = ("descriptive", "steady", "transitions", "seasonal_intersection")
                checks = [(scores[k], expected[k]) for k in subsets]
                checks.extend((daily, expected["daily"][date]) for date, daily in scores["daily"].items())
                for observed, want in checks:
                    self.assertEqual(observed["n"], want["n"])
                    if want["n"]:
                        for metric in ("mae", "paired_minus_last"):
                            self.assertEqual(observed[metric].keys(), want[metric].keys())
                            for method, value in observed[metric].items():
                                self.assertAlmostEqual(value, want[metric][method], delta=1e-9)

    def test_matching_clocks_and_hashes_do_not_prove_forecasts(self):
        path = ROOT / "docs/streams/pilot-2026-12-16"
        args = SimpleNamespace(captures=[path], calendar=path / "calendar.json",
                               check_sgd=False, evaluation=False)
        log = BytesIO()
        report = evaluate(args, log)
        with tempfile.TemporaryDirectory() as tmp:
            summary, pairs = Path(tmp) / "scores.json", Path(tmp) / "pairs.jsonl"
            pairs.write_bytes(log.getvalue())
            altered = json.loads(json.dumps(report))
            daily = altered["feeds"]["traffic"]["horizons"]["5"]["daily"]["2026-12-16"]
            for key in ("mae", "paired_minus_last"):
                daily[key]["residual"] += 1.
            summary.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "traffic/5 .* residual MAE"):
                check_answers([path], args.calendar, summary, pairs)

            # Moving an attempted poll to the missed column in both files
            # still disagrees with the recording, even with a fresh digest.
            calendar = Path(tmp) / "calendar.json"
            audit = json.loads(args.calendar.read_bytes())
            day = "2026-12-16"
            counts = audit["feeds"]["weather"]["days"][day]
            counts["attempted"] -= 1
            counts["skipped"] += 1
            calendar.write_text(json.dumps(audit))
            altered = json.loads(json.dumps(report))
            altered["calendar"]["sha256"] = sha256(calendar.read_bytes()).hexdigest()
            altered["feeds"]["weather"]["missing"]["missed"] += 1
            for horizon in altered["feeds"]["weather"]["horizons"].values():
                horizon["daily"][day]["polls"] -= 1
                horizon["daily"][day]["missed"] += 1
            summary.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "weather 2026-12-16 attempted"):
                check_answers([path], calendar, summary, pairs)

            # Even an unscored prediction must agree independently. Change
            # one ULP, its loss and the digest, leaving every score intact.
            first, rest = log.getvalue().split(b"\n", 1)
            pair = json.loads(first)
            self.assertFalse(pair["ready"])
            changed = math.nextafter(pair["prediction"]["residual"], math.inf)
            pair["prediction"]["residual"] = changed
            pair["absolute_error"]["residual"] = abs(changed - pair["value"])
            payload = json.dumps(pair).encode() + b"\n" + rest
            pairs.write_bytes(payload)
            report["pair_log"]["sha256"] = sha256(payload).hexdigest()
            summary.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "weather/3 .* prediction residual"):
                check_answers([path], args.calendar, summary, pairs)

            duplicate = b'{"issued_ms": 0, ' + log.getvalue()[1:]
            pairs.write_bytes(duplicate)
            report["pair_log"]["sha256"] = sha256(duplicate).hexdigest()
            summary.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                check_answers([path], args.calendar, summary, pairs)

    def test_decimal_comparison_changes_only_the_weather_subgroups(self):
        path = ROOT / "docs/streams/capture"
        original = json.loads((path / "replay.json").read_bytes())
        corrected = json.loads((path / "replay-72d8c14.json").read_bytes())
        for feed, run in corrected["feeds"].items():
            for h, scores in run["horizons"].items():
                previous = original["feeds"][feed]["horizons"][h]
                changed = {k for k, v in scores.items() if v != previous[k] and k != "replay_ns_p50_p99"}
                self.assertEqual(changed, {"steady", "transitions"} if feed == "weather" else set())
                if feed == "weather":
                    self.assertEqual(scores["transitions"]["n"], previous["transitions"]["n"] + 1)

    def test_recorded_primary_counts_and_errors(self):
        path = ROOT / "docs/streams/capture"
        rows, polls, missing, manifests = captures([path])
        for expected in json.loads((path / "report.json").read_text()):
            feed = expected["feed"]
            self.assertEqual(missing[feed]["missed"], expected["skipped"])
            runs = {h: replay(feed, h, rows[feed]) for h in PLAN["feeds"][feed]["horizons"]}
            result = summarize(feed, runs, polls, manifests, True)
            self.assertFalse(result["full_window"])
            primary = result["horizons"][expected["horizon_readings"]]
            self.assertEqual(primary["issues_all_periods"]["checked_online"], expected["accepted"])
            self.assertFalse(primary["improvement"])
            self.assertFalse(primary["block_intervals"])
            self.assertEqual(primary["descriptive"]["n"], expected["scored"])
            for method, source in [("last", "persistence"), ("residual", "online")]:
                self.assertAlmostEqual(primary["descriptive"]["mae"][method],
                                       expected["errors"][source]["mae"], places=11)
            if feed == "weather":
                for h, expected_cross in ((3, 3), (5, 5)):
                    daily = result["horizons"][h]["daily"]["2026-12-14"]
                    self.assertEqual(daily["scored_received_later_day"], expected_cross)

    def test_transition_at_three_tenths_depends_on_recorded_levels_not_binary_rounding(self):
        # The first pair rounds down and the second rounds up in binary64.
        # A real value just below the boundary must not be rounded up.
        values = [15.3, 15.6, 15.9, 15.6, 15.3, 15.599999999999998, 16., 16., 16.]
        rows = [Reading(i*360000, i*360000 + 1, i*360000 + 2, x) for i, x in enumerate(values)]
        pairs, _, _ = replay("weather", 3, rows)
        self.assertEqual([p["transition"] for p in pairs], [False, True, True, True, True, False])
        self.assertEqual(pairs[1]["features"][1], 15.6-15.3)

        # On the original thermometer's one-decimal grid use integer ticks
        # as the oracle for both horizons, including the warm-up questions.
        readings = captures([ROOT / "docs/streams/capture"])[0]["weather"]
        expected = {readings[0].issued: False}
        for before, after in zip(readings, readings[1:]):
            expected[after.issued] = (after.measured - before.measured == 360000 and
                                      abs(round(10 * after.value) - round(10 * before.value)) >= 3)
        for horizon in (3, 5):
            pairs, _, _ = replay("weather", horizon, readings)
            self.assertEqual([p["transition"] for p in pairs], [expected[p["issued_ms"]] for p in pairs])

    def test_matching_count_and_loss_do_not_prove_matching_questions(self):
        daily = dict(planned=20, polls=20, n=2, complete=False, scored_received_later_day=0,
                     scored_clocks_sha256="a"*64, mae={"last": .5})
        window = [dict(start_ms=START, minutes=20, end_ms=START + 1190000)]
        report = dict(captures=window, feeds={"bikes": dict(
            accepted=20, unit="bikes", missing={"missed": 0},
            horizons={1: {"daily": {day(START): daily}, "outside_evaluation": {},
                          "issues_all_periods": dict(scored=2, pending=1, warmup=12, discarded=5)}})})
        other = dict(scored=2, issued=20, persistence_mae=.5, scored_received_later_day=0,
                     scored_clocks_sha256="a"*64, discarded_at_gap=5, pending=1,
                     nonpositive_lead=0, warmup=12)
        rust = dict(captures=window, warmup_answers=12, minimum_scored_per_horizon=12,
                    minimum_poll_fraction=.8, feeds={"bikes": {"unit": "bikes", "days": {
            day(START): dict(planned=20, attempted=20, accepted=20, repeated_at_join=0, rejected=0,
                             skipped=0, meets_daily_minima=False, by_issue_horizon={"1": other})
        }}})
        self.assertEqual(check_calendar(report, rust), 1)
        other.update(discarded_at_gap=4, nonpositive_lead=1)
        with self.assertRaisesRegex(ValueError, "discarded_at_gap"):
            check_calendar(report, rust)
        other.update(discarded_at_gap=5, nonpositive_lead=0, scored_clocks_sha256="b"*64)
        with self.assertRaisesRegex(ValueError, "bikes horizon 1 on"):
            check_calendar(report, rust)

    def test_even_an_unanswered_forecast_must_match_the_recorder(self):
        unscored = [Reading(0, 10, 10, 123., recorded_online=123.01)]
        with self.assertRaisesRegex(ValueError, "differs from recorder for bikes at 10"):
            replay("bikes", 1, unscored)

    def test_out_of_order_labels_across_restart_match_river(self):
        def experiment(restart):
            model = Delayed()
            for t in (10, 20):
                model.issue(Reading(t, t, t, t), [0.1, 0.2], t, None, False)
            pairs = [model.answer(20, Reading(30, 31, 31, 23.))]
            if restart:
                model = pickle.loads(pickle.dumps(model))
            model.issue(Reading(32, 33, 34, 17.), [-0.3, 0.1], 18., None, True)
            pairs.append(model.answer(10, Reading(15, 40, 40, 14.)))
            pairs.append(model.answer(34, Reading(42, 50, 50, 24.)))
            model.check_order(pairs)
            return pairs, model.residual.predict([[0.1, 0.2]]).item()

        uninterrupted = experiment(False)
        self.assertEqual(uninterrupted, experiment(True))
        self.assertEqual([p["issued_ms"] for p in uninterrupted[0]], [20, 10, 34])
        self.assertAlmostEqual(uninterrupted[0][1]["prediction"]["residual"], 10.)
        self.assertAlmostEqual(uninterrupted[0][2]["prediction"]["residual"], 17.1485)
        pairs = uninterrupted[0]
        self.assertEqual(check_sgd(pairs)["answered"], 3)
        pairs[-1]["prediction"]["level"] += .1
        with self.assertRaisesRegex(ValueError, "level prediction differs from scikit-learn"):
            check_sgd(pairs)

    def test_stale_target_and_outage_never_train(self):
        rows = [Reading(0, 12, 12, 8.), Reading(10, 15, 15, 9.),
                Reading(181000, 181100, 181120, 100.)]
        pairs, counts, _ = replay("bikes", 1, rows)
        self.assertFalse(pairs)
        self.assertEqual((counts["nonpositive_lead"], counts["discarded"], counts["pending"]), (1, 1, 1))

    def test_seasonal_intersection_uses_only_past(self):
        rows = [Reading(t, t, t, float(i)) for i, t in
                enumerate([0, 60000, DAY, DAY + 60000])]
        pairs, _, _ = replay("traffic", 1, rows)
        self.assertIsNone(pairs[0]["prediction"]["seasonal"])
        self.assertEqual(pairs[1]["prediction"]["seasonal"], 1.)
        self.assertFalse(pairs[1]["transition"])
        np.testing.assert_allclose(pairs[1]["features"], [2. / 6000., 0.])


class ForecastDecisionTests(unittest.TestCase):
    """Test the frozen scoring rule on synthetic losses without importing River."""

    def test_calendar_blocks_and_no_early_win(self):
        self.assertEqual(intervals([-1.] * 11), {})
        self.assertEqual(intervals([-1.] * 12), {"1": [-1., -1.], "2": [-1., -1.], "4": [-1., -1.]})
        feed = "bikes"
        start = START + PLAN["development_days"] * DAY
        polls = Counter({(feed, day(START + i * DAY)): 1440 for i in range(36)})
        pairs = [dict(issued_ms=start + i * DAY + j, target_ms=start + i * DAY + j + 1,
                      available_ms=start + i * DAY + j + 2, ready=True,
                      prediction={"seasonal": None}, transition=False,
                      absolute_error={"last": 1., "residual": 0., "level": 0., "ewma": 0.})
                 for i in range(-14, 22) for j in range(12)]
        runs = {h: (pairs, {}, []) for h in (1, 5)}
        window = [dict(start_ms=START + i * DAY, end_ms=START + (i+1) * DAY - 59000,
                       minutes=1440) for i in range(36)]
        result = summarize(feed, runs, polls, window[:28], False)
        self.assertFalse(result["horizons"][1]["improvement"])
        result = summarize(feed, runs, polls, window[:29], False)
        self.assertTrue(result["horizons"][1]["improvement"])
        self.assertEqual(result["horizons"][1]["descriptive"]["n"], 14 * 12)
        self.assertTrue(all(row["complete"] for row in result["development"].values()))
        # Evaluation has two good weeks, but the development history has a hole.
        missing = polls.copy()
        del missing[feed, day(START + DAY)]
        result = summarize(feed, runs, missing, window[:1] + window[2:29], False)
        self.assertEqual(result["development"][day(START + DAY)]["outside_recordings"], 1440)
        self.assertFalse(result["horizons"][1]["improvement"])
        # The recorder woke up one day late; wall time alone cannot finish follow-up.
        late = window[:27] + [dict(window[27], end_ms=window[28]["end_ms"])]
        self.assertFalse(summarize(feed, runs, polls, late, False)["full_window"])
        for i in range(3):
            polls[feed, day(start + i * DAY)] = 0
        self.assertFalse(summarize(feed, runs, polls, window[:29], False)["horizons"][1]["improvement"])
        result = summarize(feed, runs, polls, window, False)
        self.assertEqual((len(result["horizons"][1]["daily"]), result["complete_days"]), (21, 18))
        self.assertTrue(result["horizons"][1]["improvement"])

    def decision(self, feed, saved_by_day):
        """Full polling schedule; vary only the paired losses by issue day."""
        window = [dict(start_ms=START + i*DAY, end_ms=START + (i+1)*DAY - 59000,
                       minutes=1440) for i in range(29)]
        cfg = PLAN["feeds"][feed]
        polls = Counter({(feed, day(w["start_ms"])): 1440 // cfg["poll_minutes"] for w in window})
        pairs = []
        for w, gains in zip(window[14:28], saved_by_day, strict=True):
            for j, gain in enumerate(gains):
                t = w["start_ms"] + 360000*j
                pairs.append(dict(issued_ms=t, target_ms=t+1, available_ms=t+2,
                                  ready=True, transition=False, prediction={"seasonal": None},
                                  absolute_error=dict(last=gain, residual=0., level=0., ewma=0.)))
        runs = {h: (pairs, {}, []) for h in cfg["horizons"]}
        return summarize(feed, runs, polls, window, False)["horizons"]

    def test_meeting_the_practical_threshold_is_not_beating_it(self):
        # One fewer bike of absolute error in 20 questions is exactly the
        # cutoff. Repeating the same gain for 14 days cannot improve it.
        for feed, count, saved in (("bikes", 20, 1.), ("weather", 50, 1.), ("traffic", 20, 40.)):
            for gain, win in ((saved, False), (math.nextafter(saved, 0.), False),
                              (math.nextafter(saved, math.inf), True)):
                with self.subTest(feed=feed, gain=gain):
                    daily = [[gain] + [0.] * (count-1)] * 14
                    for row in self.decision(feed, daily).values():
                        self.assertEqual(row["improvement"], win)
                        self.assertEqual(row["complete_day_mean_delta"], -gain/count)
                        self.assertEqual(row["block_intervals"],
                                         {str(k): [-gain/count]*2 for k in (1, 2, 4)})

    def test_small_paired_loss_survives_cancellation(self):
        # A small residual loss is lost if it is first subtracted from
        # 1,000 in binary64. Averaging those differences accurately is too late.
        small = 2.**-46
        pairs = [dict(absolute_error=dict(last=1000., residual=small)),
                 dict(absolute_error=dict(last=0., residual=1000.))]
        self.assertEqual(primary_delta(pairs), small/2)
        self.assertEqual(primary_delta(pairs[::-1]), small/2)

    def test_one_block_length_can_veto_a_win(self):
        # Six good days together, then eight just at the threshold. With
        # four-day blocks a resample can often miss all six good days.
        daily = [[1.] * 13 + [0.] * 87] * 6 + [[1.] + [0.] * 19] * 8
        row = self.decision("bikes", daily)[1]
        self.assertEqual(row["complete_day_mean_delta"], -59/700)
        self.assertEqual(row["descriptive"]["paired_minus_last"]["residual"], -86/760)
        bounds = row["block_intervals"]
        self.assertEqual([bounds[str(k)][1] for k in (1, 2, 4)], [-43/700, -39/700, -1/20])
        self.assertFalse(row["improvement"])

    def test_calendar_gaps_and_truncated_blocks_match_decimal_percentiles(self):
        # Independent scalar replay of the same PCG64 draws. Keep the
        # calendar holes until AFTER slicing the final draw to 21 dates.
        holes = {2, 4, 8, 11, 12, 15, 16, 17}
        days = [np.nan if i in holes else (-1)**i * Fraction(i*i+17, 100+i) for i in range(21)]
        expected = {}
        rng = np.random.Generator(np.random.PCG64(42))
        with localcontext() as ctx:
            ctx.prec = 80
            values = [None if i in holes else Decimal(x.numerator)/x.denominator
                      for i, x in enumerate(days)]
            for block in (1, 2, 4):
                windows = [values[j:j+block] for j in range(22-block)]
                draws = iter(rng.choice(len(windows), 2000*math.ceil(21/block)))
                means = []
                for _ in range(2000):
                    sample = []
                    while len(sample) < 21:
                        sample.extend(windows[next(draws)])
                    scored = [x for x in sample[:21] if x is not None]
                    if scored:
                        means.append(sum(scored)/len(scored))
                cuts = quantiles(means, n=40, method="inclusive")
                expected[str(block)] = [float(cuts[0]), float(cuts[-1])]
        self.assertEqual(intervals(days), expected)
        self.assertEqual(block_intervals([None if i in holes else v for i, v in enumerate(days)]), expected)
        self.assertNotEqual(intervals([x for i, x in enumerate(days) if i not in holes]), expected)

    def test_whole_missing_day_differs_from_skipped_polls_inside_a_capture(self):
        window = [dict(start_ms=t, end_ms=t + 120000, minutes=3) for t in (START, START + 2*DAY)]
        polls = Counter({("traffic", day(t["start_ms"])): 2 for t in window})
        result = summarize("traffic", {1: ([], {}, [])}, polls, window, True)
        daily = list(result["horizons"][1]["daily"].values())
        self.assertEqual([(d["outside_recordings"], d["missed"]) for d in daily],
                         [(1437, 1), (1440, 0), (1437, 1)])


if __name__ == "__main__":
    unittest.main()
