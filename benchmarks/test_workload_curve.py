"""Negative controls for the checks that admit timings to a workload curve."""
import random
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from workload_curve import (NORMAL_COUNT, check_linear, check_neighbors, engine_orders,
                            match_normal_tail, oracle, prepare, ratio_interval)


class WorkloadControls(unittest.TestCase):
    def test_clock_replay_rejects_changed_order_timer_or_split_replay_memory(self):
        from benchatlas_report import load, validate_trial, verify_replay

        frozen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v6/screen.jsonl"
        host, rows = load([frozen])
        host.update(benchmark_version=7, screen_sha256=sha256(frozen.read_bytes()).hexdigest())
        verify_replay(host, rows, frozen)
        with self.assertRaisesRegex(ValueError, "cpu_resolution_s"):
            verify_replay(dict(host, cpu_resolution_s=host["cpu_resolution_s"] * 2), rows, frozen)
        first = rows[0]["trials"][0]
        rows[0]["trials"][0] = dict(reversed(first.items()))
        with self.assertRaisesRegex(ValueError, "engine order"):
            verify_replay(host, rows, frozen)

        stream = next(r for r in rows if r["model"] == "online")
        trial, = stream["trials"]
        # Both phases are internally consistent but cannot come from a single replay.
        query = trial["rust"]["predict"]
        query["baseline_mib"] += 1
        query["peak_mib"] += 1
        with self.assertRaisesRegex(ValueError, "replay RSS"):
            validate_trial(trial, host["repeats"], cpu=True, online=True)

    def test_recurring_gaps_need_same_phase_variant_and_reference_on_both_clocks(self):
        from benchatlas_report import repeated_gaps

        def case(tag, elapsed, cpu, query=5., baseline=5.):
            def times(wall, work):
                return dict(median_ms=wall, cpu_median_ms=work)
            trial = dict(rust=dict(fit=times(elapsed, cpu), predict=times(query, query)),
                         sklearn=dict(fit=times(5., 5.), predict=times(5., 5.)),
                         baseline=dict(fit=times(baseline, baseline), predict=times(5., 5.)))
            return dict(name="sample", model="linear", estimator="Ridge", tag=tag, trials=[trial])

        stream = dict(name="stream", model="online", tag="", trials=[])
        before = [case("a", 7., 6.), case("b", 8., 8.), case("c", 3., 3., query=9.),
                  case("d", 5., 6., baseline=4.), stream]
        now = [stream, case("d", 8., 7., baseline=8.), case("c", 6., 6.),
               case("b", 6., 5., query=6.), case("a", 9., 8.)]
        report = list(repeated_gaps(now, before))
        self.assertIn("| scikit-learn | Fit | 2 | 3 | 1 |", report)
        self.assertIn("| Old Rust | Fit | 3 | 2 | 1 |", report)
        self.assertIn("| scikit-learn | Response | 1 | 1 | 0 |", report)
        self.assertIn("| scikit-learn | Fit | sample · Ridge a | 2.000 | 1.000 | 4.000 | 3.000 |", report)

    def test_model_reuse_compares_whole_batches_on_both_clocks(self):
        from benchatlas_report import reuse_comparisons, reuse_wins

        def case(tag, fit, response, *, cpu=None, error=1.):
            def engine(train, query, work):
                return dict(fit=dict(median_ms=train, cpu_median_ms=work),
                            predict=dict(median_ms=query, cpu_median_ms=query))
            trial = dict(rust=engine(fit, response, fit if cpu is None else cpu),
                         sklearn=engine(2., 1., 2.), baseline=engine(1., 0.5, 1.))
            quality = {e: dict(score=error if e == "rust" else 1.) for e in trial}
            return dict(name="sample", model="linear", tag=tag, metric="rmse", quality=quality, trials=[trial])

        cheap_fit = case("train", 1., 1.1)
        cheap_query = case("query", 7., .5)
        rows = [cheap_fit, cheap_query, case("worse", .1, .1, error=1.000001),
                case("cpu", .1, .1, cpu=100.), dict(model="online")]
        self.assertEqual(reuse_wins(rows, "sklearn", 1), {("sample", "linear", "train")})
        self.assertEqual(reuse_wins(rows, "sklearn", 10), set())  # Both totals tie at 12.
        self.assertEqual(reuse_wins(rows, "sklearn", 100), {("sample", "linear", "query")})
        self.assertFalse(reuse_wins(rows, "baseline", 100))
        # Same number of qualifying cases in each screen, different variants.
        prior = [case("other", 1., 1.1), cheap_query]
        report = list(reuse_comparisons(rows, prior))
        self.assertIn("| scikit-learn | 1 | 1 | 1 | 0 |", report)
        self.assertIn("| scikit-learn | 100 | 1 | 1 | 1 |", report)
        tie = case("decimal", .25, .025)
        tie["trials"][0]["sklearn"] = case("other", .1, .1)["trials"][0]["rust"]
        self.assertFalse(reuse_wins([tie], "sklearn", 2))

    def test_repeated_phase_increases_can_coexist_with_lower_worker_peaks(self):
        from benchatlas_report import repeated_memory

        def case(tag, start, fit, query, model="linear"):
            def worker(base, a, b):
                return dict(fit=dict(peak_mib=base + a, extra_mib=a),
                            predict=dict(peak_mib=base + b, extra_mib=b))
            trial = dict(rust=worker(start, fit, query), sklearn=worker(20, 2, 2),
                         baseline=worker(10, 5, 5))
            return dict(name="test", model=model, estimator="Ridge", tag=tag, trials=[trial])

        stream = case("shared", 50, 10, 10, "online")
        prior = [case("a", 10, 6, 1), case("b", 10, 5, 2), case("c", 10, 5, 3), stream]
        rows = [stream, case("c", 17, 5, 3), case("a", 10, 4, 1), case("b", 10, 2, 4)]
        report = list(repeated_memory(rows, prior))
        self.assertIn("| scikit-learn | Worker peak | 1 | 1 | 1 | — |", report)
        # c ties on current peak, b switches phases, and only a has two lower peaks.
        self.assertIn("| scikit-learn | Fit increase | 3 | 2 | 2 | 1 |", report)
        self.assertIn("| scikit-learn | Query increase | 1 | 2 | 1 | 0 |", report)
        self.assertIn("| Old Rust | Fit increase | 1 | 0 | 0 | 0 |", report)
        self.assertIn("| scikit-learn | Fit increase | test · Ridge a | 4.000 | 2.000 |", report)

    def test_cpu_trials_exclude_warmup_and_keep_interleaved_work_together(self):
        import csv
        from functools import partial
        from io import StringIO
        from unittest.mock import patch
        from sklearn.naive_bayes import GaussianNB
        from atlas.worker import online
        from benchatlas_report import ENGINES, cpu_comparisons, load, spreadsheet, validate_trial
        from workload_curve import measure

        frozen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v5/screen.jsonl"
        _, rows = load([frozen])
        batch = next(r for r in rows if r["name"] == "santander")
        stream = next(r for r in rows if r["model"] == "online")
        timed = partial(measure, record_cpu=True)
        x = np.arange(12.).reshape(6, 2)
        y = np.arange(6) % 2
        # Three complete replays, but only the last two enter the clock record.
        with patch("time.process_time_ns", side_effect=[0, 4_000_000, 8_000_000, 10_000_000]):
            fit, query, predictions, replay = online(GaussianNB, x[:4], y, x[4:], 2, timed)
        self.assertEqual(predictions.shape, (2,))
        self.assertEqual(replay["cpu_trials_ms"], [4, 2])
        self.assertEqual(replay["cpu_median_ms"], 3)
        for engine in ENGINES:
            stream["trials"][0][engine].update(fit=fit, predict=query, replay=replay)
            for phase in ("fit", "predict"):
                batch["trials"][0][engine][phase].update(cpu_trials_ms=[5, 7], cpu_median_ms=6)
        validate_trial(stream["trials"][0], 2, cpu=True, online=True)
        validate_trial(batch["trials"][0], 2, cpu=True)
        output = StringIO()
        spreadsheet([batch, stream], output, phase_rss=True, cpu=True)
        data = list(csv.DictReader(output.getvalue().splitlines()))
        self.assertEqual(data[0]["fit_cpu_ms"], "6")
        self.assertEqual(data[0]["replay_cpu_ms"], "")
        self.assertEqual(float(data[-1]["replay_cpu_ms"]), 3)
        self.assertEqual(data[-1]["response_cpu_ms"], "")
        # A lower CPU time on a different case cannot corroborate an elapsed win.
        from copy import deepcopy
        other = deepcopy(batch)
        for case, elapsed, cpu in ((batch, 2., 8.), (other, 8., 2.)):
            run = case["trials"][0]
            run["sklearn"]["fit"].update(median_ms=5., cpu_median_ms=5.)
            run["rust"]["fit"].update(median_ms=elapsed, cpu_median_ms=cpu)
        comparison = list(cpu_comparisons([batch, other, stream]))
        self.assertIn("| scikit-learn | Fit | 1 | 1 | 0 |", comparison)
        replay["cpu_median_ms"] = 4
        with self.assertRaisesRegex(ValueError, "replay CPU timing"):
            validate_trial(stream["trials"][0], 2, cpu=True, online=True)
        fit.update(replay)
        with self.assertRaisesRegex(ValueError, "CPU scope"):
            validate_trial(stream["trials"][0], 2, cpu=True, online=True)

    def test_wrapper_cache_must_be_present_and_match_the_source(self):
        import py_compile
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from atlas.builds import wrapper_digest

        with TemporaryDirectory() as folder:
            path = Path(folder, "__init__.py")
            path.write_text("version = 1\n")
            package = SimpleNamespace(__file__=path)
            digest = wrapper_digest(package)
            with self.assertRaisesRegex(ValueError, "checked-hash"):
                wrapper_digest(package, check_bytecode=True)
            py_compile.compile(str(path), doraise=True,
                               invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
            self.assertEqual(wrapper_digest(package, check_bytecode=True), digest)
            path.write_text("version = 2\n")
            with self.assertRaisesRegex(ValueError, "checked-hash"):
                wrapper_digest(package, check_bytecode=True)

    def test_screen_identifies_both_halves_of_each_rust_installation(self):
        from unittest.mock import patch
        from atlas.builds import check_builds

        old = dict(extension_sha256="a" * 64, wrapper_sha256="b" * 64)
        trial = dict(baseline=old, rust=dict(old, extension_sha256="c" * 64))
        builds = {}
        check_builds(trial, builds, False)  # Native-only change, same wrapper.
        with patch.dict(old, wrapper_sha256="d" * 64):
            with self.assertRaisesRegex(ValueError, "mixed baseline builds"):
                check_builds(trial, builds, False)
        for field, bad in (("wrapper", "x" * 64), ("extension", None)):
            with patch.dict(old, {f"{field}_sha256": bad}):
                with self.assertRaisesRegex(ValueError, f"baseline {field} digest"):
                    check_builds(trial, {}, False)
        del old["wrapper_sha256"]
        check_builds(trial, {}, False, legacy=True)
        with self.assertRaisesRegex(ValueError, "baseline wrapper digest"):
            check_builds(trial, {}, False)

    def test_wrapper_study_requires_different_sources_and_the_same_extension(self):
        from unittest.mock import patch
        from atlas.builds import check_builds

        old = dict(extension_sha256="a" * 64, wrapper_sha256="b" * 64)
        new = dict(old, wrapper_sha256="c" * 64)
        trial = dict(rust=new, baseline=old)
        builds = {}
        check_builds(trial, builds, True)
        with self.assertRaisesRegex(ValueError, "distinct Rust builds"):
            check_builds(trial, {}, False)
        for change in (dict(extension_sha256="d" * 64), dict(wrapper_sha256=old["wrapper_sha256"]),
                       dict(wrapper_sha256=None)):
            with self.subTest(change=change), patch.dict(new, change):
                with self.assertRaisesRegex(ValueError, "wrapper"):
                    check_builds(trial, {}, True)
        with patch.dict(new, wrapper_sha256="d" * 64):
            with self.assertRaisesRegex(ValueError, "mixed rust builds"):
                check_builds(trial, builds, True)

    def test_taxi_cannot_bypass_a_frozen_holdout(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import benchatlas
        from atlas.case import Case

        x = np.array([[1.], [2.]])
        case = Case("taxi", "ridge", "mae", x, x.ravel(), x, np.array([4., 3.]), {})
        # Same queries, shape and labels, but the labels are in the wrong order.
        row = dict(name="taxi", model="ridge", metric="mae", tag="", seed=42,
                   shape=[2, 1, 2], nnz=[], source={},
                   sha256=sha256(x.tobytes() * 3).hexdigest(),
                   truth_sha256=sha256(np.array([3., 4.], "<f8")).hexdigest())
        with TemporaryDirectory() as root:
            frozen = Path(root, "frozen.jsonl")
            frozen.write_text('{"benchmark_version": 2}\n' + json.dumps(row) + "\n")
            argv = ["benchatlas", root, "--datasets", "taxi", "--verify-screen", str(frozen),
                    "--output", str(Path(root, "results.jsonl"))]
            with patch("sys.argv", argv), patch.object(benchatlas, "cases", return_value=[case]):
                with self.assertRaisesRegex(ValueError, "inputs or split differ"):
                    benchatlas.main()

    def test_replay_checks_solver_state_and_controls_beyond_predictions(self):
        from unittest.mock import patch
        from benchatlas_report import load, verify_replay

        frozen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v2/screen.jsonl"
        host, rows = load([frozen])
        host["screen_sha256"] = sha256(frozen.read_bytes()).hexdigest()
        taxi = next(r for r in rows if r["name"] == "taxi")
        pca = next(r for r in rows if r["tag"] == "PCA32")
        pca["source"]["shared_pca_ms"] += 1
        verify_replay(host, rows, frozen)
        for field, record, wrong in (
            ("pickup_time_median_mae", taxi["source"], 0.),
            ("truth_sha256", taxi, "0" * 64),
            ("centers_sha256", pca["trials"][0]["sklearn"], "0" * 64),
            ("iterations", pca["trials"][0]["baseline"], -1),
            ("warnings", taxi["trials"][0]["sklearn"], ["iteration limit"]),
        ):
            with self.subTest(field=field), patch.dict(record, {field: wrong}):
                with self.assertRaisesRegex(ValueError, field):
                    verify_replay(host, rows, frozen)
        with self.assertRaisesRegex(ValueError, "missing replay cases"):
            verify_replay(host, [r for r in rows if r is not taxi], frozen)

    def test_v4_rejects_changed_workers_and_bad_margins_even_when_labels_match(self):
        from unittest.mock import patch
        from benchatlas_report import load, validate_quality, verify_replay

        frozen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v3/screen.jsonl"
        host, rows = load([frozen])
        host.update(benchmark_version=4, screen_sha256=sha256(frozen.read_bytes()).hexdigest())
        verify_replay(host, rows, frozen)
        with self.assertRaisesRegex(ValueError, "psutil"):
            verify_replay(dict(host, psutil=None), rows, frozen)
        row = next(r for r in rows if r["estimator"] == "RidgeClassifier")
        trial = row["trials"][0]
        with patch.dict(trial["baseline"], extension_sha256=trial["rust"]["extension_sha256"]):
            with self.assertRaisesRegex(ValueError, "historical Rust extension"):
                verify_replay(host, rows, frozen)
        with patch.dict(trial["rust"], warnings=["iteration limit"]):
            with self.assertRaisesRegex(ValueError, "candidate warnings"):
                verify_replay(host, rows, frozen)
        for gap in ({}, {"baseline": 0., "sklearn": .01}, {"baseline": float("nan"), "sklearn": 0.}):
            with self.subTest(gap=gap), patch.dict(row, margin_gap=gap):
                with self.assertRaisesRegex(ValueError, "margin comparison"):
                    validate_quality(row, host, row["name"])

    def test_phase_memory_uses_paired_increases_and_does_not_split_streams(self):
        import csv
        from io import StringIO
        from benchatlas_report import ENGINES, load, spreadsheet

        frozen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v4/screen.jsonl"
        _, rows = load([frozen])
        batch = next(r for r in rows if r["name"] == "santander")
        stream = next(r for r in rows if r["model"] == "online")
        trial, = batch["trials"]
        # Median increase 10, despite the highest peak being 221 and median start 200.
        batch["trials"] = [
            {e: dict(trial[e], predict=dict(trial[e]["predict"], baseline_mib=start,
                                            peak_mib=start + delta, extra_mib=delta)) for e in ENGINES}
            for start, delta in [(100, 100), (200, 10), (220, 1)]
        ]
        out = StringIO()
        spreadsheet([batch, stream], out, phase_rss=True)
        data = list(csv.DictReader(out.getvalue().splitlines()))
        self.assertEqual(data[0]["query_peak_MiB"], "221")
        self.assertEqual(data[0]["query_extra_MiB"], "10")
        self.assertEqual(data[-1]["rss_scope"], "shared_replay")
        self.assertTrue(data[-1]["peak_MiB"])
        for phase in ("fit", "query"):
            for measure in ("peak", "start", "extra"):
                self.assertEqual(data[-1][f"{phase}_{measure}_MiB"], "")

    def test_joint_counts_do_not_combine_wins_on_different_cases(self):
        from benchatlas_report import joint_counts

        def case(metric, score, fit, response, rss):
            def cost(f, p, peak):
                return dict(fit=dict(median_ms=f, peak_mib=peak),
                            predict=dict(median_ms=p, peak_mib=1))

            return dict(metric=metric, quality=dict(rust=dict(score=score), sklearn=dict(score=0.5)),
                        trials=[dict(rust=cost(fit, response, rss), sklearn=cost(2, 2, 2))])

        rows = [case("accuracy", 0.48, 1, 1, 1), case("mae", 0.51, 1, 1, 1),
                case("accuracy", 0.55, 1, 2, 1), case("mae", 0.48, 3, 1, 1),
                case("mae", 0.49, 1, 1, 2), case("accuracy", 0.4999999, 1, 1, 1)]
        self.assertEqual(joint_counts(rows, "sklearn"), (4, 2, 1))

    def test_repeated_wins_match_cases_by_variant_not_table_position(self):
        from benchatlas_report import load, repeated_wins, verify_replay

        docs = Path(__file__).resolve().parents[1] / "docs/research"
        host, current = load([docs / "benchatlas-v4/screen.jsonl"])
        prior = verify_replay(host, current, docs / "benchatlas-v3/screen.jsonl")
        self.assertIn("| scikit-learn | 25 | 24 | 20 | 5 | 4 |",
                      list(repeated_wins(current, prior[::-1])))

    def test_forest_replay_requires_the_recorded_bytes_even_when_shapes_match(self):
        from forest_gap import housing
        raw = np.arange(108_000, dtype="<f8")
        report = dict(split_sha256=sha256(raw).hexdigest())
        x, y, q, truth = housing(raw.tobytes(), report)
        self.assertEqual((x[-1, -1], y[0], q[0, 0], truth[0]), (79999, 80000, 90000, 106000))
        raw[90000] = np.nextafter(raw[90000], np.inf)
        with self.assertRaisesRegex(ValueError, "recorded split"):
            housing(raw.tobytes(), report)
        with self.assertRaisesRegex(ValueError, "length"):
            housing(raw[:-1].tobytes())
        raw[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            housing(raw.tobytes())

    def test_linux_query_tail_reproduces_the_failed_buffer_before_correction(self):
        draws = np.random.default_rng(42).standard_normal(NORMAL_COUNT)
        match_normal_tail(draws)  # start at the archived values on either host
        n, p, batch = 8192, 12, 4096
        x = draws[:n*p].reshape(n, p)
        q = draws[n*p:(n+batch)*p].reshape(batch, p)
        y = 1.3 * x[:, 0] - x[:, 1] + .5 + draws[(n+batch)*p:(n+batch)*p+n]
        job = "regular", "ridge", x, y, q, None
        offset = n*p + 15678
        draws[offset] = float.fromhex("-0x1.e804779c422abp+1")
        self.assertEqual(prepare(*job)[0]["sha256"],
                         "ae61696ca1d06b61527eda8495d38892c403bcb685740d463e4d62d05d1692c8")
        report = match_normal_tail(draws)
        self.assertEqual([r["offset"] for r in report["corrections"]], [offset])
        self.assertEqual(prepare(*job)[0]["sha256"],
                         "964a20f1d992f8a6ad42a47ce32b9bdada11dcf066d8ae805c549badf941617c")
        draws[offset] = float.fromhex("-0x1.e804779c422acp+1")
        with self.assertRaisesRegex(ValueError, "more than one"):
            match_normal_tail(draws)
        draws[offset] = float.fromhex("-0x1.e804779c422aap+1")
        draws[0] = np.nextafter(draws[0], 0.)
        with self.assertRaisesRegex(ValueError, "outside"):
            match_normal_tail(draws)

    def test_a_correct_solve_cannot_certify_a_wrong_query_order(self):
        # Unit penalty: sum(x*y) / (sum(x*x) + 1) = 2.
        x = np.array([[-1.], [1.]])
        query = np.array([[2.], [3.]])
        model = dict(coef=[2.], intercept=1., predictions=[5., 7.])
        args = x, np.array([-2., 4.]), query, "ridge"
        check_linear(model.copy(), *args)
        with self.assertRaises(AssertionError):
            check_linear(dict(model, predictions=[7., 5.]), *args)
        with self.assertRaises(ValueError):
            check_linear(dict(model, predictions=[float("nan"), 7.]), *args)

    def test_coincident_rows_do_not_make_fractional_ids_valid(self):
        x = np.zeros((5, 1))
        q = x[:1]
        args = x, np.zeros(5, dtype=int), q, np.array([0]), oracle(x, q), True
        graph = [[[i, 0.] for i in range(5)]]
        check_neighbors(dict(graph=graph, predictions=[0]), *args)
        graph[0][1][0] = 1.5
        with self.assertRaisesRegex(ValueError, "neighbor IDs"):
            check_neighbors(dict(graph=graph, predictions=[0]), *args)

    def test_reversals_balance_every_engine_pair_and_stay_together(self):
        engines = ["native", "binding", "sklearn"]
        orders = list(engine_orders(engines, 10, random.Random(42), True))
        for a in engines:
            for b in engines:
                if a != b:
                    self.assertEqual(sum(row.index(a) < row.index(b) for row in orders), 5)
        with self.assertRaises(ValueError):
            list(engine_orders(engines, 9, random.Random(42), True))
        # If position alone changes the ratio, resampling individual rounds
        # creates variable medians while every complete pair has median 1.
        self.assertEqual(ratio_interval([.5, 1.5] * 5, True), [1., 1.])
        self.assertEqual(ratio_interval([.5, 1.5] * 5, False), [.5, 1.5])


if __name__ == "__main__":
    unittest.main()
