"""Stubbed coordinator wiring; no installed Rust wheel or dataset required."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_benchatlas_resume import BUILDS, ENGINES, encode

AVAILABLE = all(find_spec(module) is not None for module in
                ("numpy", "scipy", "psutil", "threadpoolctl", "sklearn"))
if AVAILABLE:
    import numpy as np
    import benchatlas
    from atlas.case import Case


@unittest.skipUnless(AVAILABLE, "coordinator dependencies are not installed")
class CliTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        baseline = self.root / "baseline"
        (baseline / "sklearn_rust").mkdir(parents=True)
        (baseline / "sklearn_rust/__init__.py").touch()
        self.baseline = baseline
        self.names = ("cancer", "concrete")
        self.local_cases = {
            name: Case(name, "ridge", "rmse", np.ones((3, 2)), np.ones(3),
                       np.ones((1, 2)), np.ones(1),
                       {"revision": "data", "hashes": {"input": "a" * 64}, "split": "fixed"})
            for name in self.names
        }
        settings = SimpleNamespace(tol=1e-7, trees=None, check_ridge=False,
                                   repeats=2, profile_csr=False, check_bytecode=False)
        self.frozen_rows = {}
        for name, case in self.local_cases.items():
            _, row, _, _ = benchatlas.prepare_case(case, settings)
            stats = dict(trials_ms=[2., 4.], median_ms=3., cpu_trials_ms=[1., 3.],
                         cpu_median_ms=2., baseline_mib=10., peak_mib=11., extra_mib=1.)
            trial = {}
            for engine in ENGINES:
                run = dict(fit=stats.copy(), predict=stats.copy(), warnings=[])
                if engine in BUILDS:
                    run["extension_sha256"], run["wrapper_sha256"] = BUILDS[engine]
                trial[engine] = run
            row.update(margin_gap={}, quality={engine: {"score": 1., "sha256": "c" * 64}
                       for engine in ENGINES}, max_output_gap=0., ridge_errors=None, trials=[trial])
            self.frozen_rows[name] = row
        self.screen = self.root / "screen.jsonl"
        self.screen.write_bytes(encode({"benchmark_version": 6}, *self.frozen_rows.values()))
        self.calls = []

    def command(self, output, resume=None, names=None, extra=()):
        argv = ["benchatlas.py", str(self.root), "--datasets", *(names or self.names),
                "--baseline", str(self.baseline), "--three-way", "--verify-screen",
                str(self.screen), "--old-revision", "old", "--new-revision", "new",
                "--rounds", "4", "--repeats", "2", "--output", str(output),
                *(["--resumable"] if resume is None else ["--resume-from", str(resume)]),
                *extra]
        with (patch.object(benchatlas.sys, "argv", argv),
              patch.object(benchatlas, "cases", side_effect=lambda root, name, models:
                           iter([deepcopy(self.local_cases[name])])),
              patch.object(benchatlas, "planned_builds", return_value=BUILDS),
              patch.object(benchatlas, "compare", side_effect=self.measure),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            benchatlas.main()

    def measure(self, case, args, rng, builds, frozen):
        self.assertEqual(builds, BUILDS)
        # Use the real input/options preflight and canonical engine_orders.
        benchatlas.prepare_case(case, args, frozen)
        row = deepcopy(self.frozen_rows[case.name])
        trial = row["trials"][0]
        row["trials"] = []
        for order in benchatlas.engine_orders(ENGINES, args.rounds, rng, True):
            row["trials"].append({engine: deepcopy(trial[engine]) for engine in order})
            self.calls.extend((case.name, engine) for engine in order)
        return row

    def test_actual_cli_parser_and_coordinator_resume(self):
        full = self.root / "full.jsonl"
        self.command(full)
        all_calls = self.calls[:]
        lines = full.read_bytes().splitlines(keepends=True)
        for count in range(len(self.names) + 1):
            self.calls.clear()
            src = self.root / f"prefix-{count}.jsonl"
            data = b"".join(lines[:count + 1])
            src.write_bytes(data)
            dst = self.root / f"resume-{count}.jsonl"
            self.command(dst, resume=src)
            self.assertEqual(src.read_bytes(), data)
            self.assertEqual(dst.read_bytes(), full.read_bytes())
            self.assertEqual(self.calls, all_calls[count * 4 * 3:])

    def test_changed_selection_and_inputs_fail_before_measuring(self):
        full = self.root / "full.jsonl"
        self.command(full)
        self.calls.clear()
        destination = self.root / "new.jsonl"
        with self.assertRaises(ValueError):
            self.command(destination, resume=full, names=self.names[::-1])
        self.assertEqual(self.calls, [])
        self.assertFalse(destination.exists())
        self.local_cases[self.names[-1]].x = np.zeros((3, 2))
        with self.assertRaises(ValueError):
            self.command(destination, resume=full)
        self.assertEqual(self.calls, [])
        self.assertFalse(destination.exists())

    def test_identity_probe_is_not_a_measurement_and_carries_bytecode_flag(self):
        args = SimpleNamespace(check_bytecode=True, baseline=self.baseline, wrappers_only=False)
        responses = [json.dumps(dict(zip(("extension_sha256", "wrapper_sha256"), BUILDS[e])))
                     .encode() for e in ("rust", "baseline")]
        with patch.object(benchatlas.subprocess, "check_output", side_effect=responses) as invoke:
            self.assertEqual(benchatlas.planned_builds(args), BUILDS)
        calls = [call.args[0] for call in invoke.call_args_list]
        self.assertEqual(len(calls), 2)
        self.assertTrue(all("-B" in call and "--identify-worker" in call
                            and "--worker" not in call for call in calls))
        self.assertEqual(calls[-1][-1], str(self.baseline.resolve()))


if __name__ == "__main__":
    unittest.main()
