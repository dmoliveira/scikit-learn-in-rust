"""Validate a BenchAtlas prefix and append only missing cases to a new file.

The caller supplies independently prepared host metadata, Rust worker
identities and the ordered frozen selection. Historical v7 prefixes remain
available to validate_prefix; the writer requires an opt-in resume plan
recorded by the same runner. No input file is ever repaired or overwritten.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from re import fullmatch

from atlas.builds import check_builds
from benchatlas_report import validate_quality, validate_trial


ENGINES = ("rust", "baseline", "sklearn")
CASE_FIELDS = ("name", "model", "tag", "seed", "shape", "nnz", "metric",
               "sha256", "truth_sha256", "target_shape", "naive", "estimator",
               "options", "sklearn_options", "ridge_reference")
HOST_FIELDS = ("benchmark_version", "cpu", "host", "threads", "seed",
               "cpu_timer", "cpu_resolution_s", "python", "numpy", "scipy",
               "pandas", "pyarrow", "psutil", "sklearn", "rounds", "repeats",
               "check_ridge", "profile_csr", "screen_sha256",
               "baseline_revision", "candidate_revision", "runner_sha256")


@dataclass
class ValidatedPrefix:
    data: bytes
    completed: tuple
    remaining: tuple
    builds: dict
    rng: random.Random


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def nonfinite(token):
    raise ValueError(f"non-finite JSON value: {token}")


def records(data):
    """Require newline-terminated JSON objects, including the final row."""
    if not data or not data.endswith(b"\n"):
        raise ValueError("missing or truncated JSONL line")
    result = []
    for line in data.splitlines():
        value = json.loads(line, object_pairs_hook=unique_object,
                           parse_constant=nonfinite)
        if not isinstance(value, dict):
            raise ValueError("expected JSONL objects")
        result.append(value)
    return result


def key(row):
    return row["name"], row["model"], row["tag"]


def same(left, right):
    # Do not let Python's bool/int equality conceal changed JSON settings.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False)


def recorded_orders(rounds, rng):
    """Mirror workload_curve.engine_orders without importing NumPy/BLAS."""
    current = list(ENGINES)
    for index in range(rounds):
        if rounds >= 4 and index % 2:
            yield current[::-1]
        else:
            rng.shuffle(current)
            yield current.copy()



def validate_diagnostics(row, trial, reference_trial):
    """Check the fitted diagnostics and warnings required by final replay."""
    case = key(row)
    estimator = row["estimator"]
    required = {"warnings"}
    fields = ("warnings", "iterations", "inertia", "centers_sha256")
    if estimator in ("LogisticRegression", "QuantileRegressor", "KMeans"):
        required.add("iterations")
    if estimator == "KMeans":
        required.update(("inertia", "centers_sha256"))

    for engine in ENGINES:
        run, original = trial[engine], reference_trial[engine]
        # Every recorded worker supplies warnings. Models that expose
        # fitted diagnostics must supply them even when both Rust builds
        # would otherwise appear to agree by having missing values.
        for field in sorted(required):
            if field not in run or field not in original:
                raise ValueError(f"{case}: missing {engine} {field}")
        if not isinstance(run["warnings"], list) or not all(
                isinstance(w, str) for w in run["warnings"]):
            raise ValueError(f"{case}: invalid {engine} warnings")
        if "iterations" in required and (
                type(run["iterations"]) is not int or run["iterations"] < 0):
            raise ValueError(f"{case}: invalid {engine} iterations")
        if estimator == "KMeans":
            if (type(run["inertia"]) not in (int, float) or not isfinite(run["inertia"])
                    or run["inertia"] < 0):
                raise ValueError(f"{case}: invalid {engine} inertia")
            digest = run["centers_sha256"]
            if not isinstance(digest, str) or not fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{case}: invalid {engine} centers_sha256")
        # Final replay compares frozen controls, and the candidate's
        # warnings, without requiring candidate diagnostics to equal the
        # previous candidate. Do not conflate absent fields with null.
        for field in fields if engine != "rust" else ("warnings",):
            if ((field in run) != (field in original)
                    or (field in run and not same(run[field], original[field]))):
                raise ValueError(f"{case}: changed {engine} {field}")

    if estimator == "KMeans" and any(
            not same(trial["baseline"][field], trial["rust"][field])
            for field in ("iterations", "inertia", "centers_sha256")):
        raise ValueError(f"{case}: changed Lloyd fit")


def validate_prefix(data, screen, expected_host, selection, expected_builds, *, benchmark_version=7):
    """Validate a prefix, returning its original bytes and next RNG state.

    selection is the *planned* ordered sequence of (name, model, tag) keys.
    expected_builds maps both Rust engine names to their (extension, wrapper)
    digests, checked independently against the installations before resuming.
    This supports v7 three-engine recordings with every case in the frozen
    screen, not the special historical screen extension for Taxi.
    """
    try:
        return _validate_prefix(data, screen, expected_host, selection, expected_builds,
                                benchmark_version)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed prefix or plan: {exc}") from exc


def _validate_prefix(data, screen, expected_host, selection, expected_builds, benchmark_version):
    host, *rows = records(data)
    _, *frozen = records(screen)
    if not all(field in expected_host for field in HOST_FIELDS):
        raise ValueError("incomplete expected host metadata")
    if not same(host, expected_host):
        raise ValueError("changed host, settings or revisions")
    if (host["benchmark_version"] != benchmark_version
            or host["threads"] != 1 or host["seed"] != 42):
        raise ValueError(f"expected the v{benchmark_version} single-thread seeded recorder")
    if host["cpu_timer"] != "process_time_ns" or not (
            isfinite(host["cpu_resolution_s"]) and 0 < host["cpu_resolution_s"] < 1):
        raise ValueError("expected process CPU clock and resolution")
    if host["screen_sha256"] != sha256(screen).hexdigest():
        raise ValueError("frozen screen digest differs")
    for field in ("runner_sha256", "screen_sha256"):
        if not isinstance(host[field], str) or not fullmatch("[0-9a-f]{64}", host[field]):
            raise ValueError(f"invalid {field}")
    for field in ("baseline_revision", "candidate_revision"):
        if not isinstance(host[field], str) or not host[field]:
            raise ValueError(f"missing {field}")
    rounds, repeats = host["rounds"], host["repeats"]
    if (type(rounds) is not int or type(repeats) is not int or repeats < 1
            or (rounds != 1 and (rounds < 4 or rounds % 2))):
        raise ValueError("invalid rounds or repeats")
    cases = {key(row): row for row in frozen}
    if not cases or len(cases) != len(frozen):
        raise ValueError("expected unique frozen cases")
    selection = tuple(selection)
    if (not selection or len(selection) != len(set(selection))
            or any(case not in cases for case in selection)):
        raise ValueError("expected a unique frozen case selection")
    if len(rows) > len(selection):
        raise ValueError("recording exceeds planned selection")
    if set(expected_builds) != {"rust", "baseline"}:
        raise ValueError("both expected Rust builds are required")
    builds = {engine: tuple(identity) for engine, identity in expected_builds.items()}
    # Check both pairs even for a header-only prefix.
    check_builds({engine: dict(zip(("extension_sha256", "wrapper_sha256"), identity,
                                   strict=True))
                  for engine, identity in builds.items()}, builds, host.get("wrappers_only", False))
    rng = random.Random(host["seed"])
    for index, row in enumerate(rows):
        case = key(row)
        if case != selection[index]:
            raise ValueError(f"case {index + 1}: not an exact prefix of the selection")
        validate_recorded_case(row, cases[case], host, builds, rng)
    return ValidatedPrefix(data, selection[:len(rows)], selection[len(rows):], builds, rng)



def validate_case_metadata(row, reference):
    """Check current prepared inputs, options and provenance without fitting."""
    case = key(row)
    for field in CASE_FIELDS:
        if not same(row[field], reference[field]):
            raise ValueError(f"{case}: changed {field}")
    source, original = row["source"], reference["source"]
    for field in ("revision", "hashes", "split"):
        if field not in source or field not in original or not same(source[field], original[field]):
            raise ValueError(f"{case}: changed dataset {field}")
    # Other preparation controls must also agree, except separately
    # measured shared PCA elapsed time (the report's replay rule).
    if not same({k: v for k, v in source.items() if k != "shared_pca_ms"},
                {k: v for k, v in original.items() if k != "shared_pca_ms"}):
        raise ValueError(f"{case}: changed dataset provenance")



def validate_recorded_case(row, reference, host, builds, rng):
    """Validate one complete row and advance the supplied seeded RNG."""
    case = key(row)
    rounds, repeats = host["rounds"], host["repeats"]
    validate_case_metadata(row, reference)
    validate_quality(row, host, case)
    for engine in ("baseline", "sklearn"):
        if not same(row["quality"][engine], reference["quality"][engine]):
            raise ValueError(f"{case}: changed {engine} control results")
    if len(row["trials"]) != rounds:
        raise ValueError(f"{case}: incomplete rounds")
    reference_trials = reference["trials"]
    if len(reference_trials) not in (1, rounds):
        raise ValueError(f"{case}: expected one or matching frozen reference rounds")
    for round_index, (trial, order) in enumerate(zip(
            row["trials"], recorded_orders(rounds, rng), strict=True)):
        original_trial = reference_trials[0 if len(reference_trials) == 1 else round_index]
        if list(trial) != order:
            raise ValueError(f"{case}: changed seeded engine order")
        validate_trial(trial, repeats, cpu=True, online=row["model"] == "online")
        check_builds(trial, builds, host.get("wrappers_only", False))
        validate_diagnostics(row, trial, original_trial)
        if row["estimator"] == "LogisticRegression":
            first = row["trials"][0]
            if (trial["baseline"]["iterations"] != trial["rust"]["iterations"]
                    or any(trial[e]["iterations"] != first[e]["iterations"] for e in ENGINES)):
                raise ValueError(f"{case}: changed logistic iterations")



def json_line(value):
    return json.dumps(value, allow_nan=False).encode("utf-8") + b"\n"


def record_resumable(destination, screen, host, selection, expected_builds, measure,
                     *, resume_from=None, benchmark_version=7, on_record=None):
    """Write a new recording; the callback measures only verified missing keys.

    The plan must have been independently derived by the coordinator. The
    header's exact runner digest and plan are checked against the prefix.
    The destination is opened exclusively *after* validation, so a race
    cannot overwrite either the source or another process's output.
    """
    selection = tuple(selection)
    plan = host.get("resume_plan")
    if (not isinstance(plan, dict)
            or not same(plan.get("selection"), selection)
            or not same(plan.get("builds"), expected_builds)):
        raise ValueError("expected an independently prepared resume plan")
    data = Path(resume_from).read_bytes() if resume_from is not None else json_line(host)
    prefix = validate_prefix(data, screen, host, selection, expected_builds,
                             benchmark_version=benchmark_version)
    _, *frozen = records(screen)
    references = {key(row): row for row in frozen}
    # Validate the frozen baseline identity and required controls for every
    # selected case, even on a header-only prefix, before opening output.
    old_extension, old_wrapper = prefix.builds["baseline"]
    for case in selection:
        reference = references[case]
        reference_trials = reference["trials"]
        if len(reference_trials) not in (1, host["rounds"]):
            raise ValueError(f"{case}: expected one or matching frozen reference rounds")
        for original in reference_trials:
            baseline = original["baseline"]
            if (baseline.get("extension_sha256") != old_extension
                    or (baseline.get("wrapper_sha256") is not None
                        and baseline["wrapper_sha256"] != old_wrapper)):
                raise ValueError(f"{case}: changed historical Rust build")
            validate_diagnostics(reference, original, original)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as report:
        report.write(prefix.data)
        report.flush()
        for case in prefix.remaining:
            # A distinct RNG reproduces the expected order during validation;
            # the measured call itself uses and advances the original RNG.
            check_rng = random.Random()
            check_rng.setstate(prefix.rng.getstate())
            row = measure(case, prefix.rng, prefix.builds)
            if key(row) != case:
                raise ValueError(f"{case}: measured a case outside the planned order")
            validate_recorded_case(row, references[case], host, prefix.builds, check_rng)
            if check_rng.getstate() != prefix.rng.getstate():
                raise ValueError(f"{case}: measured RNG state differs from seeded order")
            report.write(json_line(row))
            report.flush()
            if on_record is not None:
                on_record(row)
    return prefix
