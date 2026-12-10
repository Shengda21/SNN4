"""Run the three 48 KiB configurations on the 519 reserved pairs."""

from __future__ import annotations
import os

NUMERICAL_ENV = {
    key: "1"
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    )
}
for key, value in NUMERICAL_ENV.items():
    os.environ[key] = value
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import platform
import time
import numpy as np
from scipy.special import expit
from run_sparse_fine import ROOT, load_case, mean3, compact
import ecg_reset_envelope as old
import ecg_inflated_bound as inflated
import ecg_inflated_uniform as inflated_uniform

TOL = 5e-11
WORKERS = 4
_STATE = {}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    for attempt in range(4):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)


def atomic_compact(path, result, mask, kw):
    temp = path.with_name(path.stem + f".{os.getpid()}.partial.npz")
    compact(temp, result, mask, kw)
    os.replace(temp, path)


def case_key(case):
    return (case["dataset"], str(case["record"]), int(case["seed"]))


def validate_reservation(plan, banks):
    if (
        plan["schema"] != "bound_storage_confirmation_reservation_v1"
        or len(plan["cases"]) != 519
        or len(plan["arms"]) != 3
    ):
        raise ValueError("Only the fixed 519-pair/three-arm confirmation reservation is supported")
    if len({case_key(c) for c in plan["cases"]}) != 519:
        raise ValueError("Duplicate reserved cases")
    expected = {"b48_inflated", "b48_samebank_full64", "b48_inflated_uniform_g64"}
    if {c["id"] for c in plan["arms"]} != expected:
        raise ValueError("Confirmation arm identities changed")
    nominal = {}
    error = {}
    for cfg in plan["arms"]:
        if (
            cfg["bank"] != "legacy_positive_refit"
            or cfg["K"] != 50
            or cfg["G"] != 64
            or cfg["budget"] != 49152
        ):
            raise ValueError("Confirmation nominal bank/group/budget changed")
        fit = banks["nominal_banks"][cfg["bank"]]
        nominal[cfg["bank"]] = fit
        if len(fit["weights"]) != cfg["K"]:
            raise ValueError("Wrong nominal active count")
        if cfg["kind"] == "inflated_uniform":
            if cfg["Q"] != 0:
                raise ValueError("Uniform must not have error history")
            expected_bytes = 5904 + 16 * 64 + (528 + 4 * 64) * 50
        else:
            if cfg["kind"] not in ("inflated", "full_fine") or cfg["Q"] != 14:
                raise ValueError("Confirmation error bank changed")
            error[str(cfg["Q"])] = banks["error_banks"][str(cfg["Q"])]
            if len(error[str(cfg["Q"])]["weights"]) != 14:
                raise ValueError("Wrong error active count")
            expected_bytes = 4864 + 1040 * 50 + 528 * 14
            if cfg["kind"] == "inflated":
                expected_bytes -= 4 * (50 + 14) * 64
                expected_bytes += 24
        if cfg["bytes"] != expected_bytes or (cfg["eligible"] and expected_bytes > cfg["budget"]):
            raise ValueError("Frozen byte ledger/eligibility mismatch")
    return nominal, error


def launch_gate(primary_out, reserved_cases=None):
    primary = json.loads((primary_out / "summary.json").read_text())
    audit = json.loads((primary_out / "independent_check.json").read_text())
    if (
        primary.get("complete") is not True
        or audit.get("passed") is not True
        or audit.get("complete") is not True
        or audit.get("cases_checked") != 27
    ):
        raise ValueError("Launch condition requires a complete independently passed 27-case study")
    cases = primary["plan"]["cases"]
    expected = {case_key(c) for c in cases}
    if len(cases) != 27 or len(expected) != 27:
        raise ValueError("Primary study must contain exactly 27 unique pairs")
    if reserved_cases is not None and expected & {case_key(c) for c in reserved_cases}:
        raise ValueError("Reserved confirmation pairs overlap the new-provider 27-case study")
    totals = {}
    for aid in ("b48_inflated", "b48_inflated_uniform_g64"):
        rows = [r for r in primary["rows"] if r["id"] == aid]
        if len(rows) != 27 or {case_key(r) for r in rows} != expected:
            raise ValueError("Primary gate pair membership mismatch")
        totals[aid] = dict(
            pairs=len(rows),
            scored_frames=sum(r["scored_frames"] for r in rows),
            certified_scored=sum(r["certified_scored"] for r in rows),
        )
        for source in (primary["summary"][aid], audit["aggregates"][aid]):
            for field, value in totals[aid].items():
                if source[field] != value:
                    raise ValueError("Primary gate integer aggregate mismatch")
        if any(r["wrong"] or r["internal_wrong"] or r["max_excess"] > TOL for r in rows):
            raise ValueError("Primary gate contains invalid certificates")
    full = totals["b48_inflated"]
    control = totals["b48_inflated_uniform_g64"]
    if (
        full["scored_frames"] != control["scored_frames"]
        or full["certified_scored"] <= control["certified_scored"]
    ):
        raise ValueError(
            "Launch condition requires strict certified-frame improvement over compressed uniform"
        )
    return dict(
        primary_out=str(primary_out),
        primary_cases=27,
        audit_passed=True,
        scored_frames=full["scored_frames"],
        inflated_certified_frames=full["certified_scored"],
        compressed_uniform_certified_frames=control["certified_scored"],
        gain_certified_frames=full["certified_scored"] - control["certified_scored"],
    )


def reference_path(case):
    return (
        ROOT
        / f"results/comparisons/fexternal_frac_a06_s{case['seed']}/{case['dataset']}/{case['record']}/full_reference.npz"
    )


def check_inputs(plan):
    paths = {ROOT / f"results/task/models/fexternal_frac_a06_s{c['seed']}.npz" for c in plan["cases"]}
    paths.update(ROOT / f"data/features/{c['dataset']}/{c['record']}.npz" for c in plan["cases"])
    paths.update(reference_path(c) for c in plan["cases"])
    missing = [str(p) for p in sorted(paths) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required existing inputs/references: " + json.dumps(missing))
    return len(paths)


def init_worker(out, plan, nominal, error):
    for key, value in NUMERICAL_ENV.items():
        os.environ[key] = value
    from numba import set_num_threads

    set_num_threads(1)
    _STATE.update(out=Path(out), plan=plan, nominal=nominal, error=error)


def run_provider(cfg, base, kw):
    fit = _STATE["nominal"][cfg["bank"]]
    if cfg["kind"] == "inflated_uniform":
        return inflated_uniform.solve(*base, **kw, fit=fit, groups=cfg["G"], capture_diagnostics=True)
    error = _STATE["error"][str(cfg["Q"])]
    if cfg["kind"] == "inflated":
        return inflated.solve(*base, **kw, fit=fit, error_fit=error, capture_diagnostics=True)
    return old.solve(*base, **kw, fit=fit, error_fit=error, capture_diagnostics=True, reset_policy="tight")


def read_reference(case):
    with np.load(reference_path(case), allow_pickle=False) as z:
        rz = z["logit"].copy()
        ra = z["alarm"].astype(bool)
        shape = tuple(int(v) for v in z["spike_shape"])
        order = str(z["spike_bitorder"])
        rs = np.unpackbits(z["spikes_packed"], bitorder=order)[: np.prod(shape)].reshape(shape).astype(bool)
    return rz, ra, rs


def run_case(case):
    ds, rec, seed = case_key(case)
    dest = _STATE["out"] / ds / str(seed) / rec
    dest.mkdir(parents=True, exist_ok=True)
    _, base, kw, mask = load_case(ds, rec, seed)
    rz, ra, rs = read_reference(case)
    if rz.shape != (len(mask),) or rs.shape != base[0].shape or ra.shape != rz.shape:
        raise ValueError("Reference/model/input dimensions disagree")
    rp = mean3(expit(rz))
    if not np.array_equal(ra, rp >= kw["probability_threshold"]):
        raise ValueError("Reference threshold identity failed")
    rows = []
    candidate = None
    for cfg in _STATE["plan"]["arms"]:
        r = run_provider(cfg, base, kw)
        numeric = int(r["state_bytes"] + r["kernel_bytes"] + 96)
        if numeric != cfg["bytes"] or (cfg["eligible"] and numeric > cfg["budget"]):
            raise RuntimeError("Exact ledger mismatch")
        if not all(
            np.all(np.isfinite(r[k]))
            for k in ("logit", "logit_lower", "logit_upper", "alarm_score_lower", "alarm_score_upper")
        ):
            raise RuntimeError("Nonfinite candidate/certificate output")
        wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != ra)))
        internal_wrong = int(np.sum(r["certified"] & (r["spikes"] != rs)))
        excess = float(
            max(
                0.0,
                np.max(r["logit_lower"] - rz),
                np.max(rz - r["logit_upper"]),
                np.max(r["alarm_score_lower"] - rp),
                np.max(rp - r["alarm_score_upper"]),
            )
        )
        if wrong or internal_wrong or excess > TOL:
            raise RuntimeError("Invalid certificate against full reference")
        current = (r["spikes"], r["logit"], r["alarm"])
        equal = candidate is None or all(np.array_equal(a, b) for a, b in zip(current, candidate))
        if not equal:
            raise RuntimeError("Fixed-bank candidate changed across providers")
        if candidate is None:
            candidate = tuple(a.copy() for a in current)
        filename = cfg["id"] + ".npz"
        atomic_compact(dest / filename, r, mask, kw)
        rows.append(
            dict(
                **case,
                **cfg,
                frames=len(mask),
                scored_frames=int(mask.sum()),
                certified_scored=int(np.sum(mask & r["alarm_certified"])),
                coverage=float(np.mean(r["alarm_certified"][mask])),
                uncertain=int(np.sum(~r["certified"])),
                wrong=wrong,
                internal_wrong=internal_wrong,
                max_excess=excess,
                spike_differences=int(np.sum(r["spikes"] != rs)),
                alarm_differences=int(np.sum(mask & (r["alarm"] != ra))),
                candidate_equal=bool(equal),
                reference_relpath=str(reference_path(case).relative_to(ROOT)).replace("\\", "/"),
                npz_relpath=str((dest / filename).relative_to(_STATE["out"])).replace("\\", "/"),
            )
        )
        del r
    result = dict(
        schema="bound_storage_confirmation_case_v1", complete=True, **case, rows=rows, candidate_equal=True
    )
    atomic_json(dest / "summary.json", result)
    return result


def completed_case(case, plan, out):
    dest = out / case["dataset"] / str(case["seed"]) / case["record"]
    path = dest / "summary.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved.get("complete") is not True:
        return None
    if any(saved.get(k) != v for k, v in case.items()):
        raise ValueError("Resume case identity mismatch")
    arms = {c["id"]: c for c in plan["arms"]}
    rows = saved["rows"]
    if len(rows) != 3 or {r["id"] for r in rows} != set(arms):
        raise ValueError("Resume arm membership mismatch")
    for row in rows:
        if any(row.get(k) != v for k, v in {**case, **arms[row["id"]]}.items()):
            raise ValueError("Resume row protocol mismatch")
        if (
            row.get("wrong")
            or row.get("internal_wrong")
            or row.get("max_excess", np.inf) > TOL
            or row.get("candidate_equal") is not True
        ):
            raise ValueError("Resume row did not pass reference/candidate checks")
        array = dest / (row["id"] + ".npz")
        if not array.exists():
            return None
        try:
            with np.load(array, allow_pickle=False) as z:
                for key in (
                    "spikes_packed",
                    "internal_certified_packed",
                    "logit",
                    "logit_lower",
                    "logit_upper",
                    "alarm",
                    "alarm_certified",
                    "alarm_score_lower",
                    "alarm_score_upper",
                    "runtime_state_dtype",
                    "store_rounding",
                    "numeric_bytes",
                    "positive_dot_mode",
                    "provider_schema",
                    "runtime_positive_array_dtypes_json",
                ):
                    z[key]
                if (
                    int(z["numeric_bytes"]) != row["bytes"]
                    or int(np.sum(z["scored_mask"] & z["alarm_certified"])) != row["certified_scored"]
                ):
                    raise ValueError("Resume compact integer/ledger mismatch")
        except (OSError, EOFError):
            return None
    return saved


def aggregate(rows, arms):
    result = {}
    for cfg in arms:
        rr = [r for r in rows if r["id"] == cfg["id"]]
        if not rr:
            continue
        n = sum(r["scored_frames"] for r in rr)
        cert = sum(r["certified_scored"] for r in rr)
        result[cfg["id"]] = dict(
            **cfg,
            pairs=len(rr),
            scored_frames=n,
            certified_scored=cert,
            coverage=cert / n,
            full_pairs=sum(r["certified_scored"] == r["scored_frames"] for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            internal_wrong=sum(r["internal_wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            spike_differences=sum(r["spike_differences"] for r in rr),
            alarm_differences=sum(r["alarm_differences"] for r in rr),
            candidate_equal_pairs=sum(r["candidate_equal"] for r in rr),
        )
    return result


def snapshot(plan, case_results, errors=()):
    ordered = [case_results[case_key(c)] for c in plan["cases"] if case_key(c) in case_results]
    rows = [r for case in ordered for r in case["rows"]]
    passed = sum(bool(c["candidate_equal"]) for c in ordered)
    return dict(
        schema="bound_storage_confirmation_v1",
        complete=len(ordered) == len(plan["cases"]) and not errors,
        plan=plan,
        summary=aggregate(rows, plan["arms"]),
        rows=rows,
        by_dataset={
            ds: aggregate([r for r in rows if r["dataset"] == ds], plan["arms"])
            for ds in sorted({r["dataset"] for r in rows})
        },
        candidate_equality=dict(
            total_cases=len(ordered), passed_cases=passed, failed_cases=len(ordered) - passed
        ),
        cases_completed=len(ordered),
        cases_expected=len(plan["cases"]),
        errors=list(errors),
        no_timing=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--plan", type=Path, default=ROOT / "protocol/bound_storage_confirmation_reservation.json"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--primary-out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    canonical = json.loads((ROOT / "protocol/bound_storage_confirmation_reservation.json").read_text())
    if plan != canonical:
        raise ValueError("Only the unchanged canonical reservation is supported")
    banks = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text())
    nominal, error = validate_reservation(plan, banks)
    gate = launch_gate(args.primary_out.resolve(), plan["cases"])
    inputs = check_inputs(plan)
    if args.preflight_only:
        print(json.dumps(dict(preflight=True, cases=519, arms=3, inputs=inputs, gate=gate)))
        return
    out = args.out.resolve()
    manifest = dict(
        schema="bound_storage_confirmation_manifest_v1",
        nominal_banks=nominal,
        error_banks=error,
        workers=WORKERS,
        threads=1,
        numerical_environment=NUMERICAL_ENV,
        no_timing=True,
        launch_gate=gate,
        python=platform.python_version(),
        numpy=np.__version__,
        scope=plan["scope"],
    )
    if out.exists() and any(out.iterdir()):
        if not args.resume:
            raise FileExistsError("Output exists; explicit --resume is required")
        if (
            json.loads((out / "run_plan.json").read_text()) != plan
            or json.loads((out / "run_manifest.json").read_text()) != manifest
        ):
            raise ValueError("Resume plan/bank/thread/launch-gate manifest mismatch")
    else:
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "run_plan.json", plan)
        atomic_json(out / "run_manifest.json", manifest)
    done = {}
    pending = []
    for case in plan["cases"]:
        prior = completed_case(case, plan, out) if args.resume else None
        if prior is None:
            pending.append(case)
        else:
            done[case_key(case)] = prior
    errors = []
    iterator = iter(pending)

    def save_progress(last=None):
        report = snapshot(plan, done, errors)
        atomic_json(
            out / "progress.json",
            dict(
                completed=len(done),
                total=519,
                remaining=519 - len(done),
                failed=len(errors),
                last_case=last,
                summary=report["summary"],
                by_dataset=report["by_dataset"],
            ),
        )

    save_progress()
    if pending:
        with ProcessPoolExecutor(
            max_workers=WORKERS,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(str(out), plan, nominal, error),
        ) as pool:
            running = {}
            for _ in range(min(WORKERS, len(pending))):
                case = next(iterator)
                running[pool.submit(run_case, case)] = case
            while running:
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    case = running.pop(future)
                    try:
                        result = future.result()
                        done[case_key(case)] = result
                        print(
                            json.dumps(
                                dict(
                                    phase="case_complete",
                                    completed=len(done),
                                    total=519,
                                    **case,
                                    coverage={r["id"]: r["coverage"] for r in result["rows"]},
                                )
                            ),
                            flush=True,
                        )
                    except Exception as exc:
                        errors.append(dict(**case, error=f"{type(exc).__name__}: {exc}"))
                        print(json.dumps(dict(phase="case_failed", **errors[-1])), flush=True)
                    save_progress(case)
                    if not errors:
                        nxt = next(iterator, None)
                        if nxt is not None:
                            running[pool.submit(run_case, nxt)] = nxt
    report = snapshot(plan, done, errors)
    atomic_json(out / "summary.json", report)
    print(
        json.dumps(
            dict(
                complete=report["complete"],
                cases=len(done),
                expected=519,
                errors=errors,
                summary=report["summary"],
            )
        ),
        flush=True,
    )
    raise SystemExit(0 if report["complete"] else 1)


if __name__ == "__main__":
    main()
