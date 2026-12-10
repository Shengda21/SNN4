"""Audit the saved outputs of run_recent_extension.py, including high-precision bank residuals."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from check_sparse_fine import Audit, TOL, ROOT, context, verify_readout, check_metrics, _load, check_bank
from check_bound_storage import storage, runtime_metadata, aggregate, NO_ERROR, COMPRESSED_FULL

KINDS = {"uniform", "inflated_uniform", "inflated", "full_fine", "mixed"}


def mp_bank_probes(bank):
    """Recompute stored-bank residuals with 55-digit arithmetic at selected lags."""
    import mpmath as mp

    mp.mp.dps = 55
    alpha = mp.mpf(float(bank.get("alpha", 0.6)))
    beta = 1 - alpha
    W = int(bank["recent"])
    H = int(bank["horizon"])
    saved = bank.get("validation", {}).get("full_mp_scan")
    lags = set(np.rint(np.geomspace(W + 1, H, 20)).astype(int).tolist()) | {W + 1, H}
    if saved:
        if saved.get("dps", 0) < 55 or saved.get("lags") != H - W or saved.get("epsilon_passed") is not True:
            raise AssertionError("Saved full MP validation contract")
        if not 0 <= saved["max_relative_error"] <= bank["epsilon"]:
            raise AssertionError("Saved MP residual exceeds bank epsilon")
        lags.add(int(saved["worst_lag"]))
    if "log-Laplace" in bank.get("source", "") and saved is None:
        raise AssertionError("Log quadrature missing full-horizon MP evidence")
    b = [mp.mpf(float(x)) for x in bank["weights"]]
    rho = [mp.mpf(float(x)) for x in bank["rho"]]
    maximum = mp.mpf(0)
    worst = W + 1
    for lag in sorted(lags):
        if not W + 1 <= lag <= H:
            raise AssertionError("MP probe lag outside horizon")
        exact = 2 * mp.power(lag, beta) - mp.power(lag - 1, beta) - mp.power(lag + 1, beta)
        approx = mp.fsum(w * mp.power(r, lag - W - 1) for w, r in zip(b, rho))
        residual = abs(approx / exact - 1)
        if residual > maximum:
            maximum = residual
            worst = lag
    if maximum > bank["epsilon"]:
        raise AssertionError("Independent MP probe exceeds bank epsilon")
    return dict(
        dps=55,
        probe_lags=len(lags),
        max_relative_error=float(maximum),
        worst_lag=worst,
        saved_full_scan=saved,
        scope="Independent selected-lag arbitrary precision residuals plus saved full-horizon validation metadata; full scan not replayed here.",
    )


def audit_plan(plan, banks):
    a = Audit()
    a.require(plan["schema"] == "recent_extension_v1", "Extension plan schema")
    a.require(len(plan["arms"]) > 0 and len(plan["cases"]) > 0, "Nonempty design")
    a.require(len({x["id"] for x in plan["arms"]}) == len(plan["arms"]), "Unique arm ids")
    a.require(
        len({(x["dataset"], x["record"], x["seed"]) for x in plan["cases"]}) == len(plan["cases"]),
        "Unique cases",
    )
    repeats = int(plan.get("timing_repeats", 0))
    a.require(repeats >= 0, "Nonnegative optional timing repetitions")
    reports = []
    bank_reports = {}
    for arm in plan["arms"]:
        a.require(arm["kind"] in KINDS, "Supported provider")
        nominal = banks["nominal_banks"][arm["bank"]]
        error = None if arm["kind"] in NO_ERROR else banks["error_banks"][str(arm["Q"])]
        a.require(len(nominal["weights"]) == arm["K"], "Actual nominal rank")
        a.require((len(error["weights"]) if error else 0) == arm["Q"], "Actual error rank")
        a.require(1 <= arm["G"] <= 64, "Group count")
        for bid, bank, recent in [(arm["bank"], nominal, 8)] + (
            [] if error is None else [("error_" + str(arm["Q"]), error, 0)]
        ):
            if bid not in bank_reports:
                report = check_bank(bank, recent=recent, alpha=0.6)
                report["mp_probes"] = mp_bank_probes(bank)
                bank_reports[bid] = report
        cost = storage(arm, nominal, error)
        a.require(cost["numeric_bytes"] == arm["bytes"], "Frozen exact ledger")
        if arm["eligible"]:
            a.require(cost["within_budget"], "Eligible arm within cap")
        reports.append(dict(id=arm["id"], bank=arm["bank"], **cost))
    return dict(
        checks=len(a.checks),
        arms=reports,
        banks=bank_reports,
        selection_scope="Intentional kernel-family comparison; no cross-family minimum-epsilon requirement.",
    )


def feature_context(model, features, reference, dataset, a):
    c = context(model, features, reference)
    if dataset.lower().replace("_", "-") not in {"but-cgm", "butcgm"}:
        return c, dict(scoring="mask and AF annotation in {0,1}")
    n = len(features["X"])
    a.require(np.asarray(features["y"]).shape == (n,), "BUT-CGM placeholder-label shape")
    a.require(np.all(np.asarray(features["y"]) == -1), "BUT-CGM has no AF truth: every y is -1")
    for key in ("signal_mask", "warmup_mask"):
        a.require(key in features, "BUT-CGM independent scoring field " + key)
        value = np.asarray(features[key])
        a.require(value.shape == (n,), "BUT-CGM scoring shape " + key)
        a.require(np.all(np.isin(value, [0, 1])), "BUT-CGM boolean scoring values " + key)
    a.require(
        "label_mask" in features and np.asarray(features["label_mask"]).shape == (n,),
        "BUT-CGM explicit absent-label mask",
    )
    a.require(not np.any(features["label_mask"]), "BUT-CGM has no annotation-valid endpoints")
    c["mask"] = np.asarray(features["signal_mask"], bool) & np.asarray(features["warmup_mask"], bool)
    a.require(
        np.array_equal(np.asarray(features["mask"], bool), c["mask"]),
        "BUT-CGM saved feature mask equals numerical eligibility",
    )
    a.require(n == 43200, "BUT-CGM complete 24-hour two-second grid")
    a.require("end_samples" in features and "t" in features, "BUT-CGM retained sample/time grid")
    ends = np.arange(2000, 86400000 + 1, 2000, dtype=np.int64)
    a.require(
        np.array_equal(features["end_samples"], ends),
        "BUT-CGM complete calendar sample endpoints without gap deletion",
    )
    a.close(features["t"], ends / 1000.0, "BUT-CGM calendar endpoint seconds", atol=0.0)
    a.require(
        np.array_equal(np.asarray(features["warmup_mask"], bool), ends / 1000.0 >= 30.0),
        "BUT-CGM frozen thirty-second initial warmup",
    )
    a.require(np.all(np.isfinite(features["X"])), "BUT-CGM finite features including retained gaps")
    a.require(c["mask"].sum() > 0, "BUT-CGM positive signal-valid warm frames")
    metadata = {}
    for key in ("metadata", "metadata_json", "source", "dataset", "annotation_scope", "label_source"):
        if key in features and np.asarray(features[key]).shape == ():
            metadata[key] = str(np.asarray(features[key]).item())
    a.require("metadata" in metadata, "BUT-CGM feature provenance metadata")
    provenance = json.loads(metadata["metadata"])
    for field, expected in [
        ("dataset", "but-cgm"),
        ("sample_count", 86400000),
        ("processed_samples", 86400000),
        ("fs", 1000.0),
        ("known_label_rows", 0),
    ]:
        a.require(provenance[field] == expected, "BUT-CGM provenance " + field)
    a.require(
        provenance["config"]["step_seconds"] == 2.0 and provenance["config"]["history_seconds"] == 30.0,
        "BUT-CGM frozen feature timing",
    )
    a.require(
        provenance["signal_valid_rows"] == int(np.asarray(features["signal_mask"], bool).sum()),
        "BUT-CGM metadata signal-valid count",
    )
    a.require(provenance["valid_rows"] == int(c["mask"].sum()), "BUT-CGM metadata eligible count")
    return c, dict(
        scoring="signal_mask & warmup_mask; no annotation gating",
        has_af_truth=False,
        placeholder_label=-1,
        signal_frames=int(np.asarray(features["signal_mask"], bool).sum()),
        warm_frames=int(np.asarray(features["warmup_mask"], bool).sum()),
        feature_metadata=metadata,
    )


def audit_case(case, plan, banks, out, root):
    ds, rec, seed = case["dataset"], case["record"], case["seed"]
    dest = out / ds / str(seed) / rec
    saved = json.loads((dest / "summary.json").read_text(encoding="utf-8-sig"))
    a = Audit()
    a.require(saved["complete"] is True, "Complete case marker")
    rows = saved["rows"]
    arms = {x["id"]: x for x in plan["arms"]}
    a.require(
        len(rows) == len(arms) and {r["id"] for r in rows} == set(arms), "All planned arms exactly once"
    )
    model = _load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz")
    features = _load(root / f"data/features/{ds}/{rec}.npz")
    reference = _load(root / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz")
    c, scoring = feature_context(model, features, reference, ds, a)
    candidates = {}
    reports = []
    timed = int(plan.get("timing_repeats", 0)) > 0
    for row in rows:
        arm = arms[row["id"]]
        a.require(all(row[k] == v for k, v in case.items()), "Case identity")
        a.require(all(row[k] == v for k, v in arm.items()), "Arm identity")
        nominal = banks["nominal_banks"][arm["bank"]]
        error = None if arm["kind"] in NO_ERROR else banks["error_banks"][str(arm["Q"])]
        cost = storage(arm, nominal, error, c["d"], c["m"])
        a.require(cost["numeric_bytes"] == arm["bytes"], "Actual-shape ledger")
        if arm["eligible"]:
            a.require(cost["within_budget"], "Actual eligible within cap")
        a.require(len(c["mask"]) - 1 <= nominal["horizon"], "Nominal horizon covers complete stream")
        if error:
            a.require(len(c["mask"]) - 1 <= error["horizon"], "Error horizon covers complete stream")
        data = _load(dest / (arm["id"] + ".npz"))
        metadata = runtime_metadata(
            data, arm, cost, a, nominal, error, required=arm["kind"] in COMPRESSED_FULL | {"inflated_uniform"}
        )
        spikes, known, values, gap = verify_readout(data, c, reference, a)
        if arm["bank"] in candidates:
            other = candidates[arm["bank"]]
            for key in ("spikes_packed", "logit", "alarm"):
                a.require(np.array_equal(data[key], other[key]), "Same-bank bitwise candidate " + key)
        else:
            candidates[arm["bank"]] = data
        adapted = dict(
            row,
            actual_spike_differences=row["spike_differences"],
            actual_alarm_differences=row["alarm_differences"],
        )
        if timed:
            check_metrics(adapted, values, a)
            a.require(len(row["warm_times"]) == plan["timing_repeats"], "Planned timing count")
        else:
            for key, value in values.items():
                if key in ("coverage", "max_excess"):
                    a.close(adapted[key], value, "Untimed metric " + key, atol=2e-14)
                else:
                    a.require(adapted[key] == value, "Untimed metric " + key)
            a.require(
                "warm_times" not in row and "warm_median" not in row, "Untimed rows do not fabricate timings"
            )
        a.require(row["internal_wrong"] == 0, "Internally wrong count agrees with checked spikes")
        reports.append(
            dict(id=arm["id"], metrics=values, readout_max_error=gap, runtime_metadata=metadata, ledger=cost)
        )
    return dict(**case, passed=True, checks=len(a.checks), scoring=scoring, arms=reports), rows


def audit_directory(out, root=ROOT, plan_path=None, banks_path=None, allow_partial=False):
    plan_path = plan_path or out / "run_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    a = Audit()
    a.require(
        json.loads((out / "run_plan.json").read_text(encoding="utf-8-sig")) == plan,
        "Saved run plan equals specified plan",
    )
    banks = json.loads(
        (banks_path or root / plan.get("bank_path", "protocol/recent_extension_banks.json")).read_text(
            encoding="utf-8-sig"
        )
    )
    design = audit_plan(plan, banks)
    reports = []
    rows = []
    missing = []
    errors = []
    for case in plan["cases"]:
        if not (out / case["dataset"] / str(case["seed"]) / case["record"] / "summary.json").exists():
            missing.append(case)
            continue
        try:
            report, rr = audit_case(case, plan, banks, out, root)
            reports.append(report)
            rows += rr
        except Exception as exc:
            errors.append(dict(**case, error=f"{type(exc).__name__}: {exc}"))
    summary = aggregate(rows, plan, timed=int(plan.get("timing_repeats", 0)) > 0)
    if not errors and not missing:
        try:
            saved = json.loads((out / "summary.json").read_text(encoding="utf-8-sig"))
            a.require(saved["complete"] is True and saved["plan"] == plan, "Complete top summary and plan")
            key = lambda r: (r["dataset"], r["record"], r["seed"], r["id"])
            a.require(
                sorted(saved["rows"], key=key) == sorted(rows, key=key),
                "Top rows equal independently audited case rows",
            )
            a.require(set(saved["summary"]) == set(summary), "Aggregate arm membership")
            for aid, fields in summary.items():
                for field, value in fields.items():
                    actual = saved["summary"][aid][field]
                    if isinstance(value, float):
                        a.close(actual, value, "Aggregate " + aid + "/" + field, atol=2e-12)
                    else:
                        a.require(actual == value, "Aggregate " + aid + "/" + field)
        except Exception as exc:
            errors.append(dict(error=f"{type(exc).__name__}: {exc}"))
    return dict(
        schema="independent_recent_extension_audit_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        out=str(out),
        passed=not errors and (not missing or allow_partial),
        complete=not errors and not missing,
        expected_cases=len(plan["cases"]),
        cases_checked=len(reports),
        rows_checked=len(rows),
        design=design,
        cases=reports,
        aggregates=summary,
        missing_cases=missing,
        errors=errors,
        limits=[
            "No inference/solver is imported or run; full-reference recurrence is not independently replayed.",
            "Compact arrays support decided-spike equality and readout/score containment within tolerance, not positive-history recurrence replay or full directed-rounding certification.",
            "Saved full-horizon high-precision bank validation is checked and independent selected-lag probes are recomputed; source provenance is metadata, not a historical freeze proof.",
            "BUT-CGM coverage is numerical alarm agreement on signal-valid warm frames; there are no AF annotations or clinical accuracy claims.",
            "Same-bank identity is required; different kernel banks may produce different candidate trajectories.",
            "Saved timings are descriptive and this audit does not establish isolated machine load.",
        ],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ecg-root", type=Path, default=ROOT)
    p.add_argument("--plan", type=Path)
    p.add_argument("--banks", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    try:
        result = audit_directory(args.out, args.ecg_root, args.plan, args.banks, args.allow_partial)
    except Exception as exc:
        result = dict(
            schema="independent_recent_extension_audit_v1",
            passed=False,
            complete=False,
            errors=[dict(error=f"{type(exc).__name__}: {exc}")],
        )
    target = args.output or args.out / "independent_check.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("passed", "complete", "errors")}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
