"""Audit the saved outputs of a storage study (run_bound_storage.py) against the full-history reference."""

from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
from pathlib import Path
import numpy as np
from check_sparse_fine import (
    Audit,
    TOL,
    ROOT,
    context,
    packed,
    verify_readout,
    check_metrics,
    _load,
    check_bank,
)

KINDS = {"mixed", "inflated", "inflated_uniform", "grouped", "uniform", "full_fine"}
COMPRESSED_FULL = {"mixed", "inflated"}
NO_ERROR = {"uniform", "inflated_uniform"}


def storage(arm, nominal, error, d=64, m=3):
    k = len(nominal["weights"])
    q = len(error["weights"]) if error else 0
    g = int(arm["G"])
    w = int(nominal["recent"])
    if arm["kind"] in ("mixed", "inflated", "full_fine"):
        if g != d:
            raise AssertionError("Individual full-fine histories require declared G=D")
        state = 8 * ((k + w + 1) * d + 3 * m) + (4 if arm["kind"] in COMPRESSED_FULL else 8) * (k + q) * d
        kernel = 8 * (w + 2 * k + 2 * q + m)
        if arm["kind"] == "inflated":
            state += 8
            kernel += 16
    else:
        state = 8 * ((k + w) * d + 2 * d + 3 * m + k * g + 2 * g + d)
        kernel = 8 * (w + 2 * k + m)
        if arm["kind"] == "inflated_uniform":
            state -= 4 * k * g
            state += 8
            kernel += 8
        if arm["kind"] == "grouped":
            state += 8 * (q * g + g)
            kernel += 16 * q
    return dict(
        state_bytes=state,
        kernel_bytes=kernel,
        numeric_bytes=state + kernel + 96,
        within_budget=state + kernel + 96 <= arm["budget"],
        eligible=bool(arm["eligible"]),
    )


def declared_quantization(root, plan):
    # Read solve() defaults from the source without importing the module.
    reports = {}
    for kind in sorted({arm["kind"] for arm in plan["arms"]} & (COMPRESSED_FULL | {"inflated_uniform"})):
        name = {
            "mixed": "ecg_mixed_bound.py",
            "inflated": "ecg_inflated_bound.py",
            "inflated_uniform": "ecg_inflated_uniform.py",
        }[kind]
        tree = ast.parse((root / "code" / name).read_text(encoding="utf-8-sig"))
        solve = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve")
        defaults = {
            n.arg: ast.literal_eval(v)
            for n, v in zip(solve.args.kwonlyargs, solve.args.kw_defaults)
            if v is not None
        }
        expected = "strict" if kind == "mixed" else "nearest_inflated"
        if defaults.get("store_rounding") != expected or defaults.get("positive_dot_mode") != "legacy":
            raise AssertionError("Frozen " + kind + " quantization/dot defaults changed")
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "fastmath" and ast.literal_eval(node.value):
                raise AssertionError("Positive bound provider enables fastmath")
        rounding = plan["rounding"].lower()
        if kind == "mixed" and "strict" not in rounding:
            raise AssertionError("Frozen plan must declare strict positive state rounding")
        if kind != "mixed" and not (
            "nearest32" in rounding
            and ("inflation" in rounding or "inflated" in rounding or "factor" in rounding)
        ):
            raise AssertionError("Frozen plan must declare nearest32 analytic inflation")
        reports[kind] = dict(
            store_rounding=expected,
            positive_dot_mode="legacy",
            source_fastmath=False,
            verification="Frozen plan and current local source defaults; runtime metadata checked separately when saved",
        )
    return reports["mixed"] if set(reports) == {"mixed"} else reports


def runtime_metadata(data, arm, cost, a, nominal=None, error=None, required=False):
    """Validate saved mode and ledger metadata when present."""
    expected_dtype = "float32" if arm["kind"] in COMPRESSED_FULL | {"inflated_uniform"} else "float64"
    expected_rounding = (
        "strict"
        if arm["kind"] == "mixed"
        else "nearest_inflated" if arm["kind"] in {"inflated", "inflated_uniform"} else "float64_nearest"
    )
    checked = []
    if required:
        for key in (
            "runtime_state_dtype",
            "store_rounding",
            "numeric_bytes",
            "runtime_positive_array_dtypes_json",
        ):
            a.require(key in data, "Required saved runtime metadata " + key)

    def scalar(key):
        value = np.asarray(data[key])
        a.require(value.shape == (), "Scalar runtime metadata " + key)
        return value.item()

    for key in ("runtime_state_dtype", "bound_state_dtype"):
        if key in data:
            a.require(str(scalar(key)) == expected_dtype, "Runtime positive-history dtype " + key)
            checked.append(key)
    if "store_rounding" in data:
        actual = str(scalar("store_rounding"))
        if expected_rounding is not None:
            a.require(actual == expected_rounding, "Runtime store rounding")
        checked.append("store_rounding")
    for key in ("numeric_bytes", "numericbytes"):
        if key in data:
            a.require(int(scalar(key)) == cost["numeric_bytes"], "Runtime numeric byte ledger")
            checked.append(key)
    if "positive_dot_mode" in data and expected_rounding is not None:
        a.require(str(scalar("positive_dot_mode")) == "legacy", "Runtime positive dot mode")
        checked.append("positive_dot_mode")

    def json_field(key):
        value = json.loads(str(scalar(key)))
        a.require(isinstance(value, dict), "Object runtime JSON " + key)
        checked.append(key)
        return value

    compressed = arm["kind"] in COMPRESSED_FULL | {"inflated_uniform"}
    if compressed and required:
        a.require("state_dtypes_json" in data, "Required saved state dtype ledger")
    if "state_dtypes_json" in data:
        dtypes = json_field("state_dtypes_json")
        if arm["kind"] == "inflated_uniform":
            expected = dict(
                inflation_factor="float64",
                nominal_signed="float64",
                nominal_recent="float64",
                nominal_group_history="float32",
                nominal_group_incoming="float64",
                nominal_group_tail="float64",
                individual_umax="float64",
                individual_emax="float64",
                aggregate_readout="float64",
                group_index_int64="int64",
            )
        elif arm["kind"] in COMPRESSED_FULL:
            expected = dict(
                nominal_signed="float64",
                nominal_recent="float64",
                individual_emax="float64",
                aggregate_readout="float64",
                nominal_magnitude="float32",
                error_history="float32",
            )
            if arm["kind"] == "inflated":
                expected["inflation_factor"] = "float64"
        else:
            expected = {k: "float64" for k in dtypes}
        a.require(dtypes == expected, "Runtime state dtype ledger matches independent layout")
    if "runtime_positive_array_dtypes_json" in data:
        finals = json_field("runtime_positive_array_dtypes_json")
        if arm["kind"] in COMPRESSED_FULL:
            expected = {"magnitude_final": "float32", "error_final": "float32"}
        elif arm["kind"] == "inflated_uniform":
            expected = {"group_magnitude_final": "float32"}
        else:
            expected = {}
        a.require(finals == expected, "Captured actual positive-array dtype declarations")
    constant_report = None
    if arm["kind"] in {"inflated", "inflated_uniform"}:
        if required:
            a.require("inflation_constants_json" in data, "Required saved analytic constants")
        if "inflation_constants_json" in data:
            constants = json_field("inflation_constants_json")
            a.require(nominal is not None, "Independent frozen nominal bank available for constants")
            constant_report = check_inflation_constants(constants, arm, nominal, error, a)
        if "provider_schema" in data:
            expected = "inflated_positive_bound_v1" if arm["kind"] == "inflated" else "inflated_uniform_v1"
            a.require(str(scalar("provider_schema")) == expected, "Runtime provider schema")
            checked.append("provider_schema")
    return dict(
        checked_fields=checked,
        expected_positive_history_dtype=expected_dtype,
        required_runtime_fields_present=all(
            k in data for k in ("runtime_state_dtype", "store_rounding", "numeric_bytes")
        ),
        independent_constant_check=constant_report,
        limitation="Saved runtime scalar/JSON declarations are checked, including dtype reports from actual final arrays; positive-history arrays/recurrences are not retained in compact files for replay.",
    )


def check_inflation_constants(values, arm, nominal, error, a):
    """Check the query factor and offsets with Decimal arithmetic from the saved weights."""
    horizon = (
        int(nominal["horizon"]) if error is None else min(int(nominal["horizon"]), int(error["horizon"]))
    )
    N = horizon + 1
    m = 2 * max(len(nominal["weights"]), len(error["weights"]) if error else 0) + 4
    for key, expected in [("horizon", horizon), ("N", N), ("m", m)]:
        a.require(values[key] == expected, "Analytic constant " + key)
    for key, expected in [
        ("u32", 2.0**-24),
        ("u64", 2.0**-53),
        ("u_effective", 2.0**-24 + 2.0**-53 * 2),
        ("tiny32", 2.0**-149),
        ("tiny64", float(np.nextafter(0.0, 1.0))),
    ]:
        a.require(values[key] == expected, "Exact IEEE analytic constant " + key)
    with localcontext() as ctx:
        ctx.prec = 180
        D = lambda x: Decimal.from_float(float(x))
        us = D(values["u_effective"])
        u64 = D(values["u64"])
        tiny32 = D(values["tiny32"])
        tiny64 = D(values["tiny64"])
        den = 1 - Decimal(N) * us - Decimal(m) * u64
        a.require(den > 0, "Positive worst-horizon factor denominator")
        factor = D(values["max_factor"])
        a.require(factor.is_finite() and factor >= 1 / den, "Saved max factor encloses exact rational factor")
        banks = [nominal] if error is None else [nominal, error]
        if error is None:
            a.require(
                values.get("positive_queries") == 1 and "offsetE" not in values,
                "Uniform has one offset, no error-history state",
            )
            saved_sums = [values["weight_sum_upper"]]
        else:
            saved_sums = values["weight_sums_upper"]
            a.require(len(saved_sums) == 2, "Two positive weight sums")
        for i, bank in enumerate(banks):
            exact_sum = sum((D(w) for w in bank["weights"]), Decimal(0))
            weight_sum = D(saved_sums[i])
            a.require(weight_sum.is_finite() and weight_sum >= exact_sum, "Positive bank weight sum upper")
            offset = D(values["offsetA" if i == 0 else "offsetE"])
            required = factor * (Decimal(N) * tiny32 * exact_sum + Decimal(m + 2) * tiny64)
            a.require(
                offset.is_finite() and (1 - u64) * offset >= required,
                "Analytic offset pays subnormal and final-query rounding",
            )
    return dict(
        horizon=horizon,
        N=N,
        m=m,
        max_factor=float(factor),
        offsetA=values["offsetA"],
        **({} if error is None else {"offsetE": values["offsetE"]}),
        scope="Offline factor/offset inequalities checked with Decimal180 against frozen weights; no positive-state trajectory replay.",
    )


def audit_plan(plan, banks, root):
    a = Audit()
    a.require(
        plan["schema"] == "bound_storage_plan_v1"
        or (plan["schema"].startswith("bound_storage_inflated_") and plan["schema"].endswith("_v1")),
        "Frozen plan schema",
    )
    a.require(len({x["id"] for x in plan["arms"]}) == len(plan["arms"]), "Unique arm ids")
    a.require(
        len({(x["dataset"], x["record"], x["seed"]) for x in plan["cases"]}) == len(plan["cases"]),
        "Unique planned model/record cases",
    )
    reports = []
    bank_reports = {}
    for arm in plan["arms"]:
        a.require(arm["kind"] in KINDS, "Supported provider kind")
        nominal = banks["nominal_banks"][arm["bank"]]
        error = None if arm["kind"] in NO_ERROR else banks["error_banks"][str(arm["Q"])]
        a.require(len(nominal["weights"]) == arm["K"], "Actual nominal K")
        a.require((len(error["weights"]) if error else 0) == arm["Q"], "Actual error Q")
        a.require(1 <= arm["G"] <= 64, "Group count domain")
        for bid, bank, recent in [(arm["bank"], nominal, 8)] + (
            [] if error is None else [("error_" + str(arm["Q"]), error, 0)]
        ):
            if bid not in bank_reports:
                bank_reports[bid] = check_bank(bank, recent=recent, alpha=0.6)
        cost = storage(arm, nominal, error)
        a.require(cost["numeric_bytes"] == arm["bytes"], "Frozen exact byte ledger")
        if arm["eligible"]:
            a.require(cost["within_budget"], "Eligible arm within deployment budget")
        if arm["kind"] in COMPRESSED_FULL | {"inflated_uniform"}:
            # Re-check the bank selection from kernel errors alone.
            feasible = []
            for bid, bank in banks["nominal_banks"].items():
                if storage(arm, bank, error)["within_budget"]:
                    feasible.append((float(bank["epsilon"]), bid))
            a.require(
                bool(feasible) and float(nominal["epsilon"]) == min(x[0] for x in feasible),
                "Compressed-provider nominal bank minimizes validated epsilon over feasible frozen pool at frozen Q/G",
            )
        reports.append(
            dict(id=arm["id"], kind=arm["kind"], bank=arm["bank"], K=arm["K"], Q=arm["Q"], G=arm["G"], **cost)
        )
    return dict(
        checks=len(a.checks), arms=reports, banks=bank_reports, quantization=declared_quantization(root, plan)
    )


def audit_case(
    case, index, plan, banks, out, root, *, timed=True, require_bounds=True, require_metadata=None
):
    ds, rec, seed = case["dataset"], case["record"], case["seed"]
    dest = out / ds / str(seed) / rec
    saved = json.loads((dest / "summary.json").read_text())
    a = Audit()
    a.require(saved["complete"] is True, "Case complete marker")
    rows = saved["rows"]
    arms = {arm["id"]: arm for arm in plan["arms"]}
    a.require(
        {r["id"] for r in rows} == set(arms) and len(rows) == len(arms), "All and only planned arm rows"
    )
    model = _load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz")
    features = _load(root / f"data/features/{ds}/{rec}.npz")
    reference = _load(root / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz")
    c = context(model, features, reference)
    arrays = {}
    reports = []
    bank_candidates = {}
    for row in rows:
        arm = arms[row["id"]]
        a.require(all(row[k] == v for k, v in case.items()), "Case/stratum row identity")
        a.require(all(row[k] == v for k, v in arm.items()), "Frozen arm row identity")
        nominal = banks["nominal_banks"][arm["bank"]]
        error = None if arm["kind"] in NO_ERROR else banks["error_banks"][str(arm["Q"])]
        cost = storage(arm, nominal, error, c["d"], c["m"])
        a.require(cost["numeric_bytes"] == row["bytes"], "Actual shape/model exact byte ledger")
        if row["eligible"]:
            a.require(cost["within_budget"], "Eligible actual shape within budget")
        a.require(len(c["mask"]) - 1 <= nominal["horizon"], "Nominal horizon")
        if error:
            a.require(len(c["mask"]) - 1 <= error["horizon"], "Error horizon")
        data = _load(dest / (arm["id"] + ".npz"))
        before = len(a.checks)
        metadata = runtime_metadata(
            data,
            arm,
            cost,
            a,
            nominal,
            error,
            required=(
                plan.get("schema") == "bound_storage_inflated_v1"
                if require_metadata is None
                else require_metadata
            ),
        )
        spikes, known, values, gap = verify_readout(data, c, reference, a)
        if arm["bank"] in bank_candidates:
            previous = bank_candidates[arm["bank"]]
            for key in ("spikes_packed", "logit", "alarm"):
                a.require(np.array_equal(data[key], previous[key]), "Same-bank candidate bitwise " + key)
        else:
            bank_candidates[arm["bank"]] = data
        adapted = dict(
            row,
            actual_spike_differences=row["spike_differences"],
            actual_alarm_differences=row["alarm_differences"],
        )
        if timed:
            check_metrics(adapted, values, a)
        else:
            for key, value in values.items():
                if key in ("coverage", "max_excess"):
                    a.close(adapted[key], value, "Saved untimed metric " + key, atol=2e-14)
                else:
                    a.require(adapted[key] == value, "Saved untimed metric " + key)
        a.require(
            row["internal_wrong"] == 0, "Saved internally wrong count agrees with independently checked masks"
        )
        if timed:
            a.require(len(row["warm_times"]) == plan["timing_repeats"], "Planned warm timing repetitions")
        else:
            a.require(
                "warm_times" not in row and "warm_median" not in row,
                "Untimed confirmation does not fabricate timing samples",
            )
        sidecar = dest / (arm["id"] + "__bounds.npz")
        if require_bounds and index < 3 and arm["kind"] in ("mixed", "inflated", "full_fine"):
            a.require(sidecar.exists(), "Required first-three-case bound sidecar")
        bound = None
        if sidecar.exists():
            bound = _load(sidecar)
            for key in ("error_pre", "error_post"):
                a.require(bound[key].shape == spikes.shape, "Bound sidecar shape " + key)
                a.require(
                    np.all(np.isfinite(bound[key])) and np.all(bound[key] >= 0), "Finite nonnegative " + key
                )
        arrays[arm["id"]] = (data, known, bound)
        reports.append(
            dict(
                id=arm["id"],
                checks=len(a.checks) - before,
                readout_max_error=gap,
                ledger=cost,
                metrics=values,
                bound_sidecar=bound is not None,
                runtime_metadata=metadata,
            )
        )
    precision = []
    for arm in plan["arms"]:
        if arm["kind"] not in COMPRESSED_FULL | {"inflated_uniform"}:
            continue
        control_kind = "uniform" if arm["kind"] == "inflated_uniform" else "full_fine"
        matches = [
            other
            for other in plan["arms"]
            if other["kind"] == control_kind
            and other["bank"] == arm["bank"]
            and other["Q"] == arm["Q"]
            and other["G"] == arm["G"]
        ]
        if not matches:
            continue
        control = matches[0]
        mixed, mk, mb = arrays[arm["id"]]
        full, fk, fb = arrays[control["id"]]
        detail = dict(
            mixed=arm["id"],
            full64_control=control["id"],
            control_eligible=control["eligible"],
            mixed_only_known_events=int(np.sum(mk & ~fk)),
            full64_only_known_events=int(np.sum(fk & ~mk)),
            mixed_only_output_certificates=int(np.sum(mixed["alarm_certified"] & ~full["alarm_certified"])),
            full64_only_output_certificates=int(np.sum(full["alarm_certified"] & ~mixed["alarm_certified"])),
        )
        if mb is not None and fb is not None:
            for key in ("error_pre", "error_post"):
                narrowing = float(max(0.0, np.max(fb[key] - mb[key])))
                if arm["kind"] == "mixed" or key == "error_pre":
                    a.require(
                        narrowing <= TOL, "Compressed positive bound not narrower than matched float64 " + key
                    )
                detail[key + "_max_narrowing"] = narrowing
                detail[key + "_max_widening"] = float(max(0.0, np.max(mb[key] - fb[key])))
        precision.append(detail)
    return dict(**case, passed=True, checks=len(a.checks), arms=reports, precision_controls=precision), rows


def aggregate(rows, plan, *, timed=True):
    summary = {}
    for arm in plan["arms"]:
        rr = [r for r in rows if r["id"] == arm["id"]]
        if not rr:
            continue
        n = sum(r["scored_frames"] for r in rr)
        cert = sum(r["certified_scored"] for r in rr)
        summary[arm["id"]] = dict(
            **arm,
            pairs=len(rr),
            scored_frames=n,
            certified_scored=cert,
            coverage=cert / n,
            full_pairs=sum(r["certified_scored"] == r["scored_frames"] for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            spike_differences=sum(r["spike_differences"] for r in rr),
        )
        if timed:
            summary[arm["id"]]["warm_sum"] = sum(r["warm_median"] for r in rr)
    return summary


def audit_directory(out, root=ROOT, plan_path=None, banks_path=None, allow_partial=False):
    plan = json.loads((plan_path or root / "protocol/bound_storage_plan.json").read_text())
    a = Audit()
    a.require(json.loads((out / "run_plan.json").read_text()) == plan, "Saved run plan equals frozen plan")
    banks = json.loads((banks_path or root / "protocol/reset_balance_budget_banks.json").read_text())
    design = audit_plan(plan, banks, root)
    reports = []
    rows = []
    missing = []
    errors = []
    for index, case in enumerate(plan["cases"]):
        path = out / case["dataset"] / str(case["seed"]) / case["record"] / "summary.json"
        if not path.exists():
            missing.append(case)
            continue
        try:
            report, case_rows = audit_case(case, index, plan, banks, out, root)
            reports.append(report)
            rows += case_rows
        except Exception as exc:
            errors.append(dict(**case, error=f"{type(exc).__name__}: {exc}"))
    summary = aggregate(rows, plan)
    if not errors and not missing:
        if not (out / "summary.json").exists():
            errors.append({"error": "Missing complete top-level summary"})
        else:
            try:
                saved = json.loads((out / "summary.json").read_text())
                a.require(saved["complete"] and saved["plan"] == plan, "Complete top summary frozen plan")
                key = lambda r: (r["dataset"], r["record"], r["seed"], r["id"])
                a.require(
                    sorted(saved["rows"], key=key) == sorted(rows, key=key),
                    "Top-level rows equal audited case rows",
                )
                a.require(set(saved["summary"]) == set(summary), "Complete aggregate arm membership")
                for aid, values in summary.items():
                    for field, value in values.items():
                        actual = saved["summary"][aid][field]
                        if isinstance(value, float):
                            a.close(actual, value, "Aggregate " + aid + "/" + field, atol=2e-12)
                        else:
                            a.require(actual == value, "Aggregate " + aid + "/" + field)
            except Exception as exc:
                errors.append({"error": f"{type(exc).__name__}: {exc}"})
    return dict(
        schema="independent_bound_storage_audit_v1",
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
            "No inference or solver imported/run; independent readout and reference checks only.",
            "Compact runtime mode/dtype/bytes declarations are verified when saved and their presence is reported per arm; older files may omit them. Full positive histories are not saved, so recurrence replay is unavailable.",
            "First-three-case bounds check matched fullfine float32/float64 pre-bound widening (strict also post-bound); uniform precision controls are checked only when same-bank/G sidecars are saved. This is not a positive-state recurrence replay.",
            "Internal/output mask differences versus full64 are reported; no old-certificate monotonicity assertion is imposed.",
            "Ineligible beyond-budget full64 arms are precision controls, not deployable equal-budget competitors.",
            "Historically viewed pairs and descriptive timings do not establish virgin holdout or isolated speed performance.",
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ecg-root", type=Path, default=ROOT)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--banks", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    try:
        r = audit_directory(args.out, args.ecg_root, args.plan, args.banks, args.allow_partial)
    except Exception as exc:
        r = dict(
            schema="independent_bound_storage_audit_v1",
            passed=False,
            complete=False,
            errors=[{"error": f"{type(exc).__name__}: {exc}"}],
        )
    target = args.output or args.out / "independent_check.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: r[k] for k in ("passed", "complete", "errors")}))
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
