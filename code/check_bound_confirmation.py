"""Audit the saved outputs of the reserved-pair study (run_bound_confirmation.py)."""

from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
import numpy as np
from check_bound_storage import ROOT, Audit, audit_plan, audit_case, aggregate


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(case):
    return case["dataset"], case["record"], case["seed"]


def aggregate_untimed(rows, plan):
    result = aggregate(rows, plan, timed=False)
    for arm in plan["arms"]:
        rr = [r for r in rows if r["id"] == arm["id"]]
        if not rr:
            continue
        result[arm["id"]].update(
            internal_wrong=sum(r["internal_wrong"] for r in rr),
            alarm_differences=sum(r["alarm_differences"] for r in rr),
            candidate_equal_pairs=len(rr),
        )
    return result


def check_aggregate(actual, expected, a, label):
    a.require(set(actual) == set(expected), label + " arm membership")
    for aid, fields in expected.items():
        for field, value in fields.items():
            a.require(field in actual[aid], label + " aggregate field " + aid + "/" + field)
            found = actual[aid][field]
            if isinstance(value, float):
                a.close(found, value, label + " " + aid + "/" + field, atol=2e-12)
            else:
                a.require(found == value, label + " " + aid + "/" + field)
        a.require("warm_sum" not in actual[aid], label + " untimed aggregate omits warm_sum")


def reservation_design(plan, primary, banks, root):
    a = Audit()
    a.require(
        plan["schema"] == "bound_storage_confirmation_reservation_v1", "Confirmation reservation schema"
    )
    a.require(
        len(plan["cases"]) == 519 and len(set(map(key, plan["cases"]))) == 519,
        "Exactly 519 unique frozen confirmation pairs",
    )
    a.require(
        not (set(map(key, plan["cases"])) & set(map(key, primary["cases"]))),
        "Confirmation/primary pair disjointness",
    )
    a.require(
        Counter(c["dataset"] for c in plan["cases"]) == {"ltafdb": 237, "shdb-af": 282},
        "Frozen 237/282 dataset split",
    )
    a.require({c["seed"] for c in plan["cases"]} == {321, 322, 323}, "Frozen model seed set")
    arms = {c["id"]: c for c in primary["arms"]}
    expected = {"b48_inflated", "b48_samebank_full64", "b48_inflated_uniform_g64"}
    a.require(
        {c["id"] for c in plan["arms"]} == expected and len(plan["arms"]) == 3,
        "All three frozen confirmation arms",
    )
    for arm in plan["arms"]:
        a.require(arm == arms[arm["id"]], "Confirmation arm unchanged from primary")
    # Reuse the storage-study audit; the reservation is passed unchanged.
    view = dict(plan, schema="bound_storage_inflated_v1", rounding=primary["rounding"])
    design = audit_plan(view, banks, root)
    return (
        dict(
            checks=len(a.checks),
            shared_design=design,
            case_count=519,
            dataset_counts={"ltafdb": 237, "shdb-af": 282},
            overlap=0,
        ),
        view,
    )


def launch_gate(primary_out, primary_plan):
    a = Audit()
    saved = read(primary_out / "summary.json")
    audit = read(primary_out / "independent_check.json")
    a.require(saved["complete"] and saved["plan"] == primary_plan, "Complete frozen primary summary")
    a.require(
        audit["passed"] and audit["complete"] and not audit.get("errors"),
        "Complete passed independent primary audit",
    )
    a.require(
        audit["cases_checked"] == 27 and audit["rows_checked"] == 270, "Primary audit 27 cases/270 rows"
    )
    a.require(len(saved["rows"]) == 270, "Primary summary row count")
    arms = {x["id"] for x in primary_plan["arms"]}
    cases = set(map(key, primary_plan["cases"]))
    a.require(
        {(*key(r), r["id"]) for r in saved["rows"]} == {(*k, aid) for k in cases for aid in arms},
        "Complete primary case/arm memberships",
    )
    counts = {}
    for aid in ["b48_inflated", "b48_inflated_uniform_g64"]:
        rr = [r for r in saved["rows"] if r["id"] == aid]
        cert = sum(r["certified_scored"] for r in rr)
        scored = sum(r["scored_frames"] for r in rr)
        for source in [saved["summary"], audit["aggregates"]]:
            a.require(
                source[aid]["certified_scored"] == cert and source[aid]["scored_frames"] == scored,
                "Primary gate integer counts independently agree " + aid,
            )
        counts[aid] = dict(certified=cert, scored=scored)
    x = counts["b48_inflated"]
    y = counts["b48_inflated_uniform_g64"]
    a.require(
        x["scored"] == y["scored"] and x["certified"] > y["certified"],
        "Frozen strict pooled-coverage improvement launch gate",
    )
    return dict(
        passed=True,
        checks=len(a.checks),
        counts=counts,
        definition="All-scored-frame pooled coverage; strict integer certified-frame improvement, not rounded coverage or case selection.",
    )


def audit_manifest(manifest, plan, banks, a):
    selected_nom = {arm["bank"] for arm in plan["arms"]}
    selected_err = {str(arm["Q"]) for arm in plan["arms"] if arm["Q"]}
    a.require(
        manifest.get("no_timing") is True
        or manifest.get("timing") is False
        or manifest.get("timing_repeats") == 0,
        "Manifest explicitly declares no timing",
    )
    a.require(
        manifest.get("threads", manifest.get("thread_limit")) == 1,
        "Manifest declares single-thread numeric execution",
    )
    a.require(manifest.get("workers") == 4, "Frozen confirmation worker count")
    a.require(
        manifest.get("nominal_banks") == {bid: banks["nominal_banks"][bid] for bid in selected_nom},
        "Manifest complete nominal bank snapshot",
    )
    a.require(
        manifest.get("error_banks") == {bid: banks["error_banks"][bid] for bid in selected_err},
        "Manifest complete error bank snapshot",
    )
    return dict(checks=len(a.checks), workers=4, timing=False, threads=1)


def audit_directory(out, primary_out, root=ROOT, plan_path=None, banks_path=None, allow_partial=False):
    plan = read(plan_path or root / "protocol/bound_storage_confirmation_reservation.json")
    primary = read(root / "protocol/bound_storage_inflated_plan.json")
    banks = read(banks_path or root / "protocol/reset_balance_budget_banks.json")
    a = Audit()
    a.require(read(out / "run_plan.json") == plan, "Saved run plan exactly equals frozen reservation")
    design, view = reservation_design(plan, primary, banks, root)
    gate = launch_gate(primary_out, primary)
    manifest_report = audit_manifest(read(out / "run_manifest.json"), plan, banks, Audit())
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
            report, case_rows = audit_case(
                case, index, view, banks, out, root, timed=False, require_bounds=False, require_metadata=True
            )
            for row in case_rows:
                a.require(
                    row.get("candidate_equal") is True,
                    "Reported same-bank candidate equality agrees with checked arrays",
                )
            reports.append(report)
            rows += case_rows
        except Exception as exc:
            errors.append(dict(**case, error=f"{type(exc).__name__}: {exc}"))
    summary = aggregate_untimed(rows, plan)
    datasets = {
        ds: aggregate_untimed([r for r in rows if r["dataset"] == ds], plan) for ds in ["ltafdb", "shdb-af"]
    }
    if not errors and not missing:
        try:
            saved = read(out / "summary.json")
            a.require(saved["complete"] and saved["plan"] == plan, "Complete final confirmation summary")
            order = lambda r: (*key(r), r["id"])
            a.require(
                sorted(saved["rows"], key=order) == sorted(rows, key=order),
                "Complete top-level rows equal independently audited case rows",
            )
            check_aggregate(saved["summary"], summary, a, "Confirmation")
            a.require(set(saved["by_dataset"]) == set(datasets), "Complete dataset summaries")
            for ds, values in datasets.items():
                check_aggregate(saved["by_dataset"][ds], values, a, ds)
            a.require(
                saved["candidate_equality"] == dict(total_cases=519, passed_cases=519, failed_cases=0),
                "Independent complete same-bank equality count",
            )
        except Exception as exc:
            errors.append({"error": f"{type(exc).__name__}: {exc}"})
    return dict(
        schema="independent_bound_confirmation_audit_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        out=str(out),
        passed=not errors and (not missing or allow_partial),
        complete=not errors and not missing,
        partial_allowed=bool(allow_partial),
        expected_cases=519,
        cases_checked=len(reports),
        expected_rows=1557,
        rows_checked=len(rows),
        design=design,
        launch_gate=gate,
        manifest=manifest_report,
        cases=reports,
        aggregates=summary,
        by_dataset=datasets,
        missing_cases=missing,
        errors=errors,
        limits=[
            "No inference/solver is imported or run. Saved masks/readout, direct-reference agreement, exact ledgers and declared runtime constants/dtypes are checked.",
            "Full positive histories/voltage trajectories are not required or saved; their recurrences and whole-solver directed rounding are not independently established by compact audit.",
            "Runtime dtype JSON reports actual captured array dtypes but is not a retained-array allocation trace.",
            "Untimed confirmation reports no latency or warm_sum; beyond-budget full64 is a precision control.",
            "Recordings/models appeared in historical studies. Confirmation is held apart only from new-provider experiments, with multiple seeds per recording; no independent-patient or virgin holdout claim.",
            "--allow-partial never sets complete=True while reserved cases or final aggregates remain unchecked.",
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--primary-out", type=Path, required=True)
    ap.add_argument("--ecg-root", type=Path, default=ROOT)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--banks", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    try:
        r = audit_directory(
            args.out, args.primary_out, args.ecg_root, args.plan, args.banks, args.allow_partial
        )
    except Exception as exc:
        r = dict(
            schema="independent_bound_confirmation_audit_v1",
            passed=False,
            complete=False,
            errors=[{"error": f"{type(exc).__name__}: {exc}"}],
        )
    target = args.output or args.out / "independent_check.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: r[k] for k in ["passed", "complete", "errors"]}))
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
