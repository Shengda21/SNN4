"""Audit the saved outputs of run_sparse_fine.py.

  python code/check_sparse_fine.py --out results/sparse_fine_v1
"""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from check_reset_balance_budget import Audit, check_bank, context, readout
from check_reset_balance_results import mean3, _load

ROOT = Path(__file__).resolve().parents[1]
TOL = 5e-11
LIMITS = [
    "Compact arrays omit voltage/error_pre/error_post/fine states: fine-E recurrence and pre/post voltage containment cannot be audited.",
    "Calibration stores aggregated scores and record summaries, not coarse/teacher arrays: AFDB score generation cannot be independently recomputed.",
    "Frozen selection provenance is checked against the plan and saved scores; file timestamps do not independently prove historical freeze order.",
    "Direct-reference containment here means saved logit and smoothed-probability intervals plus decided-spike equality; it is not a directed-rounding proof.",
    "The 27 evaluation pairs were previously viewed; this is exploratory historical reuse, not virgin holdout.",
    "Warm timings are saved descriptive measurements; the checker does not establish isolated machine load.",
]


def packed(data, key):
    shape = tuple(int(x) for x in data["spike_shape"])
    if len(shape) != 2 or min(shape) < 1:
        raise AssertionError("Invalid packed spike shape")
    raw = np.asarray(data[key])
    count = int(np.prod(shape))
    if raw.dtype != np.uint8 or raw.ndim != 1 or len(raw) != (count + 7) // 8:
        raise AssertionError("Invalid packed array length/type: " + key)
    bits = np.unpackbits(raw, bitorder=str(np.asarray(data.get("spike_bitorder", "little")).item()))
    if np.any(bits[count:]):
        raise AssertionError("Nonzero packed padding bits")
    return bits[:count].reshape(shape).astype(bool)


def rank(score, impact):
    return np.lexsort((np.arange(len(score)), -np.asarray(impact), -np.asarray(score))).tolist()


def ledger(nominal, error, d, m, groups, slots):
    k = len(nominal["weights"])
    w = int(nominal["recent"])
    q = len(error["weights"]) if slots else 0
    state = 8 * ((k + w) * d + 2 * d + 3 * m)
    if groups:
        state += 8 * (k * groups + 2 * groups + d)
    extra = 8 * q * slots + 16 * q + 8 * slots
    return dict(
        state_bytes=state + 8 * q * slots + 8 * slots,
        kernel_bytes=8 * (w + 2 * k + m) + 16 * q,
        extra_numeric_bytes=extra,
        numeric_bytes=state + 8 * (w + 2 * k + m) + 96 + extra,
    )


def audit_selection(plan, frozen, banks, root):
    a = Audit()
    a.require(frozen["plan"] == plan, "Selection embeds exact frozen plan")
    a.require(frozen["schema"] == "sparse_fine_selection_v1", "Selection schema")
    a.require(bool(frozen.get("frozen_utc")), "Selection freeze time recorded")
    records = plan["calibration_records"]
    a.require(
        len(records) == len(set(records)) and len(records) > 0, "Unique nonempty AFDB calibration records"
    )
    configs = {c["id"]: c for c in plan["configs"]}
    a.require(len(configs) == len(plan["configs"]), "Unique deployment configuration ids")
    expected = {f"{seed}/{cfg}" for seed in plan["seeds"] for cfg in configs}
    a.require(
        set(frozen["selection"]) == expected, "All and only planned calibration/model/config selections"
    )
    details = []
    bank_reports = {}
    numerical_notes = []
    for seed in plan["seeds"]:
        model = _load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz")
        impact = abs(np.asarray(model["head"]).reshape(64, -1)).sum(1)
        for cid, cfg in configs.items():
            sel = frozen["selection"][f"{seed}/{cid}"]
            Q = int(cfg["Q"])
            S = int(cfg["S"])
            a.require(sel["seed"] == seed and sel["config"] == cfg, "Selection model/config identity")
            a.require(
                [r["record"] for r in sel["calibration"]] == records, "AFDB calibration record identity/order"
            )
            for row in sel["calibration"]:
                a.require(
                    row["frames"] > 0 and 0 <= row["coarse_coverage"] <= row["fine_coverage"] <= 1,
                    "Calibration teacher summary inclusion and ranges",
                )
                a.require(0 <= row["uncertain"] <= row["frames"] * 64, "Calibration unknown summary range")
            for key in ("unknown_count", "reducible_count", "decision_deficit", "logit_width"):
                score = np.asarray(sel["scores"][key], float)
                a.require(
                    score.shape == (64,) and np.all(np.isfinite(score)), "Finite calibration score " + key
                )
                a.require(np.all(score >= -TOL), "Nonnegative calibration score " + key)
                actual = sel["rankings"][key]
                expected_order = rank(score, impact)
                a.require(sorted(actual) == list(range(64)), "Calibration ranking permutation " + key)
                if actual != expected_order:
                    # The runner ranks sums but persists their averages. A
                    # division can merge adjacent floating-point score values.
                    a.require(
                        [d for d in actual if score[d] == 0.0]
                        == [d for d in expected_order if score[d] == 0.0],
                        "Exact-zero score ties follow head/ID " + key,
                    )
                    order = np.asarray(actual)
                    left = score[order[:-1]]
                    right = score[order[1:]]
                    margin = (
                        8
                        * np.finfo(float).eps
                        * np.maximum(np.maximum(abs(left), abs(right)), np.finfo(float).tiny)
                    )
                    a.require(
                        np.all(right - left <= margin),
                        "Rank score order within average-storage rounding " + key,
                    )
                    numerical_notes.append(
                        dict(
                            seed=seed,
                            config=cid,
                            score=key,
                            rank_average_rounding=True,
                            explanation="Saved ranks use score sums; persisted averaged scores cannot always resolve adjacent-ulp ties. Frozen prefixes are still checked exactly.",
                        )
                    )
                else:
                    a.require(True, "Score/head/ID rank " + key)
            unknown = np.asarray(sel["scores"]["unknown_count"])
            a.close(
                unknown.sum(),
                np.mean([r["uncertain"] / r["frames"] for r in sel["calibration"]]),
                "Unknown-score sum matches equal-record calibration counts",
                atol=2e-12,
            )
            a.require(np.all(unknown <= 1 + TOL), "Unknown-frequency score range")
            reducible = np.asarray(sel["scores"]["reducible_count"])
            a.require(np.all(reducible <= unknown + TOL), "Reducible counts bounded by coarse unknown counts")
            a.require(
                np.all(np.asarray(sel["scores"]["logit_width"]) <= impact + TOL),
                "Width-reduction score bounded by per-neuron readout impact",
            )
            decision = np.asarray(sel["scores"]["decision_deficit"])
            noise_ids = np.flatnonzero((reducible == 0) & (decision > 0))
            if len(noise_ids):
                chosen = sel["selections"]["decision_deficit"]
                selected_positive = [float(decision[d]) for d in chosen if decision[d] > 0]
                numerical_notes.append(
                    dict(
                        seed=seed,
                        config=cid,
                        positive_score_without_reducible_events=noise_ids.tolist(),
                        maximum_score=float(np.max(decision[noise_ids])),
                        selected_without_reducible_events=sorted(set(chosen) & set(noise_ids.tolist())),
                        minimum_selected_positive_score=min(selected_positive) if selected_positive else None,
                        explanation="Old scalar sigmoid versus scipy expit may produce tiny positive deficit differences even with zero reducible events; do not count this as mechanism evidence.",
                    )
                )
            a.require(
                sel["rankings"]["head"] == rank(impact, impact), "Head-only rank from frozen effective head"
            )
            a.require(
                sel["rankings"]["spread"] == np.argsort((np.arange(64) * 37) % 64).tolist(),
                "Fixed spread rank",
            )
            for rs in plan["random_seeds"]:
                a.require(
                    sel["rankings"][f"random_{rs}"]
                    == np.random.default_rng(rs + seed).permutation(64).tolist(),
                    "Fixed random rank " + str(rs),
                )
            for policy in plan["policies"]:
                order = sel["rankings"][policy]
                ids = sel["selections"][policy]
                a.require(sorted(order) == list(range(64)), "Full neuron ranking " + policy)
                a.require(
                    ids == sorted(order[:S]) and len(ids) == S, "Frozen sorted selected prefix " + policy
                )
            nominal = banks["nominal_banks"][cfg["nominal_bank_id"]]
            error = banks["error_banks"][str(Q)]
            a.require(len(error["weights"]) == Q, "Error bank actual Q")
            for bid, bank, recent in [(cfg["nominal_bank_id"], nominal, 8), ("error_" + str(Q), error, 0)]:
                if bid not in bank_reports:
                    bank_reports[bid] = check_bank(bank, recent=recent, alpha=float(model["alpha"]))
            cost = ledger(nominal, error, 64, len(model["taus"]), 32, S)
            a.require(cost["numeric_bytes"] <= cfg["budget"], "Sparse deployment within budget")
            more = ledger(nominal, error, 64, len(model["taus"]), cfg["extra_groups"], 0)
            a.require(more["numeric_bytes"] <= cfg["budget"], "Stronger group control within budget")
            details.append(dict(seed=seed, config=cid, ledger=cost, group_control_ledger=more))
    return dict(
        checks=len(a.checks),
        deployments=details,
        bank_checks=bank_reports,
        numerical_notes=numerical_notes,
        scope="Selection consistency and AFDB-only planned provenance; aggregated score sources not independently replayed",
    )


def verify_readout(data, c, reference, a):
    spikes = packed(data, "spikes_packed")
    known = packed(data, "internal_certified_packed")
    n, d = spikes.shape
    a.require(
        known.shape == spikes.shape and c["mask"].shape == (n,) and d == c["d"], "Array/model/features shape"
    )
    a.require(np.array_equal(data["scored_mask"], c["mask"]), "Scored mask from original features")
    a.close(data["probability_threshold"], c["threshold"], "Model probability threshold", atol=0.0)
    z, lo, hi = readout(spikes, known, c)
    gap = max(
        a.close(data[k], v, "Rebuilt " + k, atol=TOL, rtol=2e-13)
        for k, v in [("logit", z), ("logit_lower", lo), ("logit_upper", hi)]
    )
    saved_z = np.asarray(data["logit"])
    saved_lo = np.asarray(data["logit_lower"])
    saved_hi = np.asarray(data["logit_upper"])
    a.require(
        np.all(saved_lo <= saved_z + TOL) and np.all(saved_z <= saved_hi + TOL),
        "Candidate contained by own intervals",
    )
    sl, su = mean3(expit(saved_lo)), mean3(expit(saved_hi))
    score = mean3(expit(saved_z))
    a.close(data["alarm_score_lower"], sl, "Rebuilt lower sigmoid/mean3 score")
    a.close(data["alarm_score_upper"], su, "Rebuilt upper sigmoid/mean3 score")
    alarm = np.asarray(data["alarm"], bool)
    cert = np.asarray(data["alarm_certified"], bool)
    a.require(np.array_equal(alarm, score >= c["threshold"]), "Candidate alarm comparator")
    expected = (sl >= c["threshold"]) | (su < c["threshold"])
    a.require(np.array_equal(cert, expected), "Output certification from saved intervals")
    rz = np.asarray(reference["logit"])
    rs = packed(reference, "spikes_packed")
    a.require(rs.shape == spikes.shape and rz.shape == (n,), "Direct reference dimensions")
    reference_score = mean3(expit(rz))
    ra = np.asarray(reference["alarm"], bool)
    a.require(
        np.array_equal(ra, reference_score >= c["threshold"]), "Direct reference alarm/readout consistency"
    )
    reference_z, _, _ = readout(rs, np.ones_like(rs), c)
    a.close(rz, reference_z, "Direct reference readout from reference spikes", atol=TOL, rtol=2e-13)
    a.require(not np.any(known & (spikes != rs)), "All internally decided spikes equal direct reference")
    excess = float(
        max(
            0.0,
            np.max(saved_lo - rz),
            np.max(rz - saved_hi),
            np.max(sl - reference_score),
            np.max(reference_score - su),
        )
    )
    a.require(excess <= TOL, "Direct reference logit/score containment")
    wrong = int(np.sum(cert & (alarm != ra)))
    a.require(wrong == 0, "Zero incorrect output certificates on all frames")
    mask = c["mask"]
    a.require(mask.sum() > 0, "Positive scored sample count")
    values = dict(
        frames=n,
        scored_frames=int(mask.sum()),
        certified_scored=int(np.sum(mask & cert)),
        coverage=float(np.mean(cert[mask])),
        uncertain=int(np.sum(~known)),
        wrong=wrong,
        max_excess=excess,
        actual_spike_differences=int(np.sum(spikes != rs)),
        actual_alarm_differences=int(np.sum(mask & (alarm != ra))),
    )
    return spikes, known, values, gap


def check_metrics(row, values, a):
    for key, value in values.items():
        if key in ("coverage", "max_excess"):
            a.close(row[key], value, "Saved metric " + key, atol=2e-14)
        else:
            a.require(row[key] == value, "Saved metric " + key)
    times = np.asarray(row["warm_times"], float)
    a.require(np.all(np.isfinite(times)) and np.all(times > 0), "Positive finite descriptive warm times")
    a.close(row["warm_median"], np.median(times), "Saved timing median", atol=0.0)


def audit_case(case, plan, frozen, banks, out, root):
    ds, rec, seed = case["dataset"], case["record"], case["seed"]
    dest = out / "evaluation" / ds / str(seed) / rec
    saved = json.loads((dest / "summary.json").read_text())
    a = Audit()
    a.require(saved["complete"] is True, "Case marked complete")
    rows = saved["rows"]
    cfgs = {v["id"]: v for v in plan["configs"]}
    expected = {
        (cfg, policy) for cfg in cfgs for policy in ["uniform_g32", "uniform_more_groups"] + plan["policies"]
    }
    a.require(
        {(r["config"], r["policy"]) for r in rows} == expected and len(rows) == len(expected),
        "Exactly planned rows, no duplicates",
    )
    model = _load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz")
    features = _load(root / f"data/features/{ds}/{rec}.npz")
    reference = _load(root / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz")
    c = context(model, features, reference)
    reports = []
    for cid, cfg in cfgs.items():
        baseline = _load(dest / f"{cid}__uniform_g32.npz")
        bs = packed(baseline, "spikes_packed")
        bk = packed(baseline, "internal_certified_packed")
        bcert = np.asarray(baseline["alarm_certified"], bool)
        nominal = banks["nominal_banks"][cfg["nominal_bank_id"]]
        error = banks["error_banks"][str(cfg["Q"])]
        partial_teacher = np.zeros_like(bk)
        observed = np.zeros(c["d"], bool)
        teacher = None
        for name in ("teacher_all", "all_fine", "teacher"):
            path = dest / f"{cid}__{name}.npz"
            if path.exists():
                teacher = _load(path)
                a.require(
                    np.array_equal(packed(teacher, "spikes_packed"), bs),
                    "Optional teacher candidate identity",
                )
                teacher = packed(teacher, "internal_certified_packed")
                break
        for row in [r for r in rows if r["config"] == cid]:
            policy = row["policy"]
            is_uniform = policy.startswith("uniform")
            ids = [] if is_uniform else frozen["selection"][f"{seed}/{cid}"]["selections"][policy]
            groups = cfg["extra_groups"] if policy == "uniform_more_groups" else 32
            a.require(all(row[k] == v for k, v in case.items()), "Case/stratum identity")
            a.require(
                row["selected_ids"] == ids and row["groups"] == groups, "Actual row matches frozen ids/groups"
            )
            cost = ledger(nominal, error, c["d"], c["m"], groups, len(ids))
            a.require(
                row["numeric_bytes"] == cost["numeric_bytes"] <= cfg["budget"],
                "Exact deployment cost and cap",
            )
            data = _load(dest / f"{cid}__{policy}.npz")
            before = len(a.checks)
            spikes, known, values, gap = verify_readout(data, c, reference, a)
            for key in ("spikes_packed", "logit", "alarm"):
                a.require(np.array_equal(data[key], baseline[key]), "Bitwise same-candidate " + key)
            a.require(np.array_equal(spikes, bs), "Unpacked same candidate")
            cert = np.asarray(data["alarm_certified"], bool)
            mask = c["mask"]
            values.update(
                lost_from_g32=int(np.sum(bcert & ~cert)), gained_from_g32=int(np.sum(mask & ~bcert & cert))
            )
            if not is_uniform:
                selected = np.zeros(c["d"], bool)
                selected[ids] = True
                a.require(
                    np.array_equal(known[:, ~selected], bk[:, ~selected]), "Unselected neurons exactly coarse"
                )
                a.require(not np.any(bk & ~known), "Selected internal mask contains coarse mask")
                a.require(not np.any(bcert & ~cert), "Sparse output certificate contains G32")
                a.require(
                    np.all(data["logit_lower"] >= baseline["logit_lower"] - TOL)
                    and np.all(data["logit_upper"] <= baseline["logit_upper"] + TOL),
                    "Sparse logit interval nesting",
                )
                a.require(
                    np.all(data["alarm_score_lower"] >= baseline["alarm_score_lower"] - TOL)
                    and np.all(data["alarm_score_upper"] <= baseline["alarm_score_upper"] + TOL),
                    "Sparse probability interval nesting",
                )
                shared = selected & observed
                a.require(
                    np.array_equal(known[:, shared], partial_teacher[:, shared]),
                    "Same selected-neuron fine mask across allocation policies",
                )
                partial_teacher[:, selected] = known[:, selected]
                observed |= selected
                if teacher is not None:
                    a.require(
                        np.array_equal(known[:, selected], teacher[:, selected]),
                        "Selected neurons equal saved all-fine teacher",
                    )
            a.require(len(row["warm_times"]) == plan["timing_repeats"], "Planned timing repetitions")
            check_metrics(row, values, a)
            reports.append(
                dict(
                    config=cid,
                    policy=policy,
                    checks=len(a.checks) - before,
                    ledger=cost,
                    readout_max_error=gap,
                    metrics=values,
                    teacher_available=teacher is not None,
                )
            )
    return dict(**case, passed=True, checks=len(a.checks), rows=reports), rows


def aggregates(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["config"] + "/" + row["policy"], []).append(row)
    result = {}
    for key, rr in groups.items():
        scored = sum(r["scored_frames"] for r in rr)
        cert = sum(r["certified_scored"] for r in rr)
        result[key] = dict(
            pairs=len(rr),
            scored=scored,
            certified=cert,
            coverage=cert / scored,
            full_pairs=sum(r["certified_scored"] == r["scored_frames"] for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            gain=sum(r["gained_from_g32"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            numeric_bytes=sorted({r["numeric_bytes"] for r in rr}),
            warm_sum=sum(r["warm_median"] for r in rr),
        )
    return result


def audit_directory(out, root=ROOT, plan_path=None, banks_path=None, allow_partial=False):
    plan = json.loads((plan_path or root / "protocol/sparse_fine_plan.json").read_text())
    banks = json.loads((banks_path or root / "protocol/reset_balance_budget_banks.json").read_text())
    frozen = json.loads((out / "selection.json").read_text())
    selection = audit_selection(plan, frozen, banks, root)
    reports = []
    rows = []
    missing = []
    errors = []
    for case in plan["evaluation_cases"]:
        path = out / "evaluation" / case["dataset"] / str(case["seed"]) / case["record"] / "summary.json"
        if not path.exists():
            missing.append(case)
            continue
        try:
            report, case_rows = audit_case(case, plan, frozen, banks, out, root)
            reports.append(report)
            rows += case_rows
        except Exception as exc:
            errors.append(dict(**case, error=f"{type(exc).__name__}: {exc}"))
    result = aggregates(rows) if rows else {}
    summary_checks = 0
    if (out / "summary.json").exists() and not missing and not errors:
        saved = json.loads((out / "summary.json").read_text())
        a = Audit()
        a.require(saved["complete"] is True and saved["plan"] == plan, "Complete summary frozen plan")
        key = lambda r: (r["dataset"], r["record"], r["seed"], r["config"], r["policy"])
        a.require(
            sorted(saved["rows"], key=key) == sorted(rows, key=key),
            "Top summary rows equal audited case rows",
        )
        a.require(set(saved["summary"]) == set(result), "Top aggregate arms")
        for arm, values in result.items():
            for field, value in values.items():
                if isinstance(value, float):
                    a.close(
                        saved["summary"][arm][field], value, "Top aggregate " + arm + "/" + field, atol=2e-12
                    )
                else:
                    a.require(saved["summary"][arm][field] == value, "Top aggregate " + arm + "/" + field)
        summary_checks = len(a.checks)
    elif not missing and not errors:
        errors.append({"error": "Missing top-level complete summary.json"})
    return dict(
        schema="independent_sparse_fine_audit_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        out=str(out),
        complete=not missing and not errors,
        passed=not errors and (not missing or allow_partial),
        selection=selection,
        cases_checked=len(reports),
        expected_cases=len(plan["evaluation_cases"]),
        rows_checked=len(rows),
        summary_checks=summary_checks,
        missing_cases=missing,
        errors=errors,
        aggregates=result,
        cases=reports,
        limits=LIMITS,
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
            schema="independent_sparse_fine_audit_v1",
            passed=False,
            complete=False,
            errors=[{"error": f"{type(exc).__name__}: {exc}"}],
            limits=LIMITS,
        )
    target = args.output or args.out / "independent_check.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: r[k] for k in ("passed", "complete", "errors")}))
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
