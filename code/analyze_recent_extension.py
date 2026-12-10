"""Summaries of the seven-configuration study on the diagnostic pairs and on BUT CGM."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def casekey(r):
    return (r["dataset"], str(r["record"]), int(r["seed"]))


def rowkey(r):
    return (*casekey(r), r["id"])


def median(values):
    return float(statistics.median(values)) if values else None


def valid_row(row, arm):
    for k, v in arm.items():
        if row.get(k) != v:
            raise ValueError(f"Frozen arm mismatch {rowkey(row)} {k}")
    n = int(row["scored_frames"])
    c = int(row["certified_scored"])
    if n <= 0 or not 0 <= c <= n:
        raise ValueError("Invalid certification counts")
    if abs(float(row["coverage"]) - c / n) > 2e-14:
        raise ValueError("Saved coverage/count mismatch")
    if "warm_times" in row:
        values = row["warm_times"]
        if not values or any(not 0 < float(x) < float("inf") for x in values):
            raise ValueError("Invalid warm times")
        if abs(float(row["warm_median"]) - median(values)) > 1e-12:
            raise ValueError("Warm median mismatch")
    elif "warm_median" in row:
        raise ValueError("Warm median without saved samples")


def summarize(rows, arms, repeats):
    result = {}
    for aid, arm in arms.items():
        rr = [r for r in rows if r["id"] == aid]
        if not rr:
            continue
        n = sum(int(r["scored_frames"]) for r in rr)
        c = sum(int(r["certified_scored"]) for r in rr)
        timed = [r for r in rr if "warm_times" in r and len(r["warm_times"]) == repeats and repeats > 0]
        perpair = [float(r["warm_median"]) for r in timed]
        result[aid] = dict(
            **arm,
            pairs=len(rr),
            scored_frames=n,
            certified_scored=c,
            uncertified_scored=n - c,
            coverage=c / n,
            full_pairs=sum(r["scored_frames"] == r["certified_scored"] for r in rr),
            wrong=sum(int(r["wrong"]) for r in rr),
            internal_wrong=sum(int(r.get("internal_wrong", 0)) for r in rr),
            uncertain=sum(int(r["uncertain"]) for r in rr),
            spike_differences=sum(int(r["spike_differences"]) for r in rr),
            alarm_differences=sum(int(r["alarm_differences"]) for r in rr),
            max_excess=max(float(r["max_excess"]) for r in rr),
            timing=dict(
                planned_repeats=repeats,
                timed_pairs=len(timed),
                complete=(len(timed) == len(rr)) if repeats else None,
                median_pair_warm_seconds=median(perpair),
                sum_pair_warm_medians_seconds=sum(perpair) if perpair else None,
                median_all_saved_warm_seconds=median([float(t) for r in timed for t in r["warm_times"]]),
                scope="Per-pair warm medians; sums describe full study; untimed values remain null",
            ),
        )
    return result


def paired(rows, arms, repeats):
    indexed = {rowkey(r): r for r in rows}
    result = []
    for left, right in itertools.combinations(arms, 2):
        keys = sorted(
            {casekey(r) for r in rows if r["id"] == left} & {casekey(r) for r in rows if r["id"] == right}
        )
        if not keys:
            continue
        details = []
        timed = []
        for key in keys:
            a = indexed[(*key, left)]
            b = indexed[(*key, right)]
            if a["scored_frames"] != b["scored_frames"]:
                raise ValueError("Paired scoring denominator mismatch")
            d = int(a["certified_scored"]) - int(b["certified_scored"])
            details.append(
                dict(
                    dataset=key[0],
                    record=key[1],
                    seed=key[2],
                    scored_frames=a["scored_frames"],
                    left_certified=a["certified_scored"],
                    right_certified=b["certified_scored"],
                    certified_difference=d,
                    coverage_difference_pp=100 * d / a["scored_frames"],
                )
            )
            if repeats > 0 and all(len(r.get("warm_times", [])) == repeats for r in (a, b)):
                timed.append((float(a["warm_median"]), float(b["warm_median"])))
        n = sum(d["scored_frames"] for d in details)
        delta = sum(d["certified_difference"] for d in details)
        result.append(
            dict(
                left=left,
                right=right,
                same_nominal_bank=arms[left]["bank"] == arms[right]["bank"],
                pairs=len(keys),
                scored_frames=n,
                certified_difference=delta,
                coverage_difference_pp=100 * delta / n,
                left_gains=sum(d["certified_difference"] > 0 for d in details),
                left_losses=sum(d["certified_difference"] < 0 for d in details),
                ties=sum(d["certified_difference"] == 0 for d in details),
                timing_paired_count=len(timed),
                median_left_over_right_warm_ratio=median([a / b for a, b in timed]),
                sum_left_over_right_warm_ratio=(
                    sum(a for a, b in timed) / sum(b for a, b in timed) if timed else None
                ),
                per_pair=details,
                scope="Paired certified counts; compact summaries cannot establish equality of frame-level certificate masks",
            )
        )
    return result


def load_study(folder):
    top_path = folder / "summary.json"
    if not folder.exists() or not top_path.exists():
        return dict(available=False, path=str(folder), reason="No fetched top-level summary")
    top = read(top_path)
    if top.get("schema") != "recent_extension_results_v1":
        raise ValueError("Unexpected results schema " + str(top.get("schema")))
    plan = top["plan"]
    if plan["schema"] != "recent_extension_v1":
        raise ValueError("Unexpected plan schema")
    arms = {a["id"]: a for a in plan["arms"]}
    expected = {(c["dataset"], str(c["record"]), int(c["seed"])) for c in plan["cases"]}
    rows = {}
    for row in top["rows"]:
        key = rowkey(row)
        if key in rows:
            raise ValueError("Duplicate top-level row")
        rows[key] = row
    # Per-case files can hold newer timings than summary.json.
    refreshed = []
    for case in plan["cases"]:
        path = folder / case["dataset"] / str(case["seed"]) / str(case["record"]) / "summary.json"
        if not path.exists():
            continue
        saved = read(path)
        if saved.get("complete") is not True:
            continue
        for row in saved["rows"]:
            key = rowkey(row)
            if casekey(row) != (case["dataset"], str(case["record"]), int(case["seed"])):
                raise ValueError("Case file identity mismatch")
            if key in rows:
                immutable = lambda r: {k: v for k, v in r.items() if k not in {"warm_times", "warm_median"}}
                if immutable(rows[key]) != immutable(row):
                    raise ValueError("Case/top inference rows conflict")
            rows[key] = row
        refreshed.append(str(path))
    rows = sorted(rows.values(), key=rowkey)
    for row in rows:
        if casekey(row) not in expected or row["id"] not in arms:
            raise ValueError("Unplanned row")
        valid_row(row, arms[row["id"]])
    repeats = int(plan.get("timing_repeats", 0))
    complete = len(rows) == len(expected) * len(arms)
    timing_complete = (
        (complete and all(len(r.get("warm_times", [])) == repeats for r in rows)) if repeats else None
    )
    summary = summarize(rows, arms, repeats)
    # Check the inference counts of summary.json; timings may come from per-case files.
    for aid, values in summary.items():
        original = [r for r in top["rows"] if r["id"] == aid]
        if len(original) != values["pairs"]:
            continue
        saved = top.get("summary", {}).get(aid, {})
        for key in ("pairs", "scored_frames", "certified_scored", "full_pairs"):
            if key in saved and saved[key] != values[key]:
                raise ValueError("Top aggregate inconsistent " + aid + "/" + key)
    datasets = {
        ds: summarize([r for r in rows if r["dataset"] == ds], arms, repeats)
        for ds in sorted({r["dataset"] for r in rows})
    }
    records = {}
    for ds, rec in sorted({(r["dataset"], r["record"]) for r in rows}):
        rr = [r for r in rows if r["dataset"] == ds and r["record"] == rec]
        records[ds + "/" + rec] = dict(arms=summarize(rr, arms, repeats), paired=paired(rr, arms, repeats))
    return dict(
        available=True,
        path=str(folder),
        source_updated_utc=top.get("updated_utc"),
        source_complete=bool(top.get("complete")),
        source_inference_complete=top.get("inference_complete"),
        computed_inference_complete=complete,
        planned_cases=len(expected),
        observed_rows=len(rows),
        planned_rows=len(expected) * len(arms),
        timing_planned_repeats=repeats,
        computed_timing_complete=timing_complete,
        refreshed_case_files=refreshed,
        arms=summary,
        datasets=datasets,
        records=records,
        dataset_paired={
            ds: paired([r for r in rows if r["dataset"] == ds], arms, repeats) for ds in datasets
        },
        paired=paired(rows, arms, repeats),
        rows=rows,
        interpretation=(
            "BUT-CGM numerical-reference agreement only; no AF ground truth or accuracy"
            if "but-cgm" in datasets
            else "Historical 27-pair methods comparison; no newly unseen-patient claim"
        ),
    )


def report(studies):
    lines = [
        "# Extension studies",
        "",
        "Rates are pooled over scored frames. BUT CGM has no AF labels, so agreement is with the numerical reference only. Missing timings are left empty.",
        "",
    ]
    for name, study in studies.items():
        lines += ["## " + name, ""]
        if not study["available"]:
            lines += ["No local results: " + study["reason"] + ".", ""]
            continue
        timing = (
            "untimed"
            if not study["timing_planned_repeats"]
            else ("timing complete" if study["computed_timing_complete"] else "timing incomplete")
        )
        lines += [
            f"Inference {'complete' if study['computed_inference_complete'] else 'incomplete'}; {timing}. Rows read: {study['observed_rows']}/{study['planned_rows']}.",
            "",
            "| Arm | Certified/scored | Coverage | Complete pairs | Bytes | Within cap | Median warm time per pair (s) | Timed pairs |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for aid, a in study["arms"].items():
            t = a["timing"]
            value = "n/a" if t["median_pair_warm_seconds"] is None else f"{t['median_pair_warm_seconds']:.6f}"
            lines.append(
                f"| {aid} | {a['certified_scored']:,}/{a['scored_frames']:,} | {100*a['coverage']:.6f}% | {a['full_pairs']}/{a['pairs']} | {a['bytes']:,} | {'yes' if a['eligible'] and a['bytes']<=a['budget'] else 'no (control)'} | {value} | {t['timed_pairs']}/{a['pairs']} |"
            )
        lines += ["", "Paired differences (left minus right):", ""]
        for p in study["paired"]:
            if p["left"] == "b48_inflated" or (p["left"].startswith("logquad") and p["same_nominal_bank"]):
                lines.append(
                    f"- {p['left']} vs {p['right']}: {p['certified_difference']:+,} frames, {p['coverage_difference_pp']:+.6f} pp; gains/losses/ties {p['left_gains']}/{p['left_losses']}/{p['ties']}."
                )
        lines += ["", "By dataset:", ""]
        for ds, aa in study["datasets"].items():
            lines.append(
                "- "
                + ds
                + ": "
                + "; ".join(
                    f"{aid} {100*a['coverage']:.6f}% ({a['full_pairs']}/{a['pairs']} complete)"
                    for aid, a in aa.items()
                )
                + "."
            )
        but = {k: v for k, v in study["records"].items() if k.startswith("but-cgm/")}
        if but:
            lines += ["", "BUT CGM by recording (three models pooled):", ""]
            for rec, value in but.items():
                lines.append(
                    "- "
                    + rec
                    + ": "
                    + "; ".join(
                        f"{aid} {100*a['coverage']:.6f}% ({a['full_pairs']}/{a['pairs']})"
                        for aid, a in value["arms"].items()
                    )
                    + "."
                )
        wrong = sum(a["wrong"] for a in study["arms"].values())
        internal = sum(a["internal_wrong"] for a in study["arms"].values())
        lines += ["", f"Wrongly certified in saved results: alarms {wrong}, internal spikes {internal}.", ""]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=Path, default=ROOT / "results/recent_methods_v1")
    p.add_argument("--external", type=Path, default=ROOT / "results/recent_external_v1")
    p.add_argument("--output", type=Path, default=ROOT / "results/recent_extension_analysis.json")
    p.add_argument("--report", type=Path, default=ROOT / "results/recent_extension_analysis.md")
    args = p.parse_args()
    studies = dict(recent_methods_v1=load_study(args.methods), recent_external_v1=load_study(args.external))
    result = dict(
        schema="recent_extension_analysis_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        studies=studies,
        scope="Read-only analysis of saved summaries and optional fresher case summaries; original experiment records are preserved.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.report.write_text(report(studies), encoding="utf-8")
    print(
        json.dumps(
            dict(
                json=str(args.output),
                report=str(args.report),
                studies={
                    k: dict(
                        available=v["available"],
                        inference_complete=v.get("computed_inference_complete"),
                        timing_complete=v.get("computed_timing_complete"),
                    )
                    for k, v in studies.items()
                },
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
