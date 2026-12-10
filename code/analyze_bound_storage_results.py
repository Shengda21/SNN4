"""Pooled coverage, paired differences and record-cluster bootstrap intervals for the diagnostic and reserved storage studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 5000
SEED = 20261208
PRIMARY_COMPARISONS = [
    ("b32_inflated", "b32_inflated_uniform_g32", "compressed_uniform_g32"),
    ("b32_inflated", "b32_inflated_uniform_g64", "compressed_uniform_g64"),
    ("b48_inflated", "b48_inflated_uniform_g64", "compressed_uniform_g64"),
    ("b48_inflated_q16", "b48_inflated_uniform_g64", "q16_sensitivity"),
]
SAME_BANK_COMPARISONS = [
    ("b32_inflated", "b32_samebank_full64", "same_bank_float64"),
    ("b48_inflated", "b48_samebank_full64", "same_bank_float64"),
]


def case_key(row):
    return str(row["dataset"]), str(row["record"]), int(row["seed"])


def relative(path):
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path.name


def read_study(path, protocol, optional=False):
    plan = json.loads(protocol.read_text(encoding="utf-8"))
    expected_cases = {case_key(r) for r in plan["cases"]}
    configs = {str(r["id"]): r for r in plan["arms"]}
    expected_arms = set(configs)
    if not path.exists():
        if not optional:
            raise FileNotFoundError(path)
        return dict(
            source=relative(path),
            status="missing",
            complete=False,
            expected_pairs=len(expected_cases),
            expected_arms=sorted(expected_arms),
            rows=[],
            arms={},
            per_dataset={},
            comparisons=[],
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}: rows must be a list")
    identities = set()
    normalized = []
    for original in rows:
        r = dict(original)
        r["id"] = str(r.get("id", r.get("arm_id", "")))
        key = case_key(r)
        if key not in expected_cases or r["id"] not in expected_arms:
            raise ValueError(f'Unexpected case/arm: {key}, {r["id"]}')
        identity = key + (r["id"],)
        if identity in identities:
            raise ValueError(f"Duplicate saved row: {identity}")
        identities.add(identity)
        r["scored_frames"] = int(r["scored_frames"])
        r["certified_scored"] = int(r["certified_scored"])
        if not (0 < r["scored_frames"] and 0 <= r["certified_scored"] <= r["scored_frames"]):
            raise ValueError(f"Invalid counts: {identity}")
        r["bytes"] = int(r.get("bytes", r.get("numeric_bytes", 0)))
        if r["bytes"] <= 0:
            raise ValueError(f"Missing counted bytes: {identity}")
        cfg = configs[r["id"]]
        if r["bytes"] != int(cfg["bytes"]):
            raise ValueError(f"Saved/frozen byte ledger mismatch: {identity}")
        for field in ("budget", "eligible"):
            if field in r and r[field] != cfg[field]:
                raise ValueError(f"Saved/frozen {field} mismatch: {identity}")
            r[field] = cfg[field]
        coverage = r["certified_scored"] / r["scored_frames"]
        if "coverage" in r and abs(float(r["coverage"]) - coverage) > 5e-15:
            raise ValueError(f"Saved coverage/count mismatch: {identity}")
        r["coverage"] = coverage
        if "warm_median" in r:
            r["warm_median"] = float(r["warm_median"])
            if not np.isfinite(r["warm_median"]) or r["warm_median"] < 0:
                raise ValueError(f"Invalid warm median: {identity}")
        normalized.append(r)
    required = {key + (arm,) for key in expected_cases for arm in expected_arms}
    missing = required - identities
    complete = not missing and data.get("complete", True) is not False
    if data.get("complete") is True and missing:
        raise ValueError(f"{path.name}: declared complete but missing {len(missing)} rows")
    return dict(
        source=relative(path),
        protocol=relative(protocol),
        status="complete" if complete else "partial",
        complete=complete,
        source_complete_flag=data.get("complete"),
        expected_pairs=len(expected_cases),
        observed_pairs=len({case_key(r) for r in normalized}),
        expected_arms=sorted(expected_arms),
        missing_rows=len(missing),
        rows=normalized,
    )


def aggregate(rows):
    result = {}
    for arm in sorted({r["id"] for r in rows}):
        rr = [r for r in rows if r["id"] == arm]
        counts = sum(r["scored_frames"] for r in rr)
        cert = sum(r["certified_scored"] for r in rr)
        byte_set = sorted({r["bytes"] for r in rr})
        if len(byte_set) != 1:
            raise ValueError(f"{arm}: resource cost changed between pairs")
        times = [r["warm_median"] for r in rr if "warm_median" in r]

        def optional_total(field):
            return sum(int(r[field]) for r in rr) if all(field in r for r in rr) else None

        result[arm] = dict(
            pairs=len(rr),
            record_clusters=len({case_key(r)[:2] for r in rr}),
            scored_frames=counts,
            certified_scored=cert,
            coverage=cert / counts,
            coverage_percent=100 * cert / counts,
            mean_pair_coverage=float(np.mean([r["coverage"] for r in rr])),
            full_pairs=sum(r["certified_scored"] == r["scored_frames"] for r in rr),
            numeric_bytes=byte_set[0],
            budget_bytes=sorted({int(r["budget"]) for r in rr}),
            eligible=all(bool(r.get("eligible", True)) for r in rr),
            wrong_certified=optional_total("wrong"),
            wrong_internal=optional_total("internal_wrong"),
            reference_spike_differences=optional_total("spike_differences"),
            reference_alarm_differences=optional_total("alarm_differences"),
            warm_medians_available=len(times),
            summed_warm_medians_seconds=sum(times) if len(times) == len(rr) else None,
        )
    return result


def paired_comparison(rows, first, second, role):
    aa = {case_key(r): r for r in rows if r["id"] == first}
    bb = {case_key(r): r for r in rows if r["id"] == second}
    keys = sorted(aa.keys() & bb.keys())
    if not keys:
        return None
    clusters = {}
    cases = []
    gain = loss = unchanged = 0
    for key in keys:
        a, b = aa[key], bb[key]
        if a["scored_frames"] != b["scored_frames"]:
            raise ValueError(f"Paired scored denominators differ: {key}, {first}, {second}")
        delta = a["certified_scored"] - b["certified_scored"]
        n = a["scored_frames"]
        gain += delta > 0
        loss += delta < 0
        unchanged += delta == 0
        cluster = clusters.setdefault(key[:2], [0, 0])
        cluster[0] += delta
        cluster[1] += n
        cases.append(
            dict(
                dataset=key[0],
                record=key[1],
                seed=key[2],
                scored_frames=n,
                first_certified=a["certified_scored"],
                second_certified=b["certified_scored"],
                certified_count_difference=delta,
                coverage_difference_pp=100 * delta / n,
            )
        )
    values = np.array(list(clusters.values()), dtype=np.float64)
    rng = np.random.default_rng(SEED)
    # Resample whole recordings; all models of a recording stay together.
    samples = rng.integers(0, len(values), size=(REPEATS, len(values)))
    sums = values[samples].sum(axis=1)
    distribution = 100 * sums[:, 0] / sums[:, 1]
    ci = np.quantile(distribution, [0.025, 0.975], method="linear")
    return dict(
        first=first,
        second=second,
        role=role,
        paired_pairs=len(keys),
        unpaired_first_cases=[list(k) for k in sorted(aa.keys() - bb.keys())],
        unpaired_second_cases=[list(k) for k in sorted(bb.keys() - aa.keys())],
        record_clusters=len(clusters),
        coverage_difference_pp=float(100 * values[:, 0].sum() / values[:, 1].sum()),
        ci95_pp=[float(v) for v in ci],
        bootstrap_replicates=REPEATS,
        bootstrap_seed=SEED,
        bootstrap_unit="(dataset, record), retaining all its observed seeds and frames",
        estimator="Difference in pooled scored-frame certification rates on paired cases",
        interval="Percentile cluster bootstrap; descriptive conditional on these selected recordings",
        gain_pairs=int(gain),
        loss_pairs=int(loss),
        unchanged_coverage_pairs=int(unchanged),
        pair_count_definition="Net certified count per pair; unchanged does not imply identical certified masks",
        loss_cases=[c for c in cases if c["certified_count_difference"] < 0],
        gain_cases=[c for c in cases if c["certified_count_difference"] > 0],
        cases=cases,
    )


def enrich(study):
    rows = study["rows"]
    study["arms"] = aggregate(rows)
    study["per_dataset"] = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if r["dataset"] == dataset]
        study["per_dataset"][dataset] = dict(arms=aggregate(rr), comparisons=[])
    study["comparisons"] = []
    for a, b, role in PRIMARY_COMPARISONS + SAME_BANK_COMPARISONS:
        item = paired_comparison(rows, a, b, role)
        if item is not None:
            study["comparisons"].append(item)
        for dataset, block in study["per_dataset"].items():
            item = paired_comparison([r for r in rows if r["dataset"] == dataset], a, b, role)
            if item is not None:
                block["comparisons"].append(item)
    return study


def table(arms):
    lines = [
        "| Arm | Pairs | Full pairs | Scored coverage (%) | Bytes | Sum of warm medians (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, a in arms.items():
        time = a["summed_warm_medians_seconds"]
        time_text = f"{time:.6f}" if time is not None else "unavailable"
        lines.append(
            f'| {arm} | {a["pairs"]} | {a["full_pairs"]} | {a["coverage_percent"]:.6f} | '
            f'{a["numeric_bytes"]} | {time_text} |'
        )
    return lines


def comparison_text(items):
    lines = [
        "| First − second | Difference (pp) | Cluster-bootstrap 95% CI (pp) | Gain / loss / unchanged pairs | Record clusters |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in items:
        lo, hi = c["ci95_pp"]
        lines.append(
            f'| {c["first"]} − {c["second"]} | {c["coverage_difference_pp"]:.6f} | '
            f'[{lo:.6f}, {hi:.6f}] | {c["gain_pairs"]} / {c["loss_pairs"]} / '
            f'{c["unchanged_coverage_pairs"]} | {c["record_clusters"]} |'
        )
    return lines


def markdown(analysis):
    lines = [
        "# Precision-route results",
        "",
        f'Overall status: **{analysis["status"]}**.',
        "",
        "Coverage pools scored frames. Bootstrap resamples whole `(dataset, record)` clusters, retaining all seeds; "
        "5,000 replicates, seed 20261208, percentile 95% intervals. Frames are not independent sampling units. "
        "Intervals describe these selected recordings, not an unseen-patient population. "
        "Gain/loss/unchanged refers to net certified counts per pair, not certified-mask inclusion.",
        "",
        "Warm time is the sum of saved per-case warm medians, not a sum of all repetitions or an independently timed total.",
        "",
    ]
    for name in ("viewed27", "confirmation519"):
        s = analysis[name]
        lines += [
            f'## {name}: {s["status"]}',
            "",
            f'Source: `{s["source"]}`. Expected pairs: {s["expected_pairs"]}; '
            f'observed pairs: {s.get("observed_pairs", 0)}.',
            "",
        ]
        if not s["arms"]:
            lines += ["No confirmation result is inferred from its reservation.", ""]
            continue
        lines += table(s["arms"]) + [""] + comparison_text(s["comparisons"]) + [""]
        if name == "confirmation519":
            for ds, block in s["per_dataset"].items():
                lines += [f"### {ds}", ""] + table(block["arms"]) + [""]
                lines += comparison_text(block["comparisons"]) + [""]
        lines += ["### Cases with lower coverage than a comparator", ""]
        losses = [(c, r) for c in s["comparisons"] for r in c["loss_cases"]]
        if not losses:
            lines += ["None among the paired comparisons available in this input.", ""]
        else:
            lines += [
                "| First − second | Dataset / record / seed | Certified-count difference | Difference (pp) |",
                "|---|---|---:|---:|",
            ]
            for c, r in losses:
                lines.append(
                    f'| {c["first"]} − {c["second"]} | {r["dataset"]}/{r["record"]}/{r["seed"]} | '
                    f'{r["certified_count_difference"]} | {r["coverage_difference_pp"]:.6f} |'
                )
            lines.append("")
    lines += [
        "## Figure scope",
        "",
        analysis["figure"]["description"],
        "",
        "Same-bank float64 arms exceeding their nominal budget are quality controls, not eligible deployments. "
        "The figure contains the viewed comparison only; confirmation results appear separately above.",
        "",
    ]
    return "\n".join(lines)


LABELS = {
    "b32_inflated": "32: Fine Q11",
    "b32_samebank_full64": "32: Float64 Q11*",
    "b32_uniform_g32": "32: Uniform G32",
    "b32_inflated_uniform_g32": "32: Compressed U32",
    "b32_inflated_uniform_g64": "32: Compressed U64",
    "b48_inflated": "48: Fine Q14",
    "b48_samebank_full64": "48: Float64 Q14*",
    "b48_uniform_g40": "48: Uniform G40",
    "b48_inflated_q16": "48: Fine Q16",
    "b48_inflated_uniform_g64": "48: Compressed U64",
}


def style(arm):
    color = "#0072B2" if arm.startswith("b32_") else "#D55E00"
    if "samebank" in arm:
        marker = "x"
    elif "inflated_uniform_g64" in arm:
        marker = "D"
    elif "inflated_uniform" in arm:
        marker = "s"
    elif "uniform" in arm:
        marker = "^"
    elif "q16" in arm:
        marker = "P"
    else:
        marker = "o"
    return color, marker


def figure_data(study):
    arms = study["expected_arms"]
    case_sets = [{case_key(r) for r in study["rows"] if r["id"] == arm} for arm in arms]
    common = set.intersection(*case_sets) if case_sets else set()
    rows = [r for r in study["rows"] if case_key(r) in common]
    values = aggregate(rows)
    return dict(
        pairs=len(common),
        arms=values,
        description=f"Two panels use {len(common)} common paired cases from the viewed study: "
        "actual counted KiB versus scored coverage, and sum of per-case warm medians. "
        "Only cases present for every planned arm enter the figure. "
        + ("Study complete." if study["complete"] else "INCOMPLETE viewed study."),
    )


def plot(data, stem):
    if not data["arms"]:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    order = [a for a in LABELS if a in data["arms"]]
    order += sorted(set(data["arms"]) - set(order))
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(8.8, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for arm in order:
        a = data["arms"][arm]
        color, marker = style(arm)
        ax.scatter(
            a["numeric_bytes"] / 1024,
            a["coverage_percent"],
            s=47,
            color=color,
            marker=marker,
            linewidths=1.3,
            zorder=3,
        )
    for cap in (32, 48):
        ax.axvline(cap, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
    ax.set(
        xlabel="Counted numerical memory (KiB)",
        ylabel="Certified scored frames (%)",
        title="(a) Memory and certification",
    )
    low = min(a["coverage_percent"] for a in data["arms"].values())
    ax.set_ylim(max(0, 10 * np.floor(low / 10) - 5), 102)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    handles = [
        Line2D([], [], marker=m, linestyle="", color="#444444", markersize=5, label=l)
        for m, l in [
            ("o", "Fine"),
            ("P", "Fine Q16"),
            ("^", "Uniform"),
            ("s", "Compressed U32"),
            ("D", "Compressed U64"),
            ("x", "Float64 control*"),
        ]
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=6.7, frameon=False)
    for i, arm in enumerate(order):
        a = data["arms"][arm]
        value = a["summed_warm_medians_seconds"]
        if value is not None:
            color, marker = style(arm)
            tx.plot([0, value], [i, i], color="#cccccc", linewidth=1.2)
            tx.scatter(value, i, s=39, color=color, marker=marker, linewidths=1.2, zorder=3)
    tx.set_yticks(np.arange(len(order)), [LABELS.get(a, a) for a in order], fontsize=7)
    tx.invert_yaxis()
    tx.set(xlabel="Sum of warm medians (s)", title="(b) Warm execution time", xlim=(0, None))
    tx.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    fig.suptitle(f'Viewed comparison: {data["pairs"]} model–record pairs', fontsize=10, y=0.99)
    fig.text(
        0.02,
        0.015,
        "Blue: 32 KiB budget; orange: 48 KiB budget.  * Over-cap quality control. "
        "Warm times are descriptive.",
        fontsize=7,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.16, wspace=0.92)
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("pdf", "png", "svg"):
        path = stem.with_suffix("." + suffix)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        outputs.append(relative(path))
    plt.close(fig)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewed", type=Path, default=ROOT / "results/bound_storage_inflated_v1/summary.json")
    p.add_argument(
        "--confirmation", type=Path, default=ROOT / "results/bound_storage_confirmation_v1/summary.json"
    )
    p.add_argument("--viewed-protocol", type=Path, default=ROOT / "protocol/bound_storage_inflated_plan.json")
    p.add_argument(
        "--confirmation-protocol",
        type=Path,
        default=ROOT / "protocol/bound_storage_confirmation_reservation.json",
    )
    p.add_argument("--out", type=Path, default=ROOT / "results/precision_route_analysis_v1")
    p.add_argument("--figure-stem", type=Path, default=ROOT / "figures/ecg_precision_tradeoff")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    viewed = enrich(read_study(args.viewed, args.viewed_protocol))
    confirmation = enrich(read_study(args.confirmation, args.confirmation_protocol, optional=True))
    analysis = dict(
        schema="precision_route_analysis_v1",
        status="complete" if viewed["complete"] and confirmation["complete"] else "incomplete",
        viewed27=viewed,
        confirmation519=confirmation,
        statistics=dict(
            replicates=REPEATS,
            seed=SEED,
            sampling_unit="(dataset, record)",
            repeated_seeds="Retained within the same resampled record cluster",
            estimator="Pooled scored-frame certification rate difference, percentage points",
            pair_gain_loss="Net certified counts; equal counts do not imply equal certificate masks",
        ),
        figure=figure_data(viewed),
    )
    analysis["figure"]["files"] = [] if args.no_figure else plot(analysis["figure"], args.figure_stem)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out / "analysis.md").write_text(markdown(analysis), encoding="utf-8")
    print(
        json.dumps(
            dict(
                status=analysis["status"],
                viewed_pairs=viewed.get("observed_pairs", 0),
                confirmation_pairs=confirmation.get("observed_pairs", 0),
                figure_files=analysis["figure"]["files"],
            )
        )
    )


if __name__ == "__main__":
    main()
