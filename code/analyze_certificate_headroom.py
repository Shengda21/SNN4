"""Margin use of the alarm certificate, computed from saved per-pair outputs.

Per pair and configuration:

  width_n    = A+_n - A-_n
  margin_n   = |score_n - kappa|
  toward_n   = score_n - A-_n on an alarm frame, A+_n - score_n otherwise
  consumed_n = toward_n / margin_n
  slack_n    = margin_n - toward_n
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
STUDIES = [
    "recent_methods_v1",
    "recent_external_v1",
    "bound_storage_inflated_v1",
    "bound_storage_confirmation_v1",
]


def mean3(x):
    y = x.copy()
    y[1:] += x[:-1]
    y[2:] += x[:-2]
    return y / np.minimum(np.arange(len(x)) + 1, 3)


def expit(z):
    return 1.0 / (1.0 + np.exp(-z))


def locate(study, row):
    cands = []
    if row.get("npz_relpath"):
        cands.append(ROOT / row["npz_relpath"])
    base = ROOT / "results" / study
    tail = Path(row["dataset"]) / str(row["seed"]) / row["record"] / (row["id"] + ".npz")
    cands += [base / tail, base / "evaluation" / tail, base / "pairs" / tail]
    for c in cands:
        if c.exists():
            return c
    return None


def metrics(path, row):
    with np.load(path) as z:
        lo = z["alarm_score_lower"].astype(float)
        hi = z["alarm_score_upper"].astype(float)
        alarm = z["alarm"].astype(bool)
        cert = z["alarm_certified"].astype(bool)
        mask = z["scored_mask"].astype(bool)
        kappa = float(z["probability_threshold"])
        logit = z["logit"].astype(float)
        shape = tuple(int(v) for v in z["spike_shape"])
        internal = (
            np.unpackbits(z["internal_certified_packed"], bitorder="little")[: int(np.prod(shape))]
            .reshape(shape)
            .astype(bool)
        )
    score = mean3(expit(logit))
    width = hi - lo
    zero = width == 0
    point_mismatch = float(np.max(np.abs(score[zero] - lo[zero]))) if zero.any() else 0.0
    inside = bool(np.all((lo - 1e-12 <= score) & (score <= hi + 1e-12)))
    margin = np.where(alarm, score - kappa, kappa - score)
    toward = np.where(alarm, score - lo, hi - score)
    slack = margin - toward
    with np.errstate(divide="ignore", invalid="ignore"):
        consumed = np.where(margin > 0, toward / margin, np.where(toward > 0, np.inf, 0.0))
    m = mask
    n = int(m.sum())
    # certified <=> lo >= kappa (alarm) or hi < kappa (no alarm)
    recert = np.where(alarm, lo >= kappa, hi < kappa)
    out = dict(
        dataset=row["dataset"],
        record=row["record"],
        seed=row["seed"],
        id=row["id"],
        kind=row["kind"],
        bank=row["bank"],
        scored_frames=n,
        uncertified_scored=int((~cert[m]).sum()),
        recert_mismatch=int((recert[m] != cert[m]).sum()),
        row_uncertified=int(row["scored_frames"] - row["certified_scored"]),
        nonzero_width_scored=int((width[m] > 0).sum()),
        max_width=float(width[m].max()),
        max_consumed=float(consumed[m].max()),
        frames_consumed_over_half=int((consumed[m] > 0.5).sum()),
        frames_consumed_over_tenth=int((consumed[m] > 0.1).sum()),
        min_slack=float(slack[m].min()),
        min_margin=float(margin[m].min()),
        internal_unresolved=int((~internal).sum()),
        row_uncertain=int(row.get("uncertain", -1)),
        first_internal_unresolved_frame=(
            int(np.argmax(~internal.any(axis=1) == False)) if (~internal).any() else -1
        ),
        first_nonzero_width_frame=int(np.argmax(width > 0)) if (width > 0).any() else -1,
        first_uncertified_scored_frame=int(np.flatnonzero(m & ~cert)[0]) if (m & ~cert).any() else -1,
        point_mismatch=point_mismatch,
        point_inside=inside,
    )
    return out


def summarize(study, recs):
    arms = []
    for a in sorted({r["id"] for r in recs}):
        rr = [r for r in recs if r["id"] == a]
        mc = np.array([r["max_consumed"] for r in rr])
        finite = mc[np.isfinite(mc)]
        arms.append(
            dict(
                id=a,
                pairs=len(rr),
                pairs_nonzero_width=int(sum(r["nonzero_width_scored"] > 0 for r in rr)),
                pairs_incomplete=int(sum(r["uncertified_scored"] > 0 for r in rr)),
                pairs_consumed_over_half=int(sum(r["max_consumed"] > 0.5 for r in rr)),
                pairs_consumed_over_tenth=int(sum(r["max_consumed"] > 0.1 for r in rr)),
                median_max_consumed=float(np.median(finite)) if len(finite) else float("nan"),
                largest_complete_max_consumed=float(
                    max([r["max_consumed"] for r in rr if r["uncertified_scored"] == 0], default=float("nan"))
                ),
                nonzero_width_scored=int(sum(r["nonzero_width_scored"] for r in rr)),
                uncertified_scored=int(sum(r["uncertified_scored"] for r in rr)),
                internal_unresolved=int(sum(r["internal_unresolved"] for r in rr)),
                recert_mismatch=int(sum(r["recert_mismatch"] for r in rr)),
                row_mismatch=int(
                    sum(
                        (r["uncertified_scored"] != r["row_uncertified"])
                        or (r["row_uncertain"] >= 0 and r["internal_unresolved"] != r["row_uncertain"])
                        for r in rr
                    )
                ),
                max_point_mismatch=float(max(r["point_mismatch"] for r in rr)),
                all_points_inside=bool(all(r["point_inside"] for r in rr)),
            )
        )
    return arms


def pair_table(recs, left, right):
    """Per pair comparison of two arms (left minus right) for pairs where either has nonzero width."""
    key = lambda r: (r["dataset"], r["record"], r["seed"])
    L = {key(r): r for r in recs if r["id"] == left}
    R = {key(r): r for r in recs if r["id"] == right}
    rows = []
    for k in sorted(set(L) & set(R)):
        a, b = L[k], R[k]
        if a["nonzero_width_scored"] == 0 and b["nonzero_width_scored"] == 0:
            continue
        rows.append(
            dict(
                pair=f"{k[0]}/{k[1]}/{k[2]}",
                left_max_consumed=a["max_consumed"],
                right_max_consumed=b["max_consumed"],
                left_nonzero=a["nonzero_width_scored"],
                right_nonzero=b["nonzero_width_scored"],
                left_uncert=a["uncertified_scored"],
                right_uncert=b["uncertified_scored"],
                left_internal=a["internal_unresolved"],
                right_internal=b["internal_unresolved"],
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="*", default=STUDIES)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "certificate_headroom.json")
    ap.add_argument("--arms", nargs="*", default=None, help="restrict to these arm ids")
    args = ap.parse_args()
    report = {}
    for study in args.studies:
        summary = json.loads((ROOT / "results" / study / "summary.json").read_text(encoding="utf-8"))
        recs, missing = [], 0
        for row in summary["rows"]:
            if args.arms and row["id"] not in args.arms:
                continue
            p = locate(study, row)
            if p is None:
                missing += 1
                continue
            recs.append(metrics(p, row))
        arms = summarize(study, recs)
        print(f"=== {study}: {len(recs)} rows read, {missing} rows without npz")
        print(
            f"{'arm':34s} {'pairs':>5s} {'nzW':>4s} {'inc':>4s} {'>.5':>4s} {'>.1':>4s} {'medMaxC':>8s} {'maxC|complete':>13s} {'nzFrames':>9s} {'uncert':>7s} {'internal':>9s} chk"
        )
        for a in arms:
            chk = (
                "ok"
                if (
                    a["recert_mismatch"] == 0
                    and a["row_mismatch"] == 0
                    and a["max_point_mismatch"] < 1e-9
                    and a["all_points_inside"]
                )
                else f"MISMATCH recert={a['recert_mismatch']} row={a['row_mismatch']} pt={a['max_point_mismatch']:.1e} inside={a['all_points_inside']}"
            )
            print(
                f"{a['id']:34s} {a['pairs']:5d} {a['pairs_nonzero_width']:4d} {a['pairs_incomplete']:4d} {a['pairs_consumed_over_half']:4d} {a['pairs_consumed_over_tenth']:4d} {a['median_max_consumed']:8.4f} {a['largest_complete_max_consumed']:13.4f} {a['nonzero_width_scored']:9d} {a['uncertified_scored']:7d} {a['internal_unresolved']:9d} {chk}"
            )
        pairs = {}
        for left, right in (
            ("b48_inflated", "b48_inflated_uniform_g64"),
            ("b48_inflated", "b48_uniform_g40"),
            ("logquad_b48_inflated", "logquad_b48_inflated_uniform_g64"),
            ("b32_inflated", "b32_inflated_uniform_g64"),
            ("b48_inflated", "b48_samebank_full64"),
        ):
            t = pair_table(recs, left, right)
            if t:
                pairs[f"{left} vs {right}"] = t
                print(f"-- {left} minus {right}: pairs with any nonzero width")
                for r in t:
                    print(
                        f"   {r['pair']:22s} maxC {r['left_max_consumed']:9.4f} vs {r['right_max_consumed']:9.4f} | nzW {r['left_nonzero']:6d} vs {r['right_nonzero']:6d} | uncert {r['left_uncert']:6d} vs {r['right_uncert']:6d} | internal {r['left_internal']:7d} vs {r['right_internal']:7d}"
                    )
        report[study] = dict(rows=recs, arms=arms, pair_tables=pairs, rows_without_npz=missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("written", args.out)


if __name__ == "__main__":
    main()
