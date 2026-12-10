"""Summarize the kernel accuracy ladder: changed alarms, when they first appear, pooled detection metrics and coverage."""

import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/agreement_ladder_v1"
cases = [json.loads(p.read_text()) for p in sorted((OUT / "cases").rglob("*.json"))]
ARMS = json.loads((OUT / "run_plan.json").read_text())["arms"]
EVAL = ("ltafdb", "shdb-af", "but-cgm")
H = 2 / 3600


def rows(arm, dss):
    return [
        (c["case"], r) for c in cases if c["case"]["dataset"] in dss for r in c["rows"] if r["arm"] == arm
    ]


def rate(conf):
    tp, fp, fn, tn = conf
    return tp / (tp + fn) if tp + fn else float("nan"), tn / (tn + fp) if tn + fp else float("nan")


report = {}
print(f"cases={len(cases)}")
print(
    "arm | eps | dev(AFDB): pairs flip/alarm flips | eval: pairs flip/alarm flips/spike-flip pairs | eval complete | eval cov | wrong | sens ref->cand | spec ref->cand"
)
for arm in ARMS:
    dev = rows(arm, ("afdb",))
    ev = rows(arm, EVAL)
    lab = rows(arm, ("afdb", "ltafdb", "shdb-af"))
    e = ev[0][1]["epsilon"]
    K = ev[0][1]["K"]

    def agg(rr):
        return dict(
            pairs=len(rr),
            pairs_alarm_flip=sum(r["alarm_flips"] > 0 for _, r in rr),
            alarm_flips=sum(r["alarm_flips"] for _, r in rr),
            alarm_flips_af=sum(r["alarm_flips_af"] for _, r in rr),
            pairs_spike_flip=sum(r["spike_flips"] > 0 for _, r in rr),
            spike_flips=sum(r["spike_flips"] for _, r in rr),
            scored=sum(r["scored"] for _, r in rr),
            certified=sum(r["certified_scored"] for _, r in rr),
            complete=sum(r["certified_scored"] == r["scored"] for _, r in rr),
            wrong=sum(r["wrong"] for _, r in rr),
            internal_wrong=sum(r["internal_wrong"] for _, r in rr),
            max_excess=max(r["max_excess"] for _, r in rr),
            uncert_flips=sum(r["uncertified_flips"] for _, r in rr),
            pairs_uncomplete_with_flip=sum(
                (r["certified_scored"] < r["scored"]) and r["alarm_flips"] > 0 for _, r in rr
            ),
            pairs_uncomplete=sum(r["certified_scored"] < r["scored"] for _, r in rr),
            first_flip_hours=sorted(r["first_alarm_flip"] * H for _, r in rr if r["first_alarm_flip"] >= 0),
            max_abs_logit_diff=max(r["max_abs_logit_diff"] for _, r in rr),
        )

    d = agg(dev)
    v = agg(ev)
    per_ds = {ds: agg(rows(arm, (ds,))) for ds in ("afdb",) + EVAL}
    # pooled detection metrics on labelled evaluation pairs
    ref = np.sum([r["confusion_reference"] for c, r in rows(arm, ("ltafdb", "shdb-af"))], axis=0)
    can = np.sum([r["confusion_candidate"] for c, r in rows(arm, ("ltafdb", "shdb-af"))], axis=0)
    sr, pr = rate(ref)
    sc, pc = rate(can)
    flip_pairs = sorted(
        f"{c['dataset']}/{c['record']}/{c['seed']}:{r['alarm_flips']}" for c, r in ev if r["alarm_flips"] > 0
    )
    report[arm] = dict(
        K=K,
        epsilon=e,
        dev=d,
        eval=v,
        per_dataset=per_ds,
        ref_confusion=ref.tolist(),
        cand_confusion=can.tolist(),
        flip_pairs=flip_pairs,
    )
    print(
        f"{arm:24s} K={K:2d} eps={e:.1e} | {d['pairs_alarm_flip']:2d}/{d['alarm_flips']:5d} | {v['pairs_alarm_flip']:3d}/{v['alarm_flips']:6d}/{v['pairs_spike_flip']:3d}"
        f" | {v['complete']:3d}/{v['pairs']} | {v['certified']/v['scored']:.5f} | {v['wrong']+d['wrong']},{v['internal_wrong']+d['internal_wrong']}"
        f" | {sr:.5f}->{sc:.5f} | {pr:.5f}->{pc:.5f}"
    )
    if v["first_flip_hours"]:
        fh = v["first_flip_hours"]
        print(
            f"    first eval flip (h): min {fh[0]:.2f} median {np.median(fh):.2f} max {fh[-1]:.2f}; uncomplete pairs {v['pairs_uncomplete']}, with flip {v['pairs_uncomplete_with_flip']}; flips flagged {v['uncert_flips']}/{v['alarm_flips']}"
        )
    if 0 < len(flip_pairs) <= 20:
        print("    flip pairs:", ", ".join(flip_pairs))

# Is the set of pairs with changed alarms nested along each bank family?
fam = {
    "refit": [a for a in ARMS if not a.startswith("logquad")],
    "quad": [a for a in ARMS if a.startswith("logquad")],
}
for name, arms in fam.items():
    arms = sorted(arms, key=lambda a: -report[a]["epsilon"])
    for a, b in zip(arms, arms[1:]):
        sa = {p.split(":")[0] for p in report[a]["flip_pairs"]}
        sb = {p.split(":")[0] for p in report[b]["flip_pairs"]}
        print(f"{name}: {a}->{b}: flips at finer only: {len(sb-sa)} {sorted(sb-sa)[:6]}")
(OUT / "analysis.json").write_text(json.dumps(report, indent=1))
print("WROTE", OUT / "analysis.json")
