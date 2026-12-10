"""Per-bank detail of the kernel accuracy ladder: recording lengths, first changed alarm and changed spikes."""

import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/agreement_ladder_v1"
cases = [json.loads(p.read_text()) for p in sorted((OUT / "cases").rglob("*.json"))]
H = 2 / 3600
afdb_hours = [c["rows"][0]["frames"] * H for c in cases if c["case"]["dataset"] == "afdb"]
print(
    "AFDB hours: min %.2f median %.2f max %.2f total %.0f"
    % (min(afdb_hours), np.median(afdb_hours), max(afdb_hours), sum(afdb_hours))
)
for ds in ["ltafdb", "shdb-af", "but-cgm"]:
    hh = [c["rows"][0]["frames"] * H for c in cases if c["case"]["dataset"] == ds]
    print(ds, "hours: min %.2f median %.2f max %.2f total %.0f" % (min(hh), np.median(hh), max(hh), sum(hh)))
for arm in [
    "fit_k19_canonical_nnls",
    "fit_k21_canonical_nnls",
    "fit_k24_canonical_nnls",
    "logquad_31",
    "logquad_40",
]:
    rr = [
        (c["case"], r) for c in cases for r in c["rows"] if r["arm"] == arm and c["case"]["dataset"] != "afdb"
    ]
    fl = [(c, r) for c, r in rr if r["alarm_flips"] > 0]
    byds = {}
    byseed = {}
    for c, r in fl:
        byds[c["dataset"]] = byds.get(c["dataset"], 0) + 1
        byseed[c["seed"]] = byseed.get(c["seed"], 0) + 1
    first = [r["first_alarm_flip"] * H for c, r in fl]
    late = sum(f > max(afdb_hours) for f in first)
    within10 = sum(f <= 10 for f in first)
    afd = sum(r["alarm_flips_af"] for c, r in fl)
    tot = sum(r["alarm_flips"] for c, r in fl)
    sf = [r["first_spike_flip"] * H for c, r in fl]
    lag = [(r["first_alarm_flip"] - r["first_spike_flip"]) * H for c, r in fl]
    print(
        arm,
        "eps=%.1e" % rr[0][1]["epsilon"],
        "flip pairs",
        len(fl),
        "by ds",
        byds,
        "by seed",
        byseed,
        "| first flip after longest AFDB (%.1fh): %d, first flip <=10h: %d"
        % (max(afdb_hours), late, within10),
        "| AF-labelled flips %d/%d" % (afd, tot),
        (
            "| first spike flip median %.1fh; spike->alarm lag median %.1fh" % (np.median(sf), np.median(lag))
            if fl
            else ""
        ),
    )
# AFDB spike flips per arm
for arm in json.loads((OUT / "run_plan.json").read_text())["arms"]:
    a = [r for c in cases for r in c["rows"] if r["arm"] == arm and c["case"]["dataset"] == "afdb"]
    e = [r for c in cases for r in c["rows"] if r["arm"] == arm and c["case"]["dataset"] != "afdb"]
    print(
        "%-24s afdb spike-flip pairs %2d alarm-flip %2d | eval spike-flip pairs %3d | afdb coverage %.4f complete %d/69"
        % (
            arm,
            sum(r["spike_flips"] > 0 for r in a),
            sum(r["alarm_flips"] > 0 for r in a),
            sum(r["spike_flips"] > 0 for r in e),
            sum(r["certified_scored"] for r in a) / sum(r["scored"] for r in a),
            sum(r["certified_scored"] == r["scored"] for r in a),
        )
    )
