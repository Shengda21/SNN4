"""Alarm rates and near-threshold frames of the corrected fine runs on BUT CGM and on the diagnostic pairs."""

import sys, glob, json
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1] / "results"


def mean3(x):
    y = x.copy()
    y[1:] += x[:-1]
    y[2:] += x[:-2]
    return y / np.minimum(np.arange(len(x)) + 1, 3)


for study in ["recent_external_v1", "recent_methods_v1"]:
    files = sorted(glob.glob(str(ROOT / study / "*" / "*" / "*" / "b48_inflated.npz")))
    print("==", study, len(files))
    near_frac, rows = [], []
    for f in files:
        z = np.load(f)
        m = z["scored_mask"].astype(bool)
        k = float(z["probability_threshold"])
        p = mean3(1 / (1 + np.exp(-z["logit"].astype(float))))[m]
        al = z["alarm"].astype(bool)[m]
        near = np.abs(p - k) < 0.05
        parts = Path(f).parts
        seed, rec = parts[-3], parts[-2]
        rows.append((seed, rec, al.mean(), float(np.median(p)), int(near.sum()), m.sum()))
        near_frac.append(near.mean())
    for r in rows:
        print(f"{r[0]} {r[1]:>7s} alarm={r[2]*100:6.2f}% median_score={r[3]:.4f} near={r[4]:5d}/{r[5]}")
    for seed in sorted({r[0] for r in rows}):
        a = [r[2] for r in rows if r[0] == seed]
        print(f"model {seed}: alarm rate min {min(a)*100:.2f}% max {max(a)*100:.2f}%")
    nf = np.array(near_frac)
    print(
        f"near-threshold frames: median {np.median(nf)*100:.2f}% max {nf.max()*100:.2f}%; max count {max(r[4] for r in rows)}; median count {np.median([r[4] for r in rows])}"
    )
