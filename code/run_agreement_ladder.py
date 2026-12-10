"""Kernel accuracy ladder: corrected fine with twelve nominal banks on all development and evaluation pairs.

Counts changed alarms and spikes against the full-history reference, and certified coverage.
"""

from __future__ import annotations
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
from scipy.special import expit
from run_sparse_fine import ROOT, load_case, mean3, write
import ecg_model as model
import ecg_inflated_bound as fine

SCHEMA = "agreement_ladder_v1"
BANK_PATH = "protocol/recent_extension_banks.json"
ARMS = [
    "fit_k10_canonical_nnls",
    "fit_k13_canonical_nnls",
    "fit_k16_canonical_nnls",
    "fit_k19_canonical_nnls",
    "fit_k21_canonical_nnls",
    "fit_k24_canonical_nnls",
    "fit_k33_canonical_nnls",
    "fit_k50_canonical_nnls",
    "legacy_positive_refit",
    "logquad_31",
    "logquad_40",
    "logquad_50",
]
ERROR_BANK = "14"
DATASETS = ["afdb", "ltafdb", "shdb-af", "but-cgm"]
SEEDS = [321, 322, 323]
TOL = 5e-11


def plan_cases():
    cases = []
    for ds in DATASETS:
        recs = sorted(p.stem for p in (ROOT / f"data/features/{ds}").glob("*.npz"))
        for rec in recs:
            for seed in SEEDS:
                cases.append(dict(dataset=ds, record=rec, seed=seed))
    return cases


def reference_file(case, out):
    if case["dataset"] == "afdb":
        return out / "references" / "afdb" / str(case["seed"]) / f"{case['record']}.npz"
    return (
        ROOT
        / f"results/comparisons/fexternal_frac_a06_s{case['seed']}/{case['dataset']}/{case['record']}/full_reference.npz"
    )


def inputs(case):
    f, base, kw, mask = load_case(case["dataset"], case["record"], case["seed"])
    with np.load(ROOT / f"data/features/{case['dataset']}/{case['record']}.npz") as z:
        y = z["y"].astype(np.int64)
        if case["dataset"] == "but-cgm":
            assert np.all(y == -1), "Unlabelled external stream must retain unknown labels"
            mask = z["signal_mask"].astype(bool) & z["warmup_mask"].astype(bool)
    if not mask.any():
        raise ValueError("No eligible numerical endpoints")
    return f, base, kw, mask, y


def reference(case, base, kw, mask, out):
    path = reference_file(case, out)
    if not path.exists():
        if case["dataset"] != "afdb":
            raise FileNotFoundError(path)
        from ecg_reference import full_history

        r = full_history(base[0], kw["alpha"], kw["h"], kw["leak"], threshold=kw["theta"])
        phi = model.readout_features(r["spikes"], h=kw["h"], taus=kw["taus"])
        z = phi @ base[1] + base[2] + base[3]
        p = expit(z)
        score = mean3(p)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            logit=z,
            probability=p,
            alarm=score >= kw["probability_threshold"],
            spikes_packed=np.packbits(r["spikes"].ravel(), bitorder="little"),
            spike_shape=np.asarray(r["spikes"].shape),
            spike_bitorder=np.asarray("little"),
            mask=mask,
            metadata=np.asarray(
                json.dumps(
                    dict(
                        case=case,
                        method="all_weights_cdq_fft",
                        precision="binary64 numerical reference; not outward rounded",
                    )
                )
            ),
        )
        temp.replace(path)
    with np.load(path) as data:
        rz = data["logit"].copy()
        ra = data["alarm"].astype(bool)
        order = str(data["spike_bitorder"]) if "spike_bitorder" in data.files else "little"
        shape = tuple(int(v) for v in data["spike_shape"])
        rs = (
            np.unpackbits(data["spikes_packed"], bitorder=order)[: int(np.prod(shape))]
            .reshape(shape)
            .astype(bool)
        )
    return rz, ra, rs, mean3(expit(rz))


def first_index(flags):
    return int(np.argmax(flags)) if flags.any() else -1


def confusion(alarm, y, mask):
    m = mask & (y >= 0)
    if not m.any():
        return None
    a = alarm[m]
    t = y[m] == 1
    return [int(np.sum(a & t)), int(np.sum(a & ~t)), int(np.sum(~a & t)), int(np.sum(~a & ~t))]


def run_case(case, banks, outstr):
    out = Path(outstr)
    dest = out / "cases" / case["dataset"] / str(case["seed"]) / f"{case['record']}.json"
    if dest.exists():
        data = json.loads(dest.read_text())
        if data.get("complete") and [r["arm"] for r in data["rows"]] == ARMS:
            return data
    started = time.perf_counter()
    f, base, kw, mask, y = inputs(case)
    rz, ra, rs, rp = reference(case, base, kw, mask, out)
    err = banks["error_banks"][ERROR_BANK]
    rows = []
    for arm in ARMS:
        fit = banks["nominal_banks"][arm]
        r = fine.solve(*base, fit=fit, error_fit=err, capture_diagnostics=True, **kw)
        alarm = r["alarm"]
        cert = r["alarm_certified"]
        spikes = r["spikes"].astype(bool)
        if alarm.shape != ra.shape or spikes.shape != rs.shape:
            raise ValueError("Shape mismatch")
        flip = alarm != ra
        sflip = spikes != rs
        frame_sflip = sflip.any(axis=1)
        excess = float(
            max(
                0.0,
                np.max(r["logit_lower"] - rz),
                np.max(rz - r["logit_upper"]),
                np.max(r["alarm_score_lower"] - rp),
                np.max(rp - r["alarm_score_upper"]),
            )
        )
        unresolved = ~r["certified"]
        rows.append(
            dict(
                arm=arm,
                K=len(fit["weights"]),
                epsilon=float(fit["epsilon"]),
                frames=int(len(mask)),
                scored=int(mask.sum()),
                alarm_flips=int(np.sum(flip & mask)),
                alarm_flips_all=int(np.sum(flip)),
                alarm_flips_af=int(np.sum(flip & mask & (y == 1))),
                first_alarm_flip=first_index(flip & mask),
                last_alarm_flip=(
                    int(len(flip) - 1 - np.argmax((flip & mask)[::-1])) if (flip & mask).any() else -1
                ),
                spike_flips=int(np.sum(sflip)),
                spike_flip_frames=int(np.sum(frame_sflip)),
                spike_flip_neurons=int(np.sum(sflip.any(axis=0))),
                first_spike_flip=first_index(frame_sflip),
                max_abs_logit_diff=float(np.max(np.abs(r["logit"] - rz))),
                certified_scored=int(np.sum(cert & mask)),
                uncertified_scored=int(np.sum(~cert & mask)),
                uncertified_flips=int(np.sum(~cert & flip & mask)),
                wrong=int(np.sum(cert & flip)),
                internal_wrong=int(np.sum(r["certified"] & sflip)),
                max_excess=excess,
                unresolved_spikes=int(np.sum(unresolved)),
                first_unresolved=first_index(unresolved.any(axis=1)),
                confusion_reference=confusion(ra, y, mask),
                confusion_candidate=confusion(alarm, y, mask),
            )
        )
        del r
    data = dict(complete=True, case=case, rows=rows, seconds=time.perf_counter() - started)
    write(dest, data)
    return data


def aggregate(results):
    summary = {}
    for arm in ARMS:
        for ds in DATASETS + ["all"]:
            rr = [
                row
                for d in results
                for row in d["rows"]
                if row["arm"] == arm and (ds == "all" or d["case"]["dataset"] == ds)
            ]
            if not rr:
                continue
            n = sum(r["scored"] for r in rr)
            s = dict(
                pairs=len(rr),
                scored=n,
                K=rr[0]["K"],
                epsilon=rr[0]["epsilon"],
                alarm_flips=sum(r["alarm_flips"] for r in rr),
                pairs_with_alarm_flip=sum(r["alarm_flips"] > 0 for r in rr),
                spike_flips=sum(r["spike_flips"] for r in rr),
                pairs_with_spike_flip=sum(r["spike_flips"] > 0 for r in rr),
                certified=sum(r["certified_scored"] for r in rr),
                complete_pairs=sum(r["certified_scored"] == r["scored"] for r in rr),
                uncertified=sum(r["uncertified_scored"] for r in rr),
                wrong=sum(r["wrong"] for r in rr),
                internal_wrong=sum(r["internal_wrong"] for r in rr),
                max_excess=max(r["max_excess"] for r in rr),
            )
            s["coverage"] = s["certified"] / n
            summary[f"{arm}|{ds}"] = s
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / SCHEMA)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    banks = json.loads((ROOT / BANK_PATH).read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cases = plan_cases()
    if args.limit:
        cases = cases[: args.limit]
    plan = dict(
        schema=SCHEMA,
        bank_path=BANK_PATH,
        arms=ARMS,
        error_bank=ERROR_BANK,
        datasets=DATASETS,
        seeds=SEEDS,
        certificate="corrected fine (ecg_inflated_bound.solve, nearest_inflated, tight reset)",
        cases=len(cases),
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    write(out / "run_plan.json", plan)
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, c, banks, str(out)): c for c in cases}
        for i, future in enumerate(as_completed(jobs), 1):
            c = jobs[future]
            try:
                results.append(future.result())
            except Exception as exc:
                print(json.dumps(dict(event="failed", **c, error=f"{type(exc).__name__}: {exc}")), flush=True)
                continue
            if i % 20 == 0 or i == len(jobs):
                write(out / "progress.json", dict(completed=i, total=len(jobs), elapsed=time.time() - t0))
                print("CASE_COMPLETE", i, len(jobs), round(time.time() - t0, 1), flush=True)
    write(
        out / "summary.json",
        dict(
            schema=SCHEMA,
            complete=len(results) == len(cases),
            plan=plan,
            summary=aggregate(results),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    print("DONE", len(results), len(cases), flush=True)


if __name__ == "__main__":
    main()
