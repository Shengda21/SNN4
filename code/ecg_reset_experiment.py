"""Additive versus sharp reset image on fixed pairs."""

from __future__ import annotations
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, json, platform, sys, time, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.special import expit
import ecg_adaptive_experiment as ex
import ecg_reset_envelope as reset
from ecg_revision_mechanism import spans

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reset_envelope"
NAMES = ["full_fine_r64_e16", "three_r64", "uniform_r64_g64"]
RECORDS = ["00", "01", "03", "05", "112", "13"]
TOL = 5e-11


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def mean3(x):
    y = x.copy()
    y[1:] += x[:-1]
    y[2:] += x[:-2]
    return y / np.minimum(np.arange(1, len(x) + 1), 3)


def new_solve(f, x, common, cfg, manifest, policy, capture=False):
    kw = dict(
        alpha=f["alpha"],
        h=f["h"],
        leak=f["leak"],
        theta=f["threshold"],
        taus=f["taus"],
        fit=manifest["banks"][str(cfg["rank"])],
        probability_threshold=f["probability_threshold"],
        reset_policy=policy,
        capture_diagnostics=capture,
    )
    args = (x, f["head"], f["bias"], common)
    if cfg["policy"] == "uniform":
        return reset.fused_uniform(*args, groups=cfg["groups"], **kw)
    if cfg["policy"] == "three_trace":
        return reset.fused_three(*args, **kw)
    return reset.solve(
        *args,
        error_fit=manifest["error_banks"][str(cfg["error_rank"])],
        error_rank=cfg["error_rank"],
        policy=cfg["policy"],
        **kw,
    )


def inputs(dataset, rec, seed):
    model_id = f"fexternal_frac_a06_s{seed}"
    f = ex._load_model(ROOT / f"results/task/models/{model_id}.npz")
    with np.load(ROOT / f"data/features/{dataset}/{rec}.npz") as z:
        X = z["X"]
        times = z["t"]
        mask = z["mask"].astype(bool) & ((z["y"] == 0) | (z["y"] == 1))
    x, standardized = ex.model.currents_from_features(
        X, f["mean"], f["scale"], f["W"], f["projection_bias"], alpha=f["alpha"], h=f["h"], leak=f["leak"]
    )
    return f, x, standardized @ f["common_weights"], times, mask, model_id


def statistics(r, ref, mask, h):
    score = mean3(r["probability"])
    lo = r["alarm_score_lower"]
    hi = r["alarm_score_upper"]
    reference = mean3(expit(ref["logit"]))
    radius = np.maximum(score - lo, hi - score)
    cert = r["alarm_certified"]
    starts, ends = spans(~cert)
    durations = [float((b - a) * h) for a, b in zip(starts, ends) if np.any(mask[a:b])]
    wrong = int(np.count_nonzero(cert & (r["alarm"] != ref["alarm"])))
    excess = float(max(0.0, np.max(lo - reference), np.max(reference - hi)))
    logit_excess = float(
        max(0.0, np.max(r["logit_lower"] - ref["logit"]), np.max(ref["logit"] - r["logit_upper"]))
    )
    if wrong or excess > TOL or logit_excess > TOL:
        raise RuntimeError(f"Containment/correctness failure: {wrong} {excess} {logit_excess}")
    data = dict(
        frames=len(score),
        scored_frames=int(mask.sum()),
        certified_scored=int(np.count_nonzero(cert & mask)),
        coverage=float(np.mean(cert[mask])),
        certified_all=int(cert.sum()),
        uncertain_events=int(r["stats"]["uncertain_spikes"]),
        max_radius=float(radius.max()),
        median_radius=float(np.median(radius)),
        radius_p95=float(np.quantile(radius, 0.95)),
        unresolved_max_seconds=max(durations, default=0.0),
        unresolved_runs=len(durations),
        wrong_certified=wrong,
        score_containment_excess=excess,
        logit_containment_excess=logit_excess,
        actual_score_error=float(np.max(abs(score - reference))),
        numeric_bytes=int(r["state_bytes"] + r["kernel_bytes"] + 96),
        budget_frame_fractions={
            str(t): float(np.mean(radius + TOL <= t)) for t in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
        },
        whole_record_budgets={
            str(t): bool(radius.max() + TOL <= t) for t in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
        },
        elapsed_bulk=float(r["elapsed"]),
    )
    if "error_pre" in r:
        B = r["error_pre"]
        E = r["error_post"]
        undec = ~r["certified"]
        data.update(
            max_pre=float(B.max()),
            max_post=float(E.max()),
            neuron51_uncertain=int(undec[:, 50].sum()),
            neuron51_max_pre=float(B[:, 50].max()),
            neuron51_max_post=float(E[:, 50].max()),
            neuron51_median_pre_unknown=(
                float(np.median(B[undec[:, 50], 50])) if np.any(undec[:, 50]) else None
            ),
        )
    return data, dict(
        score=score,
        lower=lo,
        upper=hi,
        alarm=r["alarm"],
        certified=cert,
        logit=r["logit"],
        logit_lower=r["logit_lower"],
        logit_upper=r["logit_upper"],
    )


def run_case(case, cfgs, manifest, repeats):
    dataset, rec, seed = case
    target = OUT / "pairs" / dataset / str(seed) / rec
    resultfile = target / "summary.json"
    if resultfile.exists():
        saved = json.loads(resultfile.read_text())
        if (
            not saved.get("complete")
            or (saved.get("dataset"), saved.get("record"), saved.get("seed")) != (dataset, rec, seed)
            or [r.get("configuration") for r in saved.get("rows", [])] != cfgs
        ):
            raise RuntimeError("Incompatible resumed case: " + str(resultfile))
        if repeats and any(
            len(r.get("timing_seconds", {}).get(p, [])) != repeats
            for r in saved["rows"]
            for p in ["legacy", "tight"]
        ):
            raise RuntimeError(
                "Requested timing is absent from resumed case; use a separately planned output directory"
            )
        return saved
    f, x, common, times, mask, model_id = inputs(dataset, rec, seed)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in cfgs:
        name = cfg["name"]
        capture = (
            seed == 321
            and rec in ["01", "112", "13"]
            and dataset == "ltafdb"
            and cfg["policy"] == "full_fine"
        )
        for policy in ["legacy", "tight"]:
            new_solve(f, x[:16].copy(), common[:16].copy(), cfg, manifest, policy, capture=False)
        result = {p: new_solve(f, x, common, cfg, manifest, p, capture) for p in ["legacy", "tight"]}
        for field in ["spikes", "logit", "probability", "alarm"]:
            if not np.array_equal(result["legacy"][field], result["tight"][field]):
                raise RuntimeError("Reset propagation changed candidate " + field)
        equivalent = None
        if seed == 321 and dataset == "ltafdb" and rec in ["01", "112", "13"]:
            original = ex.solve_case(f, x, common, cfg, capture=bool(capture))
            fields = [
                "spikes",
                "logit",
                "probability",
                "alarm",
                "alarm_certified",
                "logit_lower",
                "logit_upper",
                "alarm_score_lower",
                "alarm_score_upper",
            ]
            equivalent = all(np.array_equal(result["legacy"][k], original[k]) for k in fields)
            if not equivalent:
                raise RuntimeError("Legacy clone mismatch")
            del original
        # Load the reference only after inference.
        with np.load(ROOT / f"results/comparisons/{model_id}/{dataset}/{rec}/full_reference.npz") as z:
            ref = {k: z[k].copy() for k in ["logit", "alarm"]}
        row = dict(
            name=name, configuration=cfg, candidate_identical=True, legacy_original_identical=equivalent
        )
        for policy, r in result.items():
            st, arrays = statistics(r, ref, mask, f["h"])
            arrays.update(
                time_seconds=times,
                mask=mask,
                spikes_packed=np.packbits(r["spikes"].reshape(-1), bitorder="little"),
                spike_shape=np.array(r["spikes"].shape),
            )
            if capture:
                arrays.update(
                    error_pre=r["error_pre"], error_post=r["error_post"], internal_certified=r["certified"]
                )
            np.savez_compressed(target / f"{name}_{policy}.npz", **arrays)
            row[policy] = st
        row["gain_pp"] = 100.0 * (row["tight"]["coverage"] - row["legacy"]["coverage"])
        row["removed_uncertain_events"] = row["legacy"]["uncertain_events"] - row["tight"]["uncertain_events"]
        row["restored_certified_frames"] = int(
            np.count_nonzero(result["tight"]["alarm_certified"] & ~result["legacy"]["alarm_certified"] & mask)
        )
        row["lost_certified_frames"] = int(
            np.count_nonzero(result["legacy"]["alarm_certified"] & ~result["tight"]["alarm_certified"] & mask)
        )
        # Shuffled timed calls exclude loading, diagnostics, JIT and serialization.
        del result
        if repeats:
            rng = np.random.default_rng(seed + int(rec.replace("_", "")[:6]) if rec.isdigit() else seed)
            timing = {p: [] for p in ["legacy", "tight"]}
            for repeat in range(repeats):
                for policy in rng.permutation(["legacy", "tight"]):
                    start = time.perf_counter()
                    r = new_solve(f, x, common, cfg, manifest, str(policy), False)
                    timing[str(policy)].append(time.perf_counter() - start)
                    del r
            row["timing_seconds"] = timing
            row["timing_medians"] = {p: float(np.median(v)) for p, v in timing.items()}
        rows.append(row)
        print(
            json.dumps(
                dict(
                    dataset=dataset,
                    record=rec,
                    seed=seed,
                    name=name,
                    gain_pp=row["gain_pp"],
                    uncertain_legacy=row["legacy"]["uncertain_events"],
                    uncertain_tight=row["tight"]["uncertain_events"],
                    radius_legacy=row["legacy"]["max_radius"],
                    radius_tight=row["tight"]["max_radius"],
                )
            ),
            flush=True,
        )
    saved = dict(dataset=dataset, record=rec, seed=seed, model_id=model_id, rows=rows, complete=True)
    write(resultfile, saved)
    return saved


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "replication", "external", "all"], default="pilot")
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.out is not None:
        OUT = args.out.resolve()
    manifest = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text())
    ex.configure_frozen(manifest)
    cfgs = [next(c for c in manifest["configurations"] if c["name"] == name) for name in NAMES]
    if args.stage == "pilot":
        cases = [("ltafdb", r, 321) for r in RECORDS]
    elif args.stage == "replication":
        cases = [("ltafdb", r, s) for s in [322, 323] for r in RECORDS]
    elif args.stage == "external":
        records = [p.stem for p in sorted((ROOT / "data/features/shdb-af").glob("*.npz"))][:3]
        cases = [("shdb-af", r, s) for s in [321, 322, 323] for r in records]
    else:
        cases = [("ltafdb", r, s) for s in [321, 322, 323] for r in RECORDS]
    env = dict(
        stage=args.stage,
        started_utc=datetime.now(timezone.utc).isoformat(),
        cases=cases,
        configurations=cfgs,
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        cpu=(
            next(
                (
                    s.split(":", 1)[1].strip()
                    for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")
                ),
                "unknown",
            )
            if Path("/proc/cpuinfo").exists()
            else platform.processor()
        ),
        thread_environment={
            k: os.environ[k]
            for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]
        },
        load_before=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        timing_repeats=args.repeats,
        timing_scope="Shuffled sequential paired full calls, warm JIT, no diagnostics; unrelated background processes not stopped; descriptive timing only.",
    )
    if (OUT / f"{args.stage}_plan.json").exists():
        previous = json.loads((OUT / f"{args.stage}_plan.json").read_text())
        if (
            previous["cases"] != [list(c) for c in cases]
            or previous["configurations"] != cfgs
            or previous["timing_repeats"] != args.repeats
        ):
            raise RuntimeError("Changed case/configuration/timing selection")
    else:
        write(OUT / f"{args.stage}_plan.json", env)
    pairs = [run_case(c, cfgs, manifest, args.repeats) for c in cases]
    write(
        OUT / f"{args.stage}_summary.json",
        dict(
            stage=args.stage,
            complete=True,
            cases=len(pairs),
            pairs=pairs,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            scope="Selected complete-record diagnostic; unchanged frozen model; real bounds evaluated in float64.",
        ),
    )
    print("COMPLETE " + args.stage, flush=True)


if __name__ == "__main__":
    main()
