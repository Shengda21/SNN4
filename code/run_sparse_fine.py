"""Fine error histories for a calibrated subset of neurons under a memory cap; also provides the shared case loader."""

from __future__ import annotations
import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse, json, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy.special import expit
from numba import njit
import ecg_model as model
import ecg_reset_envelope as uniform
import ecg_sparse_fine as sparse

ROOT = Path(__file__).resolve().parents[1]
TOL = 5e-11


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
        )
        + "\n"
    )


def mean3(x):
    y = x.copy()
    y[1:] += x[:-1]
    y[2:] += x[:-2]
    return y / np.minimum(np.arange(len(x)) + 1, 3)


def load_case(ds, rec, seed):
    with np.load(ROOT / f"results/task/models/fexternal_frac_a06_s{seed}.npz") as z:
        f = {k: z[k].copy() for k in z.files}
    with np.load(ROOT / f"data/features/{ds}/{rec}.npz") as z:
        X = z["X"]
        mask = z["mask"].astype(bool) & np.isin(z["y"], [0, 1])
    alpha, h, leak, theta, kappa = (
        float(f[k]) for k in ["alpha", "h", "leak", "threshold", "probability_threshold"]
    )
    _, eta = model.coefficients(alpha, h, leak)
    std = np.clip((X - f["mean"]) / f["scale"], -5.0, 5.0)
    x = np.ascontiguousarray((0.40 + 0.65 * np.tanh(std @ f["W"] + f["projection_bias"])) / eta)
    base = (x, f["head"], float(f["bias"]), np.ascontiguousarray(std @ f["common_weights"]))
    kw = dict(alpha=alpha, h=h, leak=leak, theta=theta, taus=f["taus"], probability_threshold=kappa)
    return f, base, kw, mask


@njit(cache=True)
def losses(spikes, cert, head, decay):
    """Per-neuron lower/upper logit displacement from the fixed candidate."""
    T, D = spikes.shape
    M = len(decay)
    lo = np.zeros((T, D))
    hi = np.zeros((T, D))
    a = np.zeros((D, M))
    b = np.zeros((D, M))
    for n in range(T):
        for d in range(D):
            for m in range(M):
                w = head[d * M + m]
                s = spikes[n, d]
                p = 1.0 - decay[m]
                dl = 0.0
                dh = 0.0
                if not cert[n, d]:
                    dl = w * s if w >= 0.0 else -w * (1.0 - s)
                    dh = w * (1.0 - s) if w >= 0.0 else -w * s
                a[d, m] = decay[m] * a[d, m] + p * dl
                b[d, m] = decay[m] * b[d, m] + p * dh
                lo[n, d] += a[d, m]
                hi[n, d] += b[d, m]
    return lo, hi


def calls(base, kw, fit, err, ids, groups=32, capture=True):
    return sparse.solve(
        *base,
        fit=fit,
        error_fit=err,
        selected_ids=np.array(sorted(ids), np.int64),
        groups=groups,
        capture_diagnostics=capture,
        **kw,
    )


def ranks(score, head):
    return np.lexsort((np.arange(len(score)), -head, -score)).tolist()


def calibrate(plan, banks, out):
    saved = out / "selection.json"
    if saved.exists():
        print("SELECTION_ALREADY_FROZEN", flush=True)
        return
    records = plan["calibration_records"]
    configs = plan["configs"]
    results = {}
    for seed in plan["seeds"]:
        for cfg in configs:
            key = f"{seed}/{cfg['id']}"
            D = 64
            sums = {
                k: np.zeros(D)
                for k in ["unknown_count", "reducible_count", "decision_deficit", "logit_width"]
            }
            details = []
            fit = banks["nominal_banks"][cfg["nominal_bank_id"]]
            err = banks["error_banks"][str(cfg["Q"])]
            for rec in records:
                f, base, kw, mask = load_case("afdb", rec, seed)
                coarse = uniform.fused_uniform(*base, fit=fit, groups=32, capture_diagnostics=True, **kw)
                fine = calls(base, kw, fit, err, range(D))
                if not np.array_equal(coarse["spikes"], fine["spikes"]):
                    raise RuntimeError("Candidate changed")
                if np.any(coarse["certified"] & ~fine["certified"]):
                    raise RuntimeError("Internal inclusion failed")
                if np.any(coarse["alarm_certified"] & ~fine["alarm_certified"]):
                    raise RuntimeError("Output inclusion failed")
                decay = np.exp(-kw["h"] / f["taus"])
                lc, hc = losses(coarse["spikes"], coarse["certified"], f["head"], decay)
                lf, hf = losses(fine["spikes"], fine["certified"], f["head"], decay)
                if (
                    max(
                        np.max(np.abs(coarse["logit"] - lc.sum(1) - coarse["logit_lower"])),
                        np.max(np.abs(coarse["logit"] + hc.sum(1) - coarse["logit_upper"])),
                    )
                    > TOL
                ):
                    raise RuntimeError("Readout reconstruction failed")
                gl = lc - lf
                gh = hc - hf
                alarm = coarse["alarm"]
                tau = kw["probability_threshold"]
                # Use the same expit/mean3 path on both sides; mixing in the solver sigmoid
                # gives ~1e-20 score differences on unchanged intervals.
                deficit = np.where(
                    alarm,
                    np.maximum(0.0, tau - mean3(expit(coarse["logit_lower"]))),
                    np.maximum(0.0, mean3(expit(coarse["logit_upper"])) - tau),
                )
                scores = np.zeros(D)
                for d in range(D):
                    if not np.any(gl[:, d]) and not np.any(gh[:, d]):
                        continue
                    sl = mean3(expit(coarse["logit_lower"] + gl[:, d]))
                    su = mean3(expit(coarse["logit_upper"] - gh[:, d]))
                    new = np.where(alarm, np.maximum(0.0, tau - sl), np.maximum(0.0, su - tau))
                    scores[d] = np.mean(np.maximum(0.0, deficit - new))
                sums["decision_deficit"] += scores
                sums["unknown_count"] += np.mean(~coarse["certified"], axis=0)
                sums["reducible_count"] += np.mean(~coarse["certified"] & fine["certified"], axis=0)
                sums["logit_width"] += np.mean(gl + gh, axis=0)
                details.append(
                    dict(
                        record=rec,
                        frames=len(mask),
                        coarse_coverage=float(np.mean(coarse["alarm_certified"])),
                        fine_coverage=float(np.mean(fine["alarm_certified"])),
                        uncertain=int(np.sum(~coarse["certified"])),
                    )
                )
                print(
                    json.dumps(dict(phase="calibration", seed=seed, config=cfg["id"], **details[-1])),
                    flush=True,
                )
            head = np.sum(np.abs(f["head"].reshape(D, -1)), axis=1)
            allranks = {k: ranks(v, head) for k, v in sums.items()}
            allranks["head"] = ranks(head, head)
            allranks["spread"] = list(map(int, np.argsort((np.arange(D) * 37) % D)))
            for rseed in plan["random_seeds"]:
                allranks[f"random_{rseed}"] = np.random.default_rng(rseed + seed).permutation(D).tolist()
            selections = {k: sorted(v[: cfg["S"]]) for k, v in allranks.items()}
            results[key] = dict(
                seed=seed,
                config=cfg,
                rankings=allranks,
                selections=selections,
                scores={k: (v / len(records)).tolist() for k, v in sums.items()},
                calibration=details,
            )
            write(out / "calibration_progress.json", results)
    write(
        saved,
        dict(
            schema="sparse_fine_selection_v1",
            frozen_utc=datetime.now(timezone.utc).isoformat(),
            plan=plan,
            selection=results,
            scope="AFDB only; equal recording mass; all frames; no external outputs or references used.",
        ),
    )
    print("SELECTION_FROZEN", flush=True)


def compact(path, r, mask, kw):
    fields = [
        "logit",
        "logit_lower",
        "logit_upper",
        "alarm",
        "alarm_certified",
        "alarm_score_lower",
        "alarm_score_upper",
    ]
    arrays = {k: r[k] for k in fields}
    arrays.update(
        spikes_packed=np.packbits(r["spikes"].ravel(), bitorder="little"),
        internal_certified_packed=np.packbits(r["certified"].ravel(), bitorder="little"),
        spike_shape=np.array(r["spikes"].shape),
        scored_mask=mask,
        probability_threshold=kw["probability_threshold"],
    )
    arrays.update(
        runtime_state_dtype=np.asarray(r.get("bound_state_dtype", "float64")),
        store_rounding=np.asarray(r.get("store_rounding", "float64_nearest")),
        numeric_bytes=np.asarray(r["state_bytes"] + r["kernel_bytes"] + 96),
        positive_dot_mode=np.asarray(r.get("positive_dot_mode", "legacy")),
        provider_schema=np.asarray(r.get("schema", "unknown")),
    )
    for key in ["inflation_constants", "state_dtypes"]:
        if key in r:
            arrays[key + "_json"] = np.asarray(json.dumps(r[key]))
    finals = {
        key: str(value.dtype)
        for key, value in r.items()
        if key.endswith("_final") and isinstance(value, np.ndarray)
    }
    arrays["runtime_positive_array_dtypes_json"] = np.asarray(json.dumps(finals))
    np.savez_compressed(path, **arrays)


def evaluate(plan, banks, out):
    frozen = json.loads((out / "selection.json").read_text())
    if frozen["plan"] != plan:
        raise RuntimeError("Plan mismatch")
    rows = []
    for ci, case in enumerate(plan["evaluation_cases"]):
        ds, rec, seed = case["dataset"], case["record"], case["seed"]
        dest = out / "evaluation" / ds / str(seed) / rec
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "summary.json").exists():
            rows += json.loads((dest / "summary.json").read_text())["rows"]
            continue
        f, base, kw, mask = load_case(ds, rec, seed)
        with np.load(
            ROOT / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz"
        ) as z:
            rz = z["logit"].copy()
            ra = z["alarm"].astype(bool)
            rs = np.unpackbits(z["spikes_packed"], bitorder=str(z["spike_bitorder"]))[
                : np.prod(z["spike_shape"])
            ].reshape(z["spike_shape"])
        rp = mean3(expit(rz))
        case_rows = []
        for cfg in plan["configs"]:
            fit = banks["nominal_banks"][cfg["nominal_bank_id"]]
            err = banks["error_banks"][str(cfg["Q"])]
            sel = frozen["selection"][f"{seed}/{cfg['id']}"]
            coarse = uniform.fused_uniform(*base, fit=fit, groups=32, capture_diagnostics=True, **kw)
            policies = [("uniform_g32", [], 32), ("uniform_more_groups", [], cfg["extra_groups"])]
            policies += [(k, sel["selections"][k], 32) for k in plan["policies"]]
            runs = []
            for name, ids, groups in policies:
                if name.startswith("uniform"):
                    r = uniform.fused_uniform(*base, fit=fit, groups=groups, capture_diagnostics=True, **kw)
                else:
                    r = calls(base, kw, fit, err, ids, groups)
                nbytes = r["state_bytes"] + r["kernel_bytes"] + 96
                if nbytes > cfg["budget"]:
                    raise RuntimeError("Over budget")
                if not np.array_equal(r["spikes"], coarse["spikes"]) or not np.array_equal(
                    r["alarm"], coarse["alarm"]
                ):
                    raise RuntimeError("Candidate changed")
                wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != ra)))
                excess = float(
                    max(
                        0.0,
                        np.max(r["logit_lower"] - rz),
                        np.max(rz - r["logit_upper"]),
                        np.max(r["alarm_score_lower"] - rp),
                        np.max(rp - r["alarm_score_upper"]),
                    )
                )
                if wrong or excess > TOL:
                    raise RuntimeError("Invalid certificate")
                lost = int(np.sum(coarse["alarm_certified"] & ~r["alarm_certified"]))
                if not name.startswith("uniform") and lost:
                    raise RuntimeError("Lost old certificate")
                row = dict(
                    **case,
                    config=cfg["id"],
                    policy=name,
                    selected_ids=ids,
                    groups=groups,
                    numeric_bytes=nbytes,
                    frames=len(mask),
                    scored_frames=int(mask.sum()),
                    certified_scored=int(np.sum(mask & r["alarm_certified"])),
                    coverage=float(np.mean(r["alarm_certified"][mask])),
                    uncertain=int(np.sum(~r["certified"])),
                    wrong=wrong,
                    max_excess=excess,
                    lost_from_g32=lost,
                    gained_from_g32=int(np.sum(mask & ~coarse["alarm_certified"] & r["alarm_certified"])),
                    actual_spike_differences=int(np.sum(r["spikes"] != rs)),
                    actual_alarm_differences=int(np.sum(mask & (r["alarm"] != ra))),
                )
                compact(dest / f"{cfg['id']}__{name}.npz", r, mask, kw)
                case_rows.append(row)
                runs.append((name, ids, groups, row))
                print(
                    json.dumps(
                        dict(
                            phase="evaluation",
                            dataset=ds,
                            record=rec,
                            seed=seed,
                            config=cfg["id"],
                            policy=name,
                            coverage=row["coverage"],
                            gain=row["gained_from_g32"],
                        )
                    ),
                    flush=True,
                )
                del r
            # Warm all paths, then shuffle the three timed repetitions.
            elapsed = {name: [] for name, _, _, _ in runs}

            def timed(name, ids, groups):
                start = time.perf_counter()
                if name.startswith("uniform"):
                    r = uniform.fused_uniform(*base, fit=fit, groups=groups, capture_diagnostics=False, **kw)
                else:
                    r = calls(base, kw, fit, err, ids, groups, False)
                return time.perf_counter() - start

            for name, ids, groups, _ in runs:
                timed(name, ids, groups)
            rng = np.random.default_rng(plan["timing_seed"] + seed + ci)
            for repeat in range(plan["timing_repeats"]):
                for j in rng.permutation(len(runs)):
                    name, ids, groups, row = runs[j]
                    elapsed[name].append(timed(name, ids, groups))
            for name, _, _, row in runs:
                row.update(warm_times=elapsed[name], warm_median=float(np.median(elapsed[name])))
        write(dest / "summary.json", dict(complete=True, rows=case_rows))
        rows += case_rows
        write(
            out / "evaluation_progress.json",
            dict(completed=ci + 1, total=len(plan["evaluation_cases"]), rows=rows),
        )
        print(f'CASE_COMPLETE {ci+1}/{len(plan["evaluation_cases"])}', flush=True)
    groups = {}
    for r in rows:
        groups.setdefault(r["config"] + "/" + r["policy"], []).append(r)
    summary = {}
    for key, rr in groups.items():
        scored = sum(r["scored_frames"] for r in rr)
        certified = sum(r["certified_scored"] for r in rr)
        summary[key] = dict(
            pairs=len(rr),
            scored=scored,
            certified=certified,
            coverage=certified / scored,
            full_pairs=sum(r["coverage"] == 1 for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            gain=sum(r["gained_from_g32"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            numeric_bytes=sorted(set(r["numeric_bytes"] for r in rr)),
            warm_sum=sum(r["warm_median"] for r in rr),
        )
    write(out / "summary.json", dict(complete=True, plan=plan, summary=summary, rows=rows))
    print(json.dumps(summary), flush=True)
    print("COMPLETE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["calibrate", "evaluate", "all"], default="all")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    banks = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ["calibrate", "all"]:
        calibrate(plan, banks, args.out)
    if args.stage in ["evaluate", "all"]:
        evaluate(plan, banks, args.out)


if __name__ == "__main__":
    main()
