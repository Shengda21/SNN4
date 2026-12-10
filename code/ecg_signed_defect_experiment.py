"""Signed-defect bank and refitted nonnegative bank on the diagnostic pairs."""

from __future__ import annotations
import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse, json, math, time, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy.special import expit
import ecg_signed_defect as signed
import ecg_reset_envelope as old
import ecg_model as model

ROOT = Path(__file__).resolve().parents[1]
ARMS = [
    "signed_defect",
    "center_off",
    "forcing_only",
    "signed_positive",
    "signed_refit",
    "old_fullfine64",
    "uniform64_g64",
    "uniform105_g32",
    "uniform229_g58",
    "positive_refit_fullfine",
    "positive_refit_uniform",
]
IDENTITY = {
    "signed_defect",
    "center_off",
    "forcing_only",
    "signed_positive",
    "old_fullfine64",
    "uniform64_g64",
}


def mean3(x):
    y = x.copy()
    y[1:] += x[:-1]
    y[2:] += x[:-2]
    return y / np.minimum(np.arange(len(x)) + 1, 3)


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def longest_unknown(cert, mask, h):
    u = ~cert
    edges = np.diff(np.r_[False, u, False].astype(np.int8))
    a = np.flatnonzero(edges == 1)
    b = np.flatnonzero(edges == -1)
    return max((float((j - i) * h) for i, j in zip(a, b) if np.any(mask[i:j])), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mechanism", "validation"], default="mechanism")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text())
    defect = json.loads((ROOT / "protocol/signed_defect_bank_v1.json").read_text())
    plan = json.loads((ROOT / "protocol/signed_defect_plan.json").read_text())
    extras = json.loads((ROOT / "protocol/signed_defect_baseline_residuals.json").read_text())
    banks = {k: dict(v) for k, v in manifest["banks"].items()}
    banks["64"]["epsilon"] += 1e-14
    for rank in ["105", "229"]:
        banks[rank]["epsilon"] = extras[rank]["padded_eps"]
    error = dict(manifest["error_banks"]["16"])
    error["epsilon"] += 1e-10
    cases = plan["stages"][0 if args.stage == "mechanism" else 1]["pairs"]
    env = dict(
        started_utc=datetime.now(timezone.utc).isoformat(),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        cpu=next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        ),
        stage=args.stage,
        arms=ARMS,
        cases=cases,
        protocol=plan,
        private_epsilons={k: v["epsilon"] for k, v in banks.items()},
        error_epsilon=error["epsilon"],
        scope="One numerical thread; complete inference then reference check; warm shuffled 3 repeats; numeric storage subbudget, not process RAM.",
    )
    if args.stage == "validation":
        env["development_selection"] = json.loads(
            (ROOT / "protocol/signed_defect_simple_extension.json").read_text()
        )
    write(out / "run_manifest.json", env)
    allcases = []
    for case in cases:
        ds, rec, seed = case["dataset"], case["record"], case["seed"]
        caseout = out / ds / str(seed) / rec
        caseout.mkdir(parents=True)
        with np.load(ROOT / f"results/task/models/fexternal_frac_a06_s{seed}.npz") as z:
            f = {k: z[k].copy() for k in z.files}
        with np.load(ROOT / f"data/features/{ds}/{rec}.npz") as z:
            X = z["X"]
            mask = z["mask"].astype(bool) & np.isin(z["y"], [0, 1])
            times = z["t"]
        alpha, h, leak, theta, kappa = (
            float(f[k]) for k in ["alpha", "h", "leak", "threshold", "probability_threshold"]
        )
        q, eta = model.coefficients(alpha, h, leak)
        std = np.clip((X - f["mean"]) / f["scale"], -5, 5)
        x = np.ascontiguousarray((0.40 + 0.65 * np.tanh(std @ f["W"] + f["projection_bias"])) / eta)
        common = np.ascontiguousarray(std @ f["common_weights"])
        kw = dict(alpha=alpha, h=h, leak=leak, theta=theta, taus=f["taus"], probability_threshold=kappa)

        def run(arm, capture=False):
            base = (x, f["head"], float(f["bias"]), common)
            if arm in ["signed_defect", "center_off", "forcing_only", "signed_positive", "signed_refit"]:
                df = defect["positive_defect_bank"] if arm == "signed_positive" else defect
                return signed.solve(
                    *base,
                    fit=banks["64"],
                    error_fit=error,
                    defect_fit=df,
                    groups=32,
                    center_enabled=arm in ["signed_defect", "signed_positive"],
                    forcing_only=arm == "forcing_only",
                    refit_nominal=arm == "signed_refit",
                    capture_diagnostics=capture,
                    **kw,
                )
            if arm in ["old_fullfine64", "positive_refit_fullfine"]:
                fit = banks["64"] if arm == "old_fullfine64" else defect["positive_refitted_fit"]
                return old.solve(
                    *base,
                    fit=fit,
                    error_fit=error,
                    error_rank=16,
                    policy="full_fine",
                    reset_policy="tight",
                    capture_diagnostics=capture,
                    **kw,
                )
            rank, g = {
                "uniform64_g64": ("64", 64),
                "uniform105_g32": ("105", 32),
                "uniform229_g58": ("229", 58),
                "positive_refit_uniform": ("refit", 64),
            }[arm]
            fit = defect["positive_refitted_fit"] if rank == "refit" else banks[rank]
            return old.fused_uniform(
                *base, fit=fit, groups=g, reset_policy="tight", capture_diagnostics=capture, **kw
            )

        baseline = run("old_fullfine64")
        base_spikes = baseline["spikes"].copy()
        base_logit = baseline["logit"].copy()
        base_alarm = baseline["alarm"].copy()
        base_cert = baseline["alarm_certified"].copy()
        del baseline
        rows = []
        for arm in ARMS:
            capture = arm in [
                "signed_defect",
                "center_off",
                "forcing_only",
                "signed_positive",
                "signed_refit",
            ]
            r = run(arm, capture)
            # Load the reference only after inference.
            with np.load(
                ROOT / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz"
            ) as z:
                ref_logit = z["logit"]
                ref_alarm = z["alarm"].astype(bool)
                ref_spikes = np.unpackbits(z["spikes_packed"], bitorder=str(z["spike_bitorder"]))[
                    : np.prod(z["spike_shape"])
                ].reshape(z["spike_shape"])
            ref_score = mean3(expit(ref_logit))
            score = mean3(r["probability"])
            cert = r["alarm_certified"]
            wrong = int(np.sum(cert & (r["alarm"] != ref_alarm)))
            lexcess = float(
                max(0, np.max(r["logit_lower"] - ref_logit), np.max(ref_logit - r["logit_upper"]))
            )
            sexcess = float(
                max(0, np.max(r["alarm_score_lower"] - ref_score), np.max(ref_score - r["alarm_score_upper"]))
            )
            violations = int(
                np.sum(
                    (ref_logit < r["logit_lower"] - 5e-11)
                    | (ref_logit > r["logit_upper"] + 5e-11)
                    | (ref_score < r["alarm_score_lower"] - 5e-11)
                    | (ref_score > r["alarm_score_upper"] + 5e-11)
                )
            )
            identity = bool(
                np.array_equal(r["spikes"], base_spikes)
                and np.array_equal(r["logit"], base_logit)
                and np.array_equal(r["alarm"], base_alarm)
            )
            if wrong or violations or (arm in IDENTITY and not identity):
                raise RuntimeError(
                    f"Safety/identity failed {ds}/{rec}/{seed}/{arm}: {wrong},{violations},{identity},{lexcess}"
                )
            numeric = int(r["state_bytes"] + r["kernel_bytes"] + 96)
            if numeric > 65536:
                raise RuntimeError(f"Budget exceeded {arm}: {numeric}")
            radius = np.maximum(score - r["alarm_score_lower"], r["alarm_score_upper"] - score)
            row = dict(
                **case,
                arm=arm,
                frames=len(x),
                scored_frames=int(mask.sum()),
                certified_scored=int(np.sum(cert & mask)),
                coverage=float(np.mean(cert[mask])),
                uncertain_events=r["stats"]["uncertain_spikes"],
                wrong_certified=wrong,
                max_logit_excess=lexcess,
                max_score_excess=sexcess,
                violations_beyond_slack=violations,
                longest_unknown_seconds=longest_unknown(cert, mask, h),
                max_score_radius=float(radius.max()),
                numeric_bytes=numeric,
                candidate_identity=identity,
                candidate_original_spike_differences=int(np.sum(r["spikes"] != base_spikes)),
                candidate_reference_spike_differences=int(np.sum(r["spikes"] != ref_spikes)),
                candidate_original_alarm_differences=int(np.sum(r["alarm"] != base_alarm)),
                gained_certifications=int(np.sum(cert & ~base_cert & mask)),
                lost_certifications=int(np.sum(~cert & base_cert & mask)),
                epsilon=r["epsilon"],
                stats=r["stats"],
            )
            arrays = dict(
                alarm=r["alarm"],
                alarm_certified=cert,
                score=score,
                lower=r["alarm_score_lower"],
                upper=r["alarm_score_upper"],
                logit=r["logit"],
                logit_lower=r["logit_lower"],
                logit_upper=r["logit_upper"],
                spikes_packed=np.packbits(r["spikes"].ravel(), bitorder="little"),
                spike_shape=np.array(r["spikes"].shape),
                time_seconds=times,
                scored_mask=mask,
            )
            if capture:
                ix = np.argwhere(~r["certified"])
                row["first_unknown"] = ix[0].tolist() if len(ix) else None
                chosen = np.unique(np.r_[50, ix[:, 1] if len(ix) else []]).astype(int)
                arrays.update(
                    diagnostic_neurons=chosen,
                    internal_certified_packed=np.packbits(r["certified"].ravel(), bitorder="little"),
                )
                for field in ["voltage", "center_pre", "radius_pre", "center_post", "radius_post"]:
                    arrays[field] = r[field][:, chosen]
                row.update(
                    max_center_pre=float(np.max(abs(r["center_pre"]))),
                    max_radius_pre=float(r["radius_pre"].max()),
                    max_radius_post=float(r["radius_post"].max()),
                    state_items=r["state_items"],
                    kernel_items=r["kernel_items"],
                )
            np.savez_compressed(caseout / (arm + ".npz"), **arrays)
            rows.append(row)
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in [
                            "dataset",
                            "record",
                            "seed",
                            "arm",
                            "coverage",
                            "uncertain_events",
                            "numeric_bytes",
                            "wrong_certified",
                            "longest_unknown_seconds",
                        ]
                    }
                ),
                flush=True,
            )
            del r, arrays
        # All signatures are compiled; time the calls without diagnostics.
        timing = {a: [] for a in ARMS}
        rng = np.random.default_rng(seed + sum(map(ord, rec)))
        for repeat in range(3):
            for arm in rng.permutation(ARMS):
                started = time.perf_counter()
                r = run(str(arm), False)
                timing[str(arm)].append(time.perf_counter() - started)
                del r
        for row in rows:
            row.update(warm_seconds_3=timing[row["arm"]], warm_median=float(np.median(timing[row["arm"]])))
        result = dict(**case, complete=True, rows=rows)
        write(caseout / "summary.json", result)
        allcases.append(result)
        write(
            out / "progress.json", dict(completed_cases=len(allcases), total_cases=len(cases), cases=allcases)
        )
    write(
        out / "summary.json",
        dict(
            complete=True,
            stage=args.stage,
            cases=allcases,
            completed_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    print("COMPLETE " + args.stage, flush=True)


if __name__ == "__main__":
    main()
