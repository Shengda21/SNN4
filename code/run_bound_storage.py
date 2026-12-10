"""Run the configurations of a storage plan (memory cap, banks, storage precision) on the diagnostic pairs."""

from __future__ import annotations
import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from run_sparse_fine import ROOT, load_case, mean3, write, compact
import ecg_reset_envelope as old
import ecg_grouped_error as grouped
import ecg_mixed_bound as mixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    out = args.out
    banks = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_plan.json").exists() and json.loads((out / "run_plan.json").read_text()) != plan:
        raise RuntimeError("Plan changed")
    write(out / "run_plan.json", plan)
    rows = []
    for ci, case in enumerate(plan["cases"]):
        ds, rec, seed = case["dataset"], case["record"], case["seed"]
        dest = out / ds / str(seed) / rec
        if (dest / "summary.json").exists():
            rows += json.loads((dest / "summary.json").read_text())["rows"]
            continue
        dest.mkdir(parents=True, exist_ok=True)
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

        def run(cfg, diag):
            fit = banks["nominal_banks"][cfg["bank"]]
            if cfg["kind"] == "uniform":
                return old.fused_uniform(*base, **kw, fit=fit, groups=cfg["G"], capture_diagnostics=diag)
            if cfg["kind"] == "inflated_uniform":
                import ecg_inflated_uniform as iu

                return iu.solve(*base, **kw, fit=fit, groups=cfg["G"], capture_diagnostics=diag)
            err = banks["error_banks"][str(cfg["Q"])]
            if cfg["kind"] == "grouped":
                return grouped.solve(
                    *base, **kw, fit=fit, error_fit=err, groups=cfg["G"], capture_diagnostics=diag
                )
            if cfg["kind"] == "inflated":
                import ecg_inflated_bound as inflated

                return inflated.solve(*base, **kw, fit=fit, error_fit=err, capture_diagnostics=diag)
            if cfg["kind"] == "mixed":
                return mixed.solve(*base, **kw, fit=fit, error_fit=err, capture_diagnostics=diag)
            return old.solve(
                *base, **kw, fit=fit, error_fit=err, capture_diagnostics=diag, reset_policy="tight"
            )

        outputs = {}
        for cfg in plan["arms"]:
            r = run(cfg, True)
            numeric = r["state_bytes"] + r["kernel_bytes"] + 96
            if numeric != cfg["bytes"]:
                raise RuntimeError(f'Ledger mismatch {cfg["id"]}: {numeric}')
            if cfg["eligible"] and numeric > cfg["budget"]:
                raise RuntimeError("Overbudget")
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
            internal_wrong = int(np.sum(r["certified"] & (r["spikes"] != rs)))
            if wrong or excess > 5e-11 or internal_wrong:
                raise RuntimeError("Invalid certificate")
            if cfg["bank"] in outputs:
                previous = outputs[cfg["bank"]]
                if not np.array_equal(r["spikes"], previous[0]) or not np.array_equal(
                    r["alarm"], previous[1]
                ):
                    raise RuntimeError("Same bank candidate changed")
            else:
                outputs[cfg["bank"]] = (r["spikes"].copy(), r["alarm"].copy())
            row = dict(
                **case,
                **cfg,
                frames=len(mask),
                scored_frames=int(mask.sum()),
                certified_scored=int(np.sum(mask & r["alarm_certified"])),
                coverage=float(np.mean(r["alarm_certified"][mask])),
                uncertain=int(np.sum(~r["certified"])),
                wrong=wrong,
                internal_wrong=internal_wrong,
                max_excess=excess,
                spike_differences=int(np.sum(r["spikes"] != rs)),
                alarm_differences=int(np.sum(mask & (r["alarm"] != ra))),
            )
            compact(dest / (cfg["id"] + ".npz"), r, mask, kw)
            if ci < 3 and cfg["kind"] in ["mixed", "inflated", "full_fine", "inflated_uniform", "uniform"]:
                np.savez_compressed(
                    dest / (cfg["id"] + "__bounds.npz"), error_pre=r["error_pre"], error_post=r["error_post"]
                )
            case_rows.append(row)
            print(
                json.dumps(
                    dict(
                        phase="inference",
                        dataset=ds,
                        record=rec,
                        seed=seed,
                        arm=cfg["id"],
                        coverage=row["coverage"],
                        unknown=row["uncertain"],
                    )
                ),
                flush=True,
            )
        timings = {c["id"]: [] for c in plan["arms"]}
        for cfg in plan["arms"]:
            run(cfg, False)
        rng = np.random.default_rng(plan["timing_seed"] + ci + seed)
        for repeat in range(plan["timing_repeats"]):
            for j in rng.permutation(len(plan["arms"])):
                cfg = plan["arms"][j]
                start = time.perf_counter()
                r = run(cfg, False)
                timings[cfg["id"]].append(time.perf_counter() - start)
                del r
        for row in case_rows:
            row.update(warm_times=timings[row["id"]], warm_median=float(np.median(timings[row["id"]])))
        write(dest / "summary.json", dict(complete=True, rows=case_rows))
        rows += case_rows
        write(out / "progress.json", dict(completed=ci + 1, total=len(plan["cases"]), rows=rows))
        print(f'CASE_COMPLETE {ci+1}/{len(plan["cases"])}', flush=True)
    summary = {}
    for cfg in plan["arms"]:
        rr = [r for r in rows if r["id"] == cfg["id"]]
        n = sum(r["scored_frames"] for r in rr)
        c = sum(r["certified_scored"] for r in rr)
        summary[cfg["id"]] = dict(
            **cfg,
            pairs=len(rr),
            scored_frames=n,
            certified_scored=c,
            coverage=c / n,
            full_pairs=sum(r["coverage"] == 1 for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            warm_sum=sum(r["warm_median"] for r in rr),
            spike_differences=sum(r["spike_differences"] for r in rr),
        )
    write(out / "summary.json", dict(complete=True, plan=plan, summary=summary, rows=rows))
    print(json.dumps(summary), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
