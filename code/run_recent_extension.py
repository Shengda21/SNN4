"""Seven configurations with the refitted and quadrature banks, on the diagnostic pairs or on BUT CGM."""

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
from run_sparse_fine import ROOT, load_case, mean3, compact, write
import ecg_model as model
import ecg_reset_envelope as full
import ecg_inflated_bound as fine
import ecg_inflated_uniform as uniform
import ecg_mixed_bound as strict


def reference_path(case):
    return (
        ROOT
        / f"results/comparisons/fexternal_frac_a06_s{case['seed']}/{case['dataset']}/{case['record']}/full_reference.npz"
    )


def inputs(case):
    f, base, kw, mask = load_case(case["dataset"], case["record"], case["seed"])
    if case["dataset"] == "but-cgm":
        with np.load(ROOT / f"data/features/but-cgm/{case['record']}.npz") as z:
            assert np.all(z["y"] == -1), "Unlabelled external stream must retain unknown labels"
            mask = z["signal_mask"].astype(bool) & z["warmup_mask"].astype(bool)
    if not mask.any():
        raise ValueError("No eligible numerical endpoints")
    return f, base, kw, mask


def reference(case, base, kw, mask):
    path = reference_path(case)
    if not path.exists():
        if case["dataset"] != "but-cgm":
            raise FileNotFoundError(path)
        from ecg_reference import full_history

        r = full_history(base[0], kw["alpha"], kw["h"], kw["leak"], threshold=kw["theta"])
        phi = model.readout_features(r["spikes"], h=kw["h"], taus=kw["taus"])
        z = phi @ base[1] + base[2] + base[3]
        p = expit(z)
        score = mean3(p)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez_compressed(
                stream,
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
                            label_free=True,
                            precision="binary64 numerical reference; not outward rounded",
                        )
                    )
                ),
            )
        temp.replace(path)
    with np.load(path) as data:
        rz = data["logit"].copy()
        ra = data["alarm"].astype(bool)
        shape = tuple(data["spike_shape"])
        rs = np.unpackbits(data["spikes_packed"], bitorder="little")[: np.prod(shape)].reshape(shape)
    return rz, ra, rs, mean3(expit(rz))


def run(cfg, base, kw, banks, diagnostics):
    fit = banks["nominal_banks"][cfg["bank"]]
    common = dict(**kw, fit=fit, capture_diagnostics=diagnostics)
    if cfg["kind"] == "uniform":
        return full.fused_uniform(*base, groups=cfg["G"], **common)
    if cfg["kind"] == "inflated_uniform":
        return uniform.solve(*base, groups=cfg["G"], **common)
    common["error_fit"] = banks["error_banks"][str(cfg["Q"])]
    if cfg["kind"] == "inflated":
        return fine.solve(*base, **common)
    if cfg["kind"] == "mixed":
        return strict.solve(*base, **common)
    if cfg["kind"] == "full_fine":
        return full.solve(*base, reset_policy="tight", **common)
    raise ValueError(cfg["kind"])


def infer_case(case, plan, banks, outstr):
    out = Path(outstr)
    dest = out / case["dataset"] / str(case["seed"]) / case["record"]
    saved = dest / "summary.json"
    if saved.exists():
        data = json.loads(saved.read_text())
        if data.get("complete") and {r["id"] for r in data["rows"]} == {r["id"] for r in plan["arms"]}:
            return data["rows"]
        raise ValueError("Incomplete or incompatible existing case")
    f, base, kw, mask = inputs(case)
    rz, ra, rs, rp = reference(case, base, kw, mask)
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    candidates = {}
    for cfg in plan["arms"]:
        r = run(cfg, base, kw, banks, True)
        numeric = r["state_bytes"] + r["kernel_bytes"] + 96
        if numeric != cfg["bytes"] or (cfg["eligible"] and numeric > cfg["budget"]):
            raise ValueError("Budget ledger mismatch")
        wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != ra)))
        internal = int(np.sum(r["certified"] & (r["spikes"] != rs)))
        excess = float(
            max(
                0.0,
                np.max(r["logit_lower"] - rz),
                np.max(rz - r["logit_upper"]),
                np.max(r["alarm_score_lower"] - rp),
                np.max(rp - r["alarm_score_upper"]),
            )
        )
        if wrong or internal or excess > 5e-11:
            raise ValueError(f'Certificate violation {case} {cfg["id"]} {wrong} {internal} {excess}')
        candidate = (r["spikes"], r["logit"], r["alarm"])
        if cfg["bank"] in candidates:
            if not all(np.array_equal(a, b) for a, b in zip(candidate, candidates[cfg["bank"]])):
                raise ValueError("Same-bank candidate changed")
        else:
            candidates[cfg["bank"]] = tuple(x.copy() for x in candidate)
        row = dict(
            **case,
            **cfg,
            frames=len(mask),
            scored_frames=int(mask.sum()),
            certified_scored=int(np.sum(mask & r["alarm_certified"])),
            coverage=float(np.mean(r["alarm_certified"][mask])),
            uncertain=int(np.sum(~r["certified"])),
            wrong=wrong,
            internal_wrong=internal,
            max_excess=excess,
            spike_differences=int(np.sum(r["spikes"] != rs)),
            alarm_differences=int(np.sum(mask & (r["alarm"] != ra))),
        )
        compact(dest / (cfg["id"] + ".npz"), r, mask, kw)
        rows.append(row)
        print(
            json.dumps(
                dict(
                    event="arm",
                    dataset=case["dataset"],
                    record=case["record"],
                    seed=case["seed"],
                    arm=cfg["id"],
                    coverage=row["coverage"],
                )
            ),
            flush=True,
        )
        del r
    write(saved, dict(complete=True, rows=rows))
    return rows


def aggregate(plan, rows):
    result = {}
    for arm in plan["arms"]:
        rr = [r for r in rows if r["id"] == arm["id"]]
        if not rr:
            continue
        n = sum(r["scored_frames"] for r in rr)
        c = sum(r["certified_scored"] for r in rr)
        result[arm["id"]] = dict(
            **arm,
            pairs=len(rr),
            scored_frames=n,
            certified_scored=c,
            coverage=c / n,
            full_pairs=sum(r["scored_frames"] == r["certified_scored"] for r in rr),
            uncertain=sum(r["uncertain"] for r in rr),
            wrong=sum(r["wrong"] for r in rr),
            max_excess=max(r["max_excess"] for r in rr),
            spike_differences=sum(r["spike_differences"] for r in rr),
        )
        if all("warm_median" in r for r in rr):
            result[arm["id"]]["warm_sum"] = sum(r["warm_median"] for r in rr)
    return result


def collect(plan, out):
    rows = []
    for case in plan["cases"]:
        p = out / case["dataset"] / str(case["seed"]) / case["record"] / "summary.json"
        if p.exists():
            rows.extend(json.loads(p.read_text())["rows"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["infer", "timing"], default="infer")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    banks = json.loads((ROOT / plan["bank_path"]).read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "run_plan.json"
    if frozen.exists() and json.loads(frozen.read_text()) != plan:
        raise ValueError("Frozen plan changed")
    write(frozen, plan)
    if args.stage == "infer":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(infer_case, c, plan, banks, str(out)): c for c in plan["cases"]}
            for i, future in enumerate(as_completed(jobs), 1):
                future.result()
                write(out / "progress.json", dict(completed=i, total=len(jobs), phase="inference"))
                print("CASE_COMPLETE", i, len(jobs), flush=True)
    else:
        if plan["timing_repeats"] < 1:
            raise ValueError("This plan has no timing study")
        for i, case in enumerate(plan["cases"]):
            path = out / case["dataset"] / str(case["seed"]) / case["record"] / "summary.json"
            data = json.loads(path.read_text())
            if all(len(r.get("warm_times", [])) == plan["timing_repeats"] for r in data["rows"]):
                continue
            f, base, kw, mask = inputs(case)
            for cfg in plan["arms"]:
                run(cfg, base, kw, banks, False)
            times = {c["id"]: [] for c in plan["arms"]}
            rng = np.random.default_rng(plan["timing_seed"] + i)
            for repeat in range(plan["timing_repeats"]):
                for j in rng.permutation(len(plan["arms"])):
                    cfg = plan["arms"][j]
                    start = time.perf_counter()
                    r = run(cfg, base, kw, banks, False)
                    times[cfg["id"]].append(time.perf_counter() - start)
                    del r
            for row in data["rows"]:
                row.update(warm_times=times[row["id"]], warm_median=float(np.median(times[row["id"]])))
            write(path, data)
            print("TIMING_COMPLETE", i + 1, len(plan["cases"]), flush=True)
    rows = collect(plan, out)
    inference_complete = len(rows) == len(plan["cases"]) * len(plan["arms"])
    timed = plan["timing_repeats"] > 0
    complete = inference_complete and (not timed or all("warm_median" in r for r in rows))
    write(
        out / "summary.json",
        dict(
            schema="recent_extension_results_v1",
            complete=complete,
            inference_complete=inference_complete,
            plan=plan,
            rows=rows,
            summary=aggregate(plan, rows),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    print("STAGE_COMPLETE", args.stage, "COMPLETE", complete, flush=True)


if __name__ == "__main__":
    main()
