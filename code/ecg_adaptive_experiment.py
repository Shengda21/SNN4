"""Error-history experiments on the trained models; ecg_reset_experiment.py reuses its case runner."""

from __future__ import annotations
import argparse, json, time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import ecg_model as model
import ecg_asymmetric_history as adaptive
from ecg_compare import _load_model, _bound_check
from ecg_revision_mechanism import spans, write_json

SCHEMA = "adaptive_asymmetric_error_history_v4"
FROZEN_BANKS = None


def configure_frozen(manifest):
    global FROZEN_BANKS
    FROZEN_BANKS = manifest


def configs(pilot=False, frozen=None):
    if frozen is not None:
        return frozen["configurations"]
    configuration = []
    for rank in (48, 64, 105, 229):
        K = len(adaptive.pruned_bank(0.6, rank)["weights"])
        kernel = 8 * (8 + 2 * K + 3)
        base = 8 * (K * 64 + 2 * 8 * 64 + 8 * 64 + 3 * 64 * 3) + 96
        for groups in (0, 16, 32, 64):
            configuration.append(
                dict(
                    name=f"uniform_r{rank}_g{groups}",
                    rank=rank,
                    groups=groups,
                    policy="uniform",
                    slots=0,
                    error_rank=0,
                )
            )
        if rank in (48, 64):
            configuration.append(
                dict(name=f"three_r{rank}", rank=rank, groups=64, policy="three_trace", slots=0, error_rank=0)
            )
            for error_rank in (12, 16, 18):
                for policy in ("full_fine", "adaptive"):
                    configuration.append(
                        dict(
                            name=f"{policy}_r{rank}_e{error_rank}",
                            rank=rank,
                            groups=64,
                            policy=policy,
                            slots=0,
                            error_rank=error_rank,
                        )
                    )
    return configuration


def load_case(path, root):
    meta = json.loads(path.read_text(encoding="utf-8"))
    frozen = _load_model(root / "results/task/models" / f"{meta['model_id']}.npz")
    with np.load(root / "data/features" / meta["dataset"] / f"{meta['record']}.npz", allow_pickle=False) as z:
        X = z["X"]
        y = z["y"]
        mask = z["mask"].astype(bool)
        times = z["t"]
    with np.load(path.parent / "full_reference.npz", allow_pickle=False) as z:
        ref = {k: z[k].copy() for k in ["alarm", "logit", "spikes_packed", "spike_shape"]}
    currents, standardized = model.currents_from_features(
        X,
        frozen["mean"],
        frozen["scale"],
        frozen["W"],
        frozen["projection_bias"],
        alpha=frozen["alpha"],
        h=frozen["h"],
        leak=frozen["leak"],
    )
    common = standardized @ frozen["common_weights"]
    return meta, frozen, currents, common, mask & ((y == 0) | (y == 1)), times, ref


def solve_case(frozen, x, common, cfg, capture=False):
    fit = (
        FROZEN_BANKS["banks"][str(cfg["rank"])]
        if FROZEN_BANKS
        else adaptive.pruned_bank(frozen["alpha"], rank=cfg["rank"])
    )
    if cfg["policy"] == "three_trace":
        r = adaptive.fused_three(
            x,
            frozen["head"],
            frozen["bias"],
            common,
            alpha=frozen["alpha"],
            h=frozen["h"],
            leak=frozen["leak"],
            theta=frozen["threshold"],
            taus=frozen["taus"],
            fit=fit,
            probability_threshold=frozen["probability_threshold"],
        )
        return r
    if cfg["policy"] == "uniform":
        return adaptive.fused_uniform(
            x,
            frozen["head"],
            frozen["bias"],
            common,
            alpha=frozen["alpha"],
            h=frozen["h"],
            leak=frozen["leak"],
            theta=frozen["threshold"],
            taus=frozen["taus"],
            fit=fit,
            groups=cfg["groups"],
            probability_threshold=frozen["probability_threshold"],
        )
    error_fit = FROZEN_BANKS["error_banks"][str(cfg["error_rank"])] if FROZEN_BANKS else None
    return adaptive.solve(
        x,
        frozen["head"],
        frozen["bias"],
        common,
        alpha=frozen["alpha"],
        h=frozen["h"],
        leak=frozen["leak"],
        theta=frozen["threshold"],
        taus=frozen["taus"],
        fit=fit,
        error_fit=error_fit,
        error_rank=cfg["error_rank"],
        policy=cfg["policy"],
        probability_threshold=frozen["probability_threshold"],
        capture_diagnostics=capture,
    )


def evaluate(path, root, out, configuration):
    meta, frozen, x, common, mask, times, ref = load_case(path, root)
    target = out / "pairs" / meta["model_id"] / meta["dataset"] / meta["record"] / "adaptive.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["schema"] != SCHEMA or saved["configurations"] != configuration or not saved["complete"]:
            raise ValueError("Incompatible resumed run")
        return saved
    # Warm up outside the timed calls.
    solve_case(frozen, x[:16].copy(), common[:16].copy(), configuration[-1])
    reference_spikes = np.unpackbits(ref["spikes_packed"], bitorder="little")[
        : int(np.prod(ref["spike_shape"]))
    ].reshape(ref["spike_shape"])
    rows = []
    nominal = {}
    for cfg in configuration:
        r = solve_case(frozen, x, common, cfg)
        cert = r["alarm_certified"]
        alarm = r["alarm"]
        check = _bound_check(ref["logit"], r["logit_lower"], r["logit_upper"])
        wrong = int(np.count_nonzero(cert & (alarm != ref["alarm"])))
        if wrong or check["violation_count_beyond_diagnostic_slack"]:
            raise ValueError(f"Invalid passed test: {meta['record']} {cfg['name']}")
        if cfg["rank"] in nominal:
            if not np.array_equal(alarm, nominal[cfg["rank"]][0]) or not np.array_equal(
                r["spikes"], nominal[cfg["rank"]][1]
            ):
                raise ValueError("Allocation altered candidate trajectory")
        else:
            nominal[cfg["rank"]] = (alarm.copy(), r["spikes"].copy())
        starts, ends = spans(~cert)
        lengths = [(b - a) * frozen["h"] for a, b in zip(starts, ends) if np.any(mask[a:b])]
        row = dict(
            **cfg,
            scored_frames=int(mask.sum()),
            certified_frames=int(np.count_nonzero(cert & mask)),
            coverage=float(np.mean(cert[mask])),
            certified_wrong_alarms=wrong,
            changed_scored_alarm_frames=int(np.count_nonzero(mask & (alarm != ref["alarm"]))),
            changed_full_alarm_frames=int(np.count_nonzero(alarm != ref["alarm"])),
            spike_mismatches=int(np.count_nonzero(r["spikes"] != reference_spikes)),
            state_bytes=r["state_bytes"],
            kernel_bytes=r["kernel_bytes"],
            total_numeric_bytes=r["state_bytes"] + r["kernel_bytes"] + 96,
            elapsed_bulk=r["elapsed"],
            epsilon=r["epsilon"],
            active_modes=r["active_modes"],
            logit_bound_check=check,
            unresolved_max_seconds=max(lengths, default=0),
            unresolved_run_seconds=lengths,
            controller=r["stats"],
            all_frames=len(x),
            error_epsilon=r.get("error_epsilon"),
            error_active_modes=r.get("error_active_modes", 0),
            fine_queries=r["stats"].get("fine_queries", 0),
            error_gain=r.get("error_gain"),
        )
        # Save predictions only for preselected examples.
        if meta["record"] in ("04015", "00") and int(frozen["seed"]) == 321:
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                target.parent / (cfg["name"] + ".npz"),
                t=times,
                mask=mask,
                alarm=alarm,
                certified=cert,
                lower=r["alarm_score_lower"],
                upper=r["alarm_score_upper"],
                reference_alarm=ref["alarm"],
            )
        rows.append(row)
    saved = dict(
        schema=SCHEMA,
        complete=True,
        model_id=meta["model_id"],
        dataset=meta["dataset"],
        record=meta["record"],
        seed=int(frozen["seed"]),
        configurations=configuration,
        rows=rows,
    )
    write_json(target, saved)
    return saved


def summarize(pairs, out, configuration, pilot):
    rng = np.random.default_rng(20261004)
    groups = []
    for dataset in sorted(set(p["dataset"] for p in pairs)):
        for seed in (321, 322, 323):
            selected = [p for p in pairs if p["dataset"] == dataset and p["seed"] == seed]
            if not selected:
                continue
            weights = np.array([p["rows"][0]["scored_frames"] for p in selected])
            take = rng.integers(0, len(selected), (1000, len(selected)))
            for cfg in configuration:
                rr = [next(r for r in p["rows"] if r["name"] == cfg["name"]) for p in selected]
                num = np.array([r["certified_frames"] for r in rr])
                boot = num[take].sum(axis=1) / weights[take].sum(axis=1)
                un = [
                    next(
                        r
                        for r in p["rows"]
                        if r["policy"] == "uniform" and r["rank"] == cfg["rank"] and r.get("groups", 0) == 0
                    )
                    for p in selected
                ]
                delta = num - np.array([r["certified_frames"] for r in un])
                bd = delta[take].sum(axis=1) / weights[take].sum(axis=1)
                groups.append(
                    dict(
                        dataset=dataset,
                        seed=seed,
                        records=len(rr),
                        **cfg,
                        scored_frames=int(weights.sum()),
                        certified_frames=int(num.sum()),
                        coverage=float(num.sum() / weights.sum()),
                        coverage_95_ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                        gain_vs_uniform=float(delta.sum() / weights.sum()),
                        gain_vs_uniform_95_ci=np.quantile(bd, [0.025, 0.975]).tolist(),
                        total_numeric_bytes=rr[0]["total_numeric_bytes"],
                        active_modes=rr[0]["active_modes"],
                        incorrect_passed_alarm_tests=sum(r["certified_wrong_alarms"] for r in rr),
                        changed_scored_alarm_frames=sum(r["changed_scored_alarm_frames"] for r in rr),
                        spike_mismatches=sum(r["spike_mismatches"] for r in rr),
                        promotions=sum(r["controller"].get("promotions", 0) for r in rr),
                        demotions=sum(r["controller"].get("demotions", 0) for r in rr),
                        fine_updates=sum(r["controller"].get("fine_updates", 0) for r in rr),
                        fine_queries=sum(r["fine_queries"] for r in rr),
                        all_frames=sum(r["all_frames"] for r in rr),
                        error_active_modes=rr[0]["error_active_modes"],
                        error_epsilon=rr[0]["error_epsilon"],
                        error_gain=rr[0]["error_gain"],
                        max_unresolved_seconds=max(r["unresolved_max_seconds"] for r in rr),
                    )
                )
    report = dict(
        schema=SCHEMA,
        complete=True,
        pilot=pilot,
        pairs=len(pairs),
        configurations=configuration,
        groups=groups,
        scope="Real saved reference used only after causal solver; bulk elapsed is not isolated timing; all proposed nonzero mode updates and history slots included.",
    )
    write_json(out / "summary.json", report)
    for g in groups:
        print(
            json.dumps(
                {
                    k: g[k]
                    for k in [
                        "dataset",
                        "seed",
                        "name",
                        "coverage",
                        "gain_vs_uniform",
                        "total_numeric_bytes",
                        "promotions",
                        "demotions",
                    ]
                }
            ),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecg-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--development", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frozen", type=Path)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--dataset")
    args = ap.parse_args()
    root = args.ecg_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.frozen.read_text()) if args.frozen else None
    configure_frozen(frozen)
    cfg = configs(args.pilot, frozen)
    paths = sorted((root / "results/comparisons").glob("*/*/*/comparison.json"))
    if args.dataset:
        paths = [p for p in paths if json.loads(p.read_text())["dataset"] == args.dataset]
        expected = {"afdb": 69, "ltafdb": 252, "shdb-af": 294}[args.dataset]
        if len(paths) != expected:
            raise ValueError("Incomplete frozen dataset grid")
    if args.development:
        paths = [p for p in paths if json.loads(p.read_text())["dataset"] == "afdb"]
    elif args.pilot:
        paths = [
            p
            for p in paths
            if json.loads(p.read_text())["dataset"] == "afdb"
            and int(
                _load_model(root / "results/task/models" / f"{json.loads(p.read_text())['model_id']}.npz")[
                    "seed"
                ]
            )
            == 321
        ]
        paths = sorted(paths, key=lambda p: json.loads(p.read_text())["record"])[:4]
    elif frozen is None:
        raise ValueError("Full external execution requires frozen development configuration")
    if args.summarize_only:
        pairs = [json.loads(p.read_text()) for p in sorted((out / "pairs").glob("*/*/*/adaptive.json"))]
    else:
        pairs = []
        start = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=configure_frozen, initargs=(frozen,)
        ) as pool:
            jobs = [pool.submit(evaluate, p, root, out, cfg) for p in paths]
            for f in as_completed(jobs):
                pair = f.result()
                pairs.append(pair)
                print(
                    json.dumps(
                        dict(
                            completed=len(pairs),
                            total=len(paths),
                            dataset=pair["dataset"],
                            record=pair["record"],
                            elapsed=time.perf_counter() - start,
                        )
                    ),
                    flush=True,
                )
    if len(pairs) != len(paths):
        raise ValueError("Incomplete execution grid")
    summarize(pairs, out, cfg, args.pilot or args.development)


if __name__ == "__main__":
    main()
