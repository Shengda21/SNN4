"""Paired, shuffled solver timings on fixed records."""

from __future__ import annotations
import argparse, json, time, platform, os, sys, statistics
from pathlib import Path
import numpy as np
from scipy.special import expit
import ecg_model as model
from ecg_reference import full_history
from ecg_metrics import causal_alarm
from ecg_compare import _load_model, _warmup

SCHEMA = "ecg_paired_timing_v1"
ORDER_SEED = 20261003
METHODS = (
    [("full_history", None)]
    + [("plain_soe", r) for r in (16, 24, 32, 48, 64)]
    + [("certified_soe", r) for r in (32, 48, 64)]
)


def _json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def timed_call(currents, frozen, method, rank=None, return_output=False):
    """Measure complete solver + readout/alarm including certified bound extras."""
    T, D = currents.shape
    h = frozen["h"]
    taus = frozen["taus"]
    head = frozen["head"]
    bias = frozen["bias"]
    common = frozen["common"]
    kwargs = dict(alpha=frozen["alpha"], h=h, leak=frozen["leak"])
    theta = frozen["threshold"]
    threshold = frozen["probability_threshold"]
    pv = np.ones(T, bool)  # Same prediction mask as ecg_compare.
    alarm_state = 32
    readout_state = D * len(taus) * 8
    start = time.perf_counter()
    if method == "full_history":
        result = full_history(currents, **kwargs, threshold=theta)
    elif method == "plain_soe":
        result = model.soe(currents, **kwargs, rank=rank, theta=theta, recent=8, horizon=model.HORIZON)
    elif method == "certified_soe":
        result = model.certified_soe(
            currents,
            head,
            bias,
            common,
            **kwargs,
            rank=rank,
            theta=theta,
            recent=8,
            horizon=model.HORIZON,
            taus=taus,
        )
    else:
        raise ValueError("Unknown timing method")
    solver_call = time.perf_counter() - start
    read_start = time.perf_counter()
    if method == "certified_soe":
        probability = expit(result["logit"])
        lower = expit(result["logit_lower"])
        upper = expit(result["logit_upper"])
        score_lower, _, _ = causal_alarm(lower, pv, threshold, 3)
        score_upper, _, _ = causal_alarm(upper, pv, threshold, 3)
        _, alarm, _ = causal_alarm(probability, pv, threshold, 3)
        alarm_cert = pv & ((score_lower >= threshold) | (score_upper < threshold))
        extra_state = 3 * alarm_state
        temporary = 8 * T * 5
    else:
        phi = model.readout_features(result["spikes"], h=h, taus=taus)
        logit = phi @ head + bias + common
        probability = expit(logit)
        _, alarm, _ = causal_alarm(probability, pv, threshold, 3)
        extra_state = readout_state + alarm_state
        temporary = phi.nbytes + 8 * T * 3
    readout_elapsed = time.perf_counter() - read_start
    outer = time.perf_counter() - start
    state = result["algorithm_state_bytes"] if method == "full_history" else result["state_bytes"]
    kernel = result["kernel_parameter_bytes"] if method == "full_history" else result["kernel_bytes"]
    row = dict(
        method=method,
        rank=rank,
        inference_elapsed=outer,
        solver_call_elapsed=solver_call,
        solver_elapsed=result["elapsed"],
        kernel_setup_elapsed=result["setup_elapsed"],
        readout_alarm_elapsed=readout_elapsed,
        loop_readout_alarm_elapsed=result["elapsed"] + readout_elapsed,
        solver_state_bytes=state,
        readout_alarm_state_bytes=extra_state,
        state_bytes=state + extra_state,
        kernel_bytes=kernel,
        readout_temporary_bytes=temporary,
    )
    if method == "full_history":
        row["explicit_solver_workspace_bytes"] = result["peak_explicit_numeric_workspace_bytes"]
    # Verification runs outside the timed call.
    row.update(
        spike_count=int(result["spikes"].sum()),
        alarm_count=int(alarm.sum()),
        probability_sum=float(probability.sum()),
    )
    if method == "certified_soe":
        row.update(alarm_certified_frames=int(alarm_cert.sum()), epsilon=float(result["epsilon"]))
    if return_output:
        return row, dict(probability=probability, alarm=alarm, spikes=result["spikes"])
    return row


def select_cases(ecg_root):
    root = Path(ecg_root)
    features = root / "data" / "features"
    task = root / "results" / "task"
    cases = []
    for dataset, expected in [("afdb", 23), ("ltafdb", 84)]:
        files = sorted((features / dataset).glob("*.npz"))
        if len(files) != expected:
            raise ValueError(f"{dataset} features incomplete: expected{expected}")
        feature = files[0]
        record = feature.stem
        if dataset == "afdb":
            matches = []
            for meta_path in sorted((task / "cv").glob("f*_frac_a06_s321/DONE.json")):
                meta = json.loads(meta_path.read_text(encoding="utf8"))
                if record in meta["test_records"]:
                    matches.append(meta)
            if len(matches) != 1:
                raise ValueError("Expected exactlyone seed321 OOF model for selected AFDB record")
            meta = matches[0]
        else:
            files_meta = list((task / "external_models").glob("*_frac_a06_s321.json"))
            if len(files_meta) != 1:
                raise ValueError("Expected one external seed321 model")
            meta = json.loads(files_meta[0].read_text(encoding="utf8"))
        model_path = task / "models" / (meta["model_id"] + ".npz")
        cases.append(
            dict(
                dataset=dataset,
                record=record,
                feature_path=feature,
                model_path=model_path,
                model_id=meta["model_id"],
            )
        )
    return cases


def run(ecg_root, out):
    root = Path(ecg_root)
    out = Path(out)
    state = json.loads((root / "PIPELINE_STATE.json").read_text(encoding="utf8"))
    if not state.get("experiments_complete"):
        raise ValueError("Run timing only after pipeline experiments_complete; no competing pipeline jobs")
    for marker in ["AFDB_COMPARISONS_COMPLETE.json", "LTAFDB_COMPARISONS_COMPLETE.json"]:
        if not (root / "results" / marker).is_file():
            raise ValueError("Missing " + marker)
    if out.exists():
        raise FileExistsError("Fresh timing output required; existing output is never overwritten")
    cases = select_cases(root)
    out.mkdir(parents=True)
    import scipy, numba

    try:
        from threadpoolctl import threadpool_info

        actual_threadpools = threadpool_info()
    except ImportError:
        actual_threadpools = None
    environment = dict(
        schema=SCHEMA,
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        numba=numba.__version__,
        actual_numeric_threadpools=actual_threadpools,
        threads={
            k: os.getenv(k)
            for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]
        },
        order_seed=ORDER_SEED,
        repeats=5,
        selected_cases=[{k: str(v) for k, v in c.items()} for c in cases],
        selection_rule="Lexicographically first available feature record per dataset; itsAFDB OOF or external mainseed321 model; no result-based selection",
        timing_scope="Includes actual solver call setup and readout/alarms; certified call includes bounds and final alarm separation. Excludes common feature/model loading, input projection, one-time JIT/kernel warmup, counts/verification, task scoring and serialization.",
        memory_scope="Numeric streaming state and kernel/model parameters separate; readout matrices and retained solver outputs are additional arrays. No RSS or process peak claim.",
    )
    _json(out / "environment.json", environment)
    jit_seconds = _warmup()
    cold = []
    rows = []
    rng = np.random.default_rng(ORDER_SEED)
    with (out / "runs.jsonl").open("w", encoding="utf8") as log:
        for case in cases:
            load_start = time.perf_counter()
            frozen = _load_model(case["model_path"])
            if (
                frozen["alpha"] != 0.6
                or int(frozen.get("seed", -1)) != 321
                or str(frozen.get("kind", "")) != "frac"
            ):
                raise ValueError("Selected frozen model is not mainalpha.6 seed321 fractional")
            with np.load(case["feature_path"], allow_pickle=False) as z:
                X = np.asarray(z["X"], np.float64)
                t = z["t"]
            if not np.all(np.isfinite(X)) or not np.allclose(np.diff(t), frozen["h"], rtol=1e-8, atol=1e-9):
                raise ValueError("Invalid selected features/grid")
            loading = time.perf_counter() - load_start
            projection_start = time.perf_counter()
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
            frozen["common"] = standardized @ frozen["common_weights"]
            projection_elapsed = time.perf_counter() - projection_start
            parameters = sum(
                np.asarray(frozen[k]).nbytes
                for k in [
                    "mean",
                    "scale",
                    "W",
                    "projection_bias",
                    "head",
                    "bias",
                    "common_weights",
                    "taus",
                    "alpha",
                    "h",
                    "leak",
                    "threshold",
                    "probability_threshold",
                ]
            )
            # Bank construction is timed once per dataset, not in the repeated calls.
            model._CACHE.clear()
            for method, rank in METHODS:
                if method == "full_history":
                    continue
                certified = method == "certified_soe"
                begin = time.perf_counter()
                fit = model.bank(frozen["alpha"], rank, model.HORIZON, 8, certified)
                cold.append(
                    dict(
                        dataset=case["dataset"],
                        record=case["record"],
                        method=method,
                        rank=rank,
                        cold_kernel_bank_seconds=time.perf_counter() - begin,
                        epsilon=float(fit["epsilon"]) if certified else None,
                    )
                )
            warm_rows = []
            for method, rank in METHODS:
                warm = timed_call(currents, frozen, method, rank)
                warm_rows.append(warm)
            full_warm = warm_rows[0]
            cold.append(
                dict(
                    dataset=case["dataset"],
                    record=case["record"],
                    method="full_history",
                    rank=None,
                    first_actual_record_setup_seconds=full_warm["kernel_setup_elapsed"],
                    note="First actual-record full CDQ kernel/FFT/output setup after JIT warmup; reconstructed and included each measured call",
                )
            )
            _json(
                out / (case["dataset"] + "_warmup.json"),
                dict(
                    dataset=case["dataset"],
                    record=case["record"],
                    common_loading_seconds_excluded=loading,
                    common_projection_seconds_excluded=projection_elapsed,
                    warmed_full_record_calls=warm_rows,
                    exclusion_note="One actual-record call per method excluded after code/kernel warmup. Full CDQ still constructs kernel/FFT caches in every measured call.",
                ),
            )
            for repeat in range(5):
                order = rng.permutation(len(METHODS))
                for position, index in enumerate(order):
                    method, rank = METHODS[int(index)]
                    row = timed_call(currents, frozen, method, rank)
                    row.update(
                        dataset=case["dataset"],
                        record=case["record"],
                        model_id=case["model_id"],
                        repeat=repeat,
                        order_position=position,
                        frame_count=len(currents),
                        neuron_count=currents.shape[1],
                        model_parameter_bytes=parameters,
                        order_seed=ORDER_SEED,
                    )
                    rows.append(row)
                    line = json.dumps(row, allow_nan=False)
                    log.write(line + "\n")
                    log.flush()
                    print(line, flush=True)
    _json(
        out / "cold_setup.json",
        dict(
            jit_warmup_seconds_excluded=jit_seconds,
            kernel_bank_construction=cold,
            note="Cold bank construction timed once per dataset after clearing Python bank cache; certified fit includes exhaustive residual check. Full CDQ setup is included in every warm/repeated row.",
        ),
    )
    summaries = []
    for case in cases:
        for method, rank in METHODS:
            group = [
                r
                for r in rows
                if r["dataset"] == case["dataset"] and r["method"] == method and r["rank"] == rank
            ]
            summary = dict(
                dataset=case["dataset"],
                record=case["record"],
                model_id=case["model_id"],
                method=method,
                rank=rank,
                repeats=len(group),
            )
            for key in [
                "inference_elapsed",
                "solver_elapsed",
                "kernel_setup_elapsed",
                "readout_alarm_elapsed",
                "loop_readout_alarm_elapsed",
            ]:
                values = [r[key] for r in group]
                summary.update(
                    {
                        key + "_median": statistics.median(values),
                        key + "_min": min(values),
                        key + "_max": max(values),
                    }
                )
            summaries.append(summary)
    _json(out / "summary.json", summaries)
    _json(
        out / "COMPLETE.json",
        dict(
            schema=SCHEMA,
            rows=len(rows),
            expected_rows=90,
            repeats=5,
            order_seed=ORDER_SEED,
            completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecg-root", default=".")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.ecg_root, a.out)


if __name__ == "__main__":
    main()
