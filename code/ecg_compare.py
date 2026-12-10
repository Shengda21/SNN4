"""Run the full-history reference and the sum-of-exponentials solvers on one record; writes full_reference.npz."""

from __future__ import annotations
import json
from pathlib import Path
import re, time
import numpy as np
from scipy.special import expit
import ecg_model as model
from ecg_reference import full_history
from ecg_metrics import causal_alarm, compute_stream_metrics

_WARM = False
SCHEMA = "ecg_inference_comparison_v1"
DIAGNOSTIC_SLACK = 5e-11


def _rss():
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _name(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in (".", ".."):
        raise ValueError("Unsafe output identity")
    return value


def _json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _npz(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def _warmup():
    global _WARM
    if _WARM:
        return 0.0
    start = time.perf_counter()
    x = np.ones((16, 2))
    k = np.ones(8) * 0.01
    b = np.ones(2) * 0.01
    rho = np.array([0.5, 0.9])
    decay = np.exp(-2.0 / model.TAUS)
    head = np.ones(6)
    common = np.zeros(16)
    model._plain(x, 0.9, 0.1, k, b, rho, 1.0)
    model._certified(x, 0.9, 0.1, k, b, rho, 0.01, 1.0, decay, head, 0.0, common)
    model.filtered_spikes(np.zeros((16, 2), np.uint8), decay)
    full_history(x, 0.6, 2.0, 0.05)
    _WARM = True
    return time.perf_counter() - start


def _load_model(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    required = (
        "mean",
        "scale",
        "W",
        "projection_bias",
        "alpha",
        "h",
        "leak",
        "head",
        "bias",
        "probability_threshold",
    )
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError("Missing frozen model fields: " + ", ".join(missing))
    P, D = data["W"].shape
    taus = np.asarray(data.get("taus", model.TAUS), dtype=float)
    for name, shape in [
        ("mean", (P,)),
        ("scale", (P,)),
        ("projection_bias", (D,)),
        ("head", (D * len(taus),)),
    ]:
        if data[name].shape != shape or not np.all(np.isfinite(data[name])):
            raise ValueError("Invalid " + name)
    if np.any(data["scale"] <= 0) or not np.all(np.isfinite(data["W"])):
        raise ValueError("Invalid preprocessing/projection")
    if not np.all(np.isfinite(taus)) or np.any(taus <= 0):
        raise ValueError("Invalid EWMA taus")
    for name in ("alpha", "h", "leak", "bias", "probability_threshold"):
        data[name] = float(np.asarray(data[name]).item())
    data["threshold"] = float(np.asarray(data.get("threshold", 1.0)).item())
    if not 0 < data["alpha"] < 1:
        raise ValueError("Comparison requires a fractional alpha strictly between zero and one")
    if data["h"] <= 0 or data["leak"] < 0 or data["threshold"] <= 0:
        raise ValueError("Invalid recurrence parameters")
    if not 0 <= data["probability_threshold"] <= 1:
        raise ValueError("Invalid probability threshold")
    data["common_weights"] = np.asarray(data.get("common_weights", np.zeros(P)), dtype=float)
    if data["common_weights"].shape != (P,) or not np.all(np.isfinite(data["common_weights"])):
        raise ValueError("Invalid common_weights")
    data["taus"] = taus
    return data


def _task(times, y, probability, mask, pv, threshold, reference_alarm=None):
    return compute_stream_metrics(
        times,
        y,
        probability,
        valid=mask,
        prediction_valid=None,
        threshold=threshold,
        trailing_frames=3,
        episode_min_seconds=30.0,
        reference_alarm=reference_alarm,
    )


def _bound_check(actual, lower, upper):
    excess = np.maximum(lower - actual, actual - upper)
    return dict(
        strict_violation_count=int(np.count_nonzero(excess > 0)),
        violation_count_beyond_diagnostic_slack=int(np.count_nonzero(excess > DIAGNOSTIC_SLACK)),
        max_positive_excess=float(max(0.0, np.max(excess))),
        diagnostic_slack=DIAGNOSTIC_SLACK,
    )


def evaluate_record(
    npz,
    modelnpz,
    outdir,
    solverranks=(8, 16, 24, 32, 48, 64),
    resume=True,
    trace_ranks=(),
    store_full_states=False,
):
    """Run the full-history reference and the solvers on one record.

    The model ID is the model file stem. A completed result is reused only if its
    ID, record path, ranks and schema match.
    """
    feature_path = Path(npz).resolve()
    model_path = Path(modelnpz).resolve()
    model_id = _name(model_path.stem)
    if any(int(rank) != rank for rank in solverranks):
        raise ValueError("solver ranks must be integers")
    ranks = tuple(int(rank) for rank in solverranks)
    if any(rank < 1 for rank in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("solverranks must be unique positive integers")
    with np.load(feature_path, allow_pickle=False) as saved:
        X = np.asarray(saved["X"], dtype=float)
        y = saved["y"].copy()
        times = np.asarray(saved["t"], dtype=float)
        mask = np.asarray(saved["mask"], dtype=bool)
        pv = np.ones(times.shape, dtype=bool)
        source_metadata = json.loads(str(saved["metadata"])) if "metadata" in saved.files else {}
    dataset = _name(source_metadata.get("dataset", feature_path.parent.name))
    record = _name(source_metadata.get("record", feature_path.stem))
    folder = Path(outdir) / model_id / dataset / record
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "comparison.json"
    identity = dict(
        schema=SCHEMA,
        model_id=model_id,
        source_record=str(feature_path),
        dataset=dataset,
        record=record,
        solverranks=list(ranks),
        horizon=model.HORIZON,
    )
    if result_path.exists() and resume:
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if any(existing.get(key) != value for key, value in identity.items()):
            raise ValueError("Completed comparison metadata differs; use a new model ID/output location")
        if not existing.get("complete") or not (folder / "full_reference.npz").exists():
            raise ValueError("Incomplete result metadata")
        return existing
    frozen = _load_model(model_path)
    T, P = X.shape
    D = frozen["W"].shape[1]
    if (
        P != len(frozen["mean"])
        or y.shape != (T,)
        or times.shape != (T,)
        or mask.shape != (T,)
        or pv.shape != (T,)
    ):
        raise ValueError("Feature record shape mismatch")
    if T < 2 or T - 1 > model.HORIZON:
        raise ValueError("Record must have at least two frames and fit finite kernel horizon 65536")
    if not np.all(np.isfinite(X)):
        raise ValueError("Features must be finite")
    if not np.allclose(np.diff(times), frozen["h"], rtol=1e-8, atol=1e-9):
        raise ValueError("Feature grid differs from frozen model step")
    warmup_seconds = _warmup()
    start = time.perf_counter()
    currents, standardized = model.currents_from_features(
        X,
        frozen["mean"],
        frozen["scale"],
        frozen["W"],
        frozen["projection_bias"],
        alpha=frozen["alpha"],
        leak=frozen["leak"],
        h=frozen["h"],
    )
    common = standardized @ frozen["common_weights"]
    projection_elapsed = time.perf_counter() - start
    kwargs = dict(alpha=frozen["alpha"], h=frozen["h"], leak=frozen["leak"])
    threshold = frozen["probability_threshold"]
    head = frozen["head"]
    bias = frozen["bias"]
    taus = frozen["taus"]
    model_parameters = sum(
        np.asarray(frozen[key]).nbytes
        for key in (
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
        )
    )
    readout_state = D * len(taus) * 8
    alarm_state = 4 * 8
    rss_before = _rss()
    call_start = time.perf_counter()
    reference = full_history(currents, **kwargs, threshold=frozen["threshold"])
    reference_call_elapsed = time.perf_counter() - call_start
    rss_after = _rss()
    start = time.perf_counter()
    phi = model.readout_features(reference["spikes"], h=frozen["h"], taus=taus)
    reference_logit = phi @ head + bias + common
    reference_probability = expit(reference_logit)
    _, reference_alarm, _ = causal_alarm(reference_probability, pv, threshold, 3)
    reference_readout_elapsed = time.perf_counter() - start
    reference_readout_temporary_bytes = phi.nbytes + 3 * T * 8
    del phi
    full_row = dict(
        method="full_history",
        rank=None,
        status="ok",
        solver_elapsed=reference["elapsed"],
        solver_call_elapsed=reference_call_elapsed,
        readout_alarm_elapsed=reference_readout_elapsed,
        loop_readout_alarm_elapsed=reference["elapsed"] + reference_readout_elapsed,
        inference_elapsed=reference_call_elapsed + reference_readout_elapsed,
        kernel_setup_elapsed=reference["setup_elapsed"],
        shared_projection_elapsed=projection_elapsed,
        end_to_end_inference_elapsed=projection_elapsed + reference_call_elapsed + reference_readout_elapsed,
        solver_state_bytes=reference["algorithm_state_bytes"],
        readout_alarm_state_bytes=readout_state + alarm_state,
        state_bytes=reference["algorithm_state_bytes"] + readout_state + alarm_state,
        kernel_bytes=reference["kernel_parameter_bytes"],
        model_parameter_bytes=model_parameters,
        explicit_workspace_bytes=reference["peak_explicit_numeric_workspace_bytes"]
        + reference_readout_temporary_bytes,
        rss_before_solver=rss_before,
        rss_after_solver=rss_after,
        rss_after_inference=_rss(),
        task=_task(times, y, reference_probability, mask, pv, threshold),
        spike_mismatches=0,
        max_pre_error=0.0,
        max_post_error=0.0,
        max_logit_error=0.0,
        max_probability_error=0.0,
        oracle_precision_note=reference["precision_note"],
    )
    rows = [full_row]
    reference_arrays = dict(
        t=times,
        y=y,
        mask=mask,
        prediction_valid=pv,
        probability=reference_probability,
        logit=reference_logit,
        alarm=reference_alarm,
        spikes_packed=np.packbits(reference["spikes"], bitorder="little"),
        spike_shape=np.array(reference["spikes"].shape),
        spike_bitorder=np.array("little"),
        metadata=np.array(json.dumps(identity)),
    )
    if store_full_states:
        reference_arrays.update(pre=reference["pre"], post=reference["post"])
    _npz(folder / "full_reference.npz", **reference_arrays)
    for rank in ranks:
        for certified in (False, True):
            method = "certified_soe" if certified else "plain_soe"
            rss_before = _rss()
            cache_key = (float(frozen["alpha"]), rank, int(model.HORIZON), 8, certified)
            cache_hit = cache_key in model._CACHE
            try:
                call_start = time.perf_counter()
                if certified:
                    result = model.certified_soe(
                        currents,
                        head,
                        bias,
                        common,
                        **kwargs,
                        rank=rank,
                        theta=frozen["threshold"],
                        recent=8,
                        horizon=model.HORIZON,
                        taus=taus,
                    )
                    call_elapsed = time.perf_counter() - call_start
                    rss_solver = _rss()
                    start = time.perf_counter()
                    logit = result["logit"]
                    probability = expit(logit)
                    lower_probability = expit(result["logit_lower"])
                    upper_probability = expit(result["logit_upper"])
                    score_lower, _, _ = causal_alarm(lower_probability, pv, threshold, 3)
                    score_upper, _, _ = causal_alarm(upper_probability, pv, threshold, 3)
                    _, alarm, _ = causal_alarm(probability, pv, threshold, 3)
                    readout_elapsed = time.perf_counter() - start
                    temporary_bytes = 8 * T * 5
                    extra_state = 3 * alarm_state
                else:
                    result = model.soe(
                        currents,
                        **kwargs,
                        rank=rank,
                        theta=frozen["threshold"],
                        recent=8,
                        horizon=model.HORIZON,
                    )
                    call_elapsed = time.perf_counter() - call_start
                    rss_solver = _rss()
                    start = time.perf_counter()
                    phi = model.readout_features(result["spikes"], h=frozen["h"], taus=taus)
                    logit = phi @ head + bias + common
                    probability = expit(logit)
                    _, alarm, _ = causal_alarm(probability, pv, threshold, 3)
                    readout_elapsed = time.perf_counter() - start
                    temporary_bytes = phi.nbytes + 8 * T * 3
                    del phi
                    extra_state = readout_state + alarm_state
            except Exception as exc:
                rows.append(
                    dict(
                        method=method,
                        rank=rank,
                        status="error",
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                )
                continue
            rss_after = _rss()
            pre_error = np.abs(result["pre"] - reference["pre"])
            post_error = np.abs(result["post"] - reference["post"])
            row = dict(
                method=method,
                rank=rank,
                status="ok",
                solver_elapsed=result["elapsed"],
                readout_alarm_elapsed=readout_elapsed,
                solver_call_elapsed=call_elapsed,
                loop_readout_alarm_elapsed=result["elapsed"] + readout_elapsed,
                inference_elapsed=call_elapsed + readout_elapsed,
                kernel_setup_elapsed=result["setup_elapsed"],
                kernel_cache_hit=cache_hit,
                shared_projection_elapsed=projection_elapsed,
                end_to_end_inference_elapsed=projection_elapsed + call_elapsed + readout_elapsed,
                solver_state_bytes=result["state_bytes"],
                readout_alarm_state_bytes=extra_state,
                state_bytes=result["state_bytes"] + extra_state,
                kernel_bytes=result["kernel_bytes"],
                model_parameter_bytes=model_parameters,
                readout_temporary_bytes=temporary_bytes,
                rss_before_solver=rss_before,
                rss_after_solver=rss_solver,
                rss_after_inference=rss_after,
                task=_task(times, y, probability, mask, pv, threshold, reference_alarm),
                spike_mismatches=int(np.count_nonzero(result["spikes"] != reference["spikes"])),
                changed_alarm_frames=int(np.count_nonzero(pv & (alarm != reference_alarm))),
                max_pre_error=float(pre_error.max()),
                max_post_error=float(post_error.max()),
                max_logit_error=float(np.max(np.abs(logit - reference_logit))),
                max_probability_error=float(np.max(np.abs(probability - reference_probability))),
            )
            arrays = dict(
                probability=probability, logit=logit, alarm=alarm, t=times, mask=mask, prediction_valid=pv
            )
            if certified:
                cert = result["certified"]
                B = result["error_pre"]
                post_bound = B + frozen["threshold"] * (~cert)
                alarm_cert = pv & ((score_lower >= threshold) | (score_upper < threshold))
                scoring = mask & pv & ((y == 0) | (y == 1))
                row.update(
                    epsilon=float(result["epsilon"]),
                    internal_certified_fraction=float(cert.mean()),
                    mean_prefix_certified_fraction=float(np.mean(result["prefix_count"] / D)),
                    minimum_prefix_certified_neurons=int(result["prefix_count"].min()),
                    certified_internal_wrong_spikes=int(
                        np.count_nonzero(cert & (result["spikes"] != reference["spikes"]))
                    ),
                    pre_bound_check=_bound_check(pre_error, np.zeros_like(B), B),
                    post_bound_check=_bound_check(post_error, np.zeros_like(B), post_bound),
                    logit_bound_check=_bound_check(
                        reference_logit, result["logit_lower"], result["logit_upper"]
                    ),
                    probability_bound_check=_bound_check(
                        reference_probability, lower_probability, upper_probability
                    ),
                    mean_logit_bound_width=float(np.mean(result["logit_upper"] - result["logit_lower"])),
                    max_logit_bound_width=float(np.max(result["logit_upper"] - result["logit_lower"])),
                    alarm_certified_frames=int(alarm_cert.sum()),
                    alarm_available_frames=int(pv.sum()),
                    alarm_certificate_coverage=float(alarm_cert[pv].mean()) if np.any(pv) else None,
                    scored_alarm_certificate_coverage=(
                        float(alarm_cert[scoring].mean()) if np.any(scoring) else None
                    ),
                    certified_alarm_disagreements=int(
                        np.count_nonzero(alarm_cert & (alarm != reference_alarm))
                    ),
                    certificate_scope=result["scope"],
                    post_bound_rule="Pre bound plus neuron threshold on an ambiguous reset; valid after ambiguity in real arithmetic.",
                )
                arrays.update(
                    logit_lower=result["logit_lower"],
                    logit_upper=result["logit_upper"],
                    probability_lower=lower_probability,
                    probability_upper=upper_probability,
                    alarm_certified=alarm_cert,
                    alarm_score_lower=score_lower,
                    alarm_score_upper=score_upper,
                    internal_certified=cert,
                    error_pre=B,
                    prefix_count=result["prefix_count"],
                )
            rows.append(row)
            if rank in trace_ranks:
                arrays.update(
                    spikes_packed=np.packbits(result["spikes"], bitorder="little"),
                    spike_shape=np.array(result["spikes"].shape),
                    spike_bitorder=np.array("little"),
                )
                _npz(folder / f"{method}_{rank}.npz", **arrays)
            del result, arrays, pre_error, post_error
    summary = dict(
        **identity,
        complete=True,
        model_path=str(model_path),
        source_metadata=source_metadata,
        frame_count=T,
        feature_count=P,
        neuron_count=D,
        probability_threshold=threshold,
        neuron_threshold=frozen["threshold"],
        alpha=frozen["alpha"],
        h=frozen["h"],
        leak=frozen["leak"],
        taus=taus.tolist(),
        recent=8,
        trace_ranks=list(trace_ranks),
        store_full_states=store_full_states,
        warmup_seconds_excluded=warmup_seconds,
        projection_elapsed=projection_elapsed,
        rows=rows,
        timing_note="inference_elapsed is outer solver call plus readout and causal alarms, including actual kernel setup/cache retrieval. "
        "loop_readout_alarm_elapsed excludes kernel setup; both exclude JIT warmup, scoring and serialization. "
        "Certified loop includes bound readout; its readout_alarm_elapsed adds probability and alarm bounds. "
        "Kernel fitting is process-cached; cache-hit rows measure retrieval setup, not a new fit.",
        memory_note="Numeric streaming state, kernel parameters and frozen model parameters are separate. "
        "Readout feature matrices and retained output traces are explicit additional arrays. "
        "RSS snapshots include feature/input/output/oracle arrays and runtime libraries; not isolated solver peak. "
        "Full-history post storage is both computational state and retained output.",
        model_identity_note="Model stem is an immutable experiment ID; save retrained models under a new ID.",
        prediction_availability_note="All finite probabilities contribute to causal alarms, including signal/warmup-unscored frames. NPZ mask affects scoring only.",
        certificate_note="Real-arithmetic envelopes evaluated in float64, with empirical slack diagnostics. "
        "Strict excesses are also reported; these are not formal floating-point interval certificates.",
    )
    with (folder / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(dict(model_id=model_id, dataset=dataset, record=record, **row), allow_nan=False)
                + "\n"
            )
    _json(result_path, summary)
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, help="One extracted feature NPZ")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Frozen model NPZ")
    source.add_argument("--model-metadata", help="Training DONE/external model JSON containing model_file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 24, 32, 48, 64])
    parser.add_argument("--trace-ranks", type=int, nargs="*", default=[])
    parser.add_argument("--store-full-states", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    model_path = args.model
    if args.model_metadata:
        metadata = json.loads(Path(args.model_metadata).read_text(encoding="utf-8"))
        model_path = metadata["model_file"]
    result = evaluate_record(
        args.record,
        model_path,
        args.out,
        solverranks=args.ranks,
        trace_ranks=args.trace_ranks,
        store_full_states=args.store_full_states,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            dict(
                model_id=result["model_id"],
                dataset=result["dataset"],
                record=result["record"],
                rows=[
                    dict(method=row["method"], rank=row["rank"], status=row["status"])
                    for row in result["rows"]
                ],
            )
        )
    )


if __name__ == "__main__":
    main()
