"""Prefix test versus continuing test of the alarm certificate on the LTAFDB pairs."""

from __future__ import annotations
import argparse, csv, json, time, platform, sys, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.special import expit
import ecg_model as model
from numba import njit
from ecg_compare import _load_model, _bound_check
from ecg_metrics import causal_alarm

SCHEMA = "ecg_revision_mechanism_v1"
RANKS = (8, 16, 24, 32, 48, 64)


@njit(cache=True)
def global_envelope(x, q, eta, k, b, rho, eps, theta, decay, head, bias, common, alpha):
    """Valid R=0 bound using per-neuron maxima and true kernel mass."""
    T, D = x.shape
    K = len(b)
    W = len(k)
    M = len(decay)
    trace = np.zeros((K, D))
    recent = np.zeros((W, D))
    emax = np.zeros(D)
    umax = np.zeros(D)
    phi = np.zeros((D, M))
    lo = np.zeros((D, M))
    hi = np.zeros((D, M))
    spikes = np.zeros((T, D), np.uint8)
    pre = np.zeros((T, D))
    post = np.zeros((T, D))
    bounds = np.zeros((T, D))
    cert = np.zeros((T, D), np.uint8)
    lower = np.zeros(T)
    upper = np.zeros(T)
    logit = np.zeros(T)
    aW = (W + 1.0) ** (1 - alpha) - W ** (1 - alpha)
    for n in range(T):
        an = (n + 1.0) ** (1 - alpha) - n ** (1 - alpha)
        mass = 1.0 - an
        tailmass = max(0.0, aW - an) if n > W else 0.0
        zl = bias + common[n]
        zh = zl
        z = zl
        for d in range(D):
            v = 0.0
            for r in range(K):
                v += b[r] * trace[r, d]
            for l in range(min(n, W)):
                v += k[l] * recent[(n - l - 1) % W, d]
            v = q * v + eta * x[n, d]
            B = q * (mass * emax[d] + eps * tailmass * umax[d]) + 2e-12 * (1 + abs(v))
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = B + (0.0 if decided else theta)
            spikes[n, d] = s
            pre[n, d] = v
            post[n, d] = u
            bounds[n, d] = B
            cert[n, d] = decided
            emax[d] = max(emax[d], E)
            umax[d] = max(umax[d], abs(u))
            bit = 1.0 if s else 0.0
            sl = bit if decided else 0.0
            su = bit if decided else 1.0
            for m in range(M):
                a = decay[m]
                p = 1 - a
                phi[d, m] = a * phi[d, m] + p * s
                lo[d, m] = a * lo[d, m] + p * sl
                hi[d, m] = a * hi[d, m] + p * su
                w = head[d * M + m]
                z += w * phi[d, m]
                if w >= 0:
                    zl += w * lo[d, m]
                    zh += w * hi[d, m]
                else:
                    zl += w * hi[d, m]
                    zh += w * lo[d, m]
            incoming = u if W == 0 else (recent[n % W, d] if n >= W else 0.0)
            for r in range(K):
                trace[r, d] = rho[r] * trace[r, d] + incoming
            if W:
                recent[n % W, d] = u
        lower[n] = zl
        upper[n] = zh
        logit[n] = z
    return spikes, pre, post, bounds, cert, lower, upper, logit


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def spans(flag):
    """Half-open maximal runs; callers use the full time grid before scoring."""
    flag = np.asarray(flag, bool)
    edge = np.diff(np.r_[False, flag, False].astype(np.int8))
    return np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)


def policy_counts(certified, prefix_count, scoring, neurons):
    final = np.asarray(certified, bool)
    prefix = np.asarray(prefix_count) == neurons
    strict = prefix & final
    extra = final & ~prefix
    return dict(
        scored_frames=int(scoring.sum()),
        final_certified_frames=int(np.count_nonzero(final & scoring)),
        prefix_certified_frames=int(np.count_nonzero(strict & scoring)),
        added_certified_frames=int(np.count_nonzero(extra & scoring)),
        unknown_prefix_frames=int(np.count_nonzero(~prefix & scoring)),
        unresolved_frames=int(np.count_nonzero(~final & scoring)),
    )


def analyze_pair(comparison_path, root, out, ranks=RANKS):
    previous = json.loads(comparison_path.read_text(encoding="utf8"))
    dataset = previous["dataset"]
    record = previous["record"]
    identity = previous["model_id"]
    folder = out / "pairs" / identity / dataset / record
    target = folder / "mechanism.json"
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf8"))
        if saved["schema"] != SCHEMA or saved["ranks"] != list(ranks) or not saved["complete"]:
            raise ValueError("Incompatible mechanism resume")
        return saved
    frozen = _load_model(root / "results" / "task" / "models" / (identity + ".npz"))
    if frozen["alpha"] != 0.6 or int(frozen["seed"]) not in (321, 322, 323):
        raise ValueError("Wrong main model")
    with np.load(root / "data" / "features" / dataset / (record + ".npz"), allow_pickle=False) as z:
        X = z["X"]
        y = z["y"]
        times = z["t"]
        mask = z["mask"].astype(bool)
    with np.load(comparison_path.parent / "full_reference.npz", allow_pickle=False) as z:
        reference_logit = z["logit"]
        reference_alarm = z["alarm"].astype(bool)
        reference_probability = z["probability"]
    if len(X) != previous["frame_count"] or not np.allclose(np.diff(times), frozen["h"]):
        raise ValueError("Grid mismatch")
    scoring = mask & ((y == 0) | (y == 1))
    T = len(times)
    D = frozen["W"].shape[1]
    h = frozen["h"]
    pv = np.ones(T, bool)
    threshold = frozen["probability_threshold"]
    reference_score, _, _ = causal_alarm(reference_probability, pv, threshold, 3)
    currents, standardized = model.currents_from_features(
        X,
        frozen["mean"],
        frozen["scale"],
        frozen["W"],
        frozen["projection_bias"],
        alpha=frozen["alpha"],
        h=h,
        leak=frozen["leak"],
    )
    common = standardized @ frozen["common_weights"]
    rows = []
    for rank in ranks:
        result = model.certified_soe(
            currents,
            frozen["head"],
            frozen["bias"],
            common,
            alpha=frozen["alpha"],
            h=h,
            leak=frozen["leak"],
            theta=frozen["threshold"],
            rank=rank,
            taus=frozen["taus"],
        )
        lower, _, _ = causal_alarm(expit(result["logit_lower"]), pv, threshold, 3)
        upper, _, _ = causal_alarm(expit(result["logit_upper"]), pv, threshold, 3)
        final = (lower >= threshold) | (upper < threshold)
        count = policy_counts(final, result["prefix_count"], scoring, D)
        old = [
            r
            for r in previous["rows"]
            if r["method"] == "certified_soe" and r["rank"] == rank and r["status"] == "ok"
        ]
        if len(old) != 1 or old[0]["alarm_certified_frames"] != int(final.sum()):
            raise ValueError("Certificate reproduction mismatch")
        decided_alarm = lower >= threshold
        wrong = int(np.count_nonzero(final & (decided_alarm != reference_alarm)))
        check = _bound_check(reference_logit, result["logit_lower"], result["logit_upper"])
        if wrong or check["violation_count_beyond_diagnostic_slack"]:
            raise ValueError("Reference containment failed")
        starts, ends = spans(~final)
        scored_runs = [(int(a), int(b)) for a, b in zip(starts, ends) if np.any(scoring[a:b])]
        lengths = [(b - a) * h for a, b in scored_runs]
        scored_lengths = [int(np.count_nonzero(scoring[a:b])) * h for a, b in scored_runs]
        margin = np.abs(reference_score - threshold)
        bins = [0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 1.000001]
        unresolved_margin_hist = np.histogram(margin[scoring & ~final], bins)[0].tolist()
        available_margin_hist = np.histogram(margin[scoring], bins)[0].tolist()
        state = int(result["state_bytes"] + 96)
        fit = model.bank(frozen["alpha"], rank, model.HORIZON, 8, True)
        q, eta = model.coefficients(frozen["alpha"], h, frozen["leak"])
        k = model.discrete_kernel(np.arange(1, 9), frozen["alpha"])
        decay = np.exp(-h / frozen["taus"])
        gs, gpre, gpost, gb, gcert, glo, ghi, glogit = global_envelope(
            currents,
            q,
            eta,
            k,
            fit["weights"],
            fit["rho"],
            fit["epsilon"],
            frozen["threshold"],
            decay,
            frozen["head"],
            frozen["bias"],
            common,
            frozen["alpha"],
        )
        if not np.array_equal(gs, result["spikes"]) or not np.allclose(
            gpre, result["pre"], rtol=0, atol=2e-14
        ):
            raise ValueError("Global envelope nominal mismatch")
        glower, _, _ = causal_alarm(expit(glo), pv, threshold, 3)
        gupper, _, _ = causal_alarm(expit(ghi), pv, threshold, 3)
        gfinal = (glower >= threshold) | (gupper < threshold)
        gcheck = _bound_check(reference_logit, glo, ghi)
        gwrong = int(np.count_nonzero(gfinal & ((glower >= threshold) != reference_alarm)))
        if gwrong or gcheck["violation_count_beyond_diagnostic_slack"]:
            raise ValueError("Global envelope containment failed")
        row = dict(
            rank=rank,
            **count,
            state_bytes=state,
            kernel_bytes=int(result["kernel_bytes"]),
            final_coverage=count["final_certified_frames"] / count["scored_frames"],
            prefix_coverage=count["prefix_certified_frames"] / count["scored_frames"],
            coverage_gain=count["added_certified_frames"] / count["scored_frames"],
            numeric_state_delta_final_vs_prefix=0,
            certified_alarm_disagreements=wrong,
            logit_bound_check=check,
            full_grid_unresolved_run_seconds=lengths,
            scored_unresolved_run_seconds=scored_lengths,
            unresolved_max_run_seconds=max(lengths, default=0),
            unresolved_run_count=len(lengths),
            unresolved_margin_hist=unresolved_margin_hist,
            available_margin_hist=available_margin_hist,
            margin_bin_edges=bins,
            first_ambiguity_frame=(
                int(np.flatnonzero(result["prefix_count"] < D)[0])
                if np.any(result["prefix_count"] < D)
                else None
            ),
            periods=[],
        )
        row["global_envelope"] = dict(
            scored_certified_frames=int(np.count_nonzero(gfinal & scoring)),
            coverage=float(np.mean(gfinal[scoring])),
            state_bytes=(rank + 8) * D * 8 + 2 * D * 8 + 3 * D * len(decay) * 8 + 96,
            internal_certified_fraction=float(np.mean(gcert)),
            certified_alarm_disagreements=gwrong,
            logit_bound_check=gcheck,
            added_by_three_trace_frames=int(np.count_nonzero(scoring & final & ~gfinal)),
            global_only_frames=int(np.count_nonzero(scoring & gfinal & ~final)),
        )
        # Fixed time strata expose persistent accumulation without changing horizon.
        elapsed = times - times[0]
        for a, b in [(0.0, 36000.0), (36000.0, 72000.0), (72000.0, float(elapsed[-1] + h))]:
            sel = scoring & (elapsed >= a) & (elapsed < b)
            if np.any(sel):
                row["periods"].append(
                    dict(
                        start_seconds=a, end_seconds=b, **policy_counts(final, result["prefix_count"], sel, D)
                    )
                )
        if dataset == "ltafdb" and record == "00" and int(frozen["seed"]) == 321 and rank in (32, 48, 64):
            # First scored frame confirmed by one test only, on a fixed record.
            unique = np.flatnonzero(scoring & final & (result["prefix_count"] < D))
            if len(unique):
                center = int(unique[0])
                a = max(0, center - 15)
                b = min(T, center + 46)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / f"snippet_rank{rank}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        [
                            "frame",
                            "time_seconds",
                            "scored",
                            "new_uncertain_spikes",
                            "unknown_prefix_neurons",
                            "max_pre_error_bound",
                            "logit_lower",
                            "logit_upper",
                            "alarm_score_lower",
                            "alarm_score_upper",
                            "threshold",
                            "final_certified",
                            "prefix_certified",
                            "reference_score",
                            "reference_alarm",
                        ]
                    )
                    for n in range(a, b):
                        writer.writerow(
                            [
                                n,
                                float(times[n]),
                                int(scoring[n]),
                                int(np.count_nonzero(~result["certified"][n])),
                                int(D - result["prefix_count"][n]),
                                float(result["error_pre"][n].max()),
                                float(result["logit_lower"][n]),
                                float(result["logit_upper"][n]),
                                float(lower[n]),
                                float(upper[n]),
                                threshold,
                                int(final[n]),
                                int(final[n] and result["prefix_count"][n] == D),
                                float(reference_score[n]),
                                int(reference_alarm[n]),
                            ]
                        )
                row["snippet"] = str(folder / f"snippet_rank{rank}.csv")
        rows.append(row)
    saved = dict(
        schema=SCHEMA,
        complete=True,
        model_id=identity,
        seed=int(frozen["seed"]),
        dataset=dataset,
        record=record,
        ranks=list(ranks),
        horizon=model.HORIZON,
        neuron_count=D,
        rows=rows,
    )
    write_json(target, saved)
    return saved


def summarize(pairs, out):
    pairs = sorted(pairs, key=lambda p: (p["model_id"], p["dataset"], p["record"]))
    groups = []
    records = []
    for dataset in ("afdb", "ltafdb"):
        for seed in (321, 322, 323):
            selected = [p for p in pairs if p["dataset"] == dataset and p["seed"] == seed]
            expected = 23 if dataset == "afdb" else 84
            if len(selected) != expected:
                raise ValueError("Incomplete pair count")
            for rank in RANKS:
                rows = [next(r for r in p["rows"] if r["rank"] == rank) for p in selected]
                keys = (
                    "scored_frames",
                    "final_certified_frames",
                    "prefix_certified_frames",
                    "added_certified_frames",
                    "unknown_prefix_frames",
                    "unresolved_frames",
                    "certified_alarm_disagreements",
                )
                total = {k: sum(r[k] for r in rows) for k in keys}
                runs = np.array([length for r in rows for length in r["full_grid_unresolved_run_seconds"]])
                group = dict(
                    dataset=dataset,
                    seed=seed,
                    rank=rank,
                    records=expected,
                    **total,
                    state_bytes=rows[0]["state_bytes"],
                    kernel_bytes=rows[0]["kernel_bytes"],
                    final_coverage=total["final_certified_frames"] / total["scored_frames"],
                    prefix_coverage=total["prefix_certified_frames"] / total["scored_frames"],
                    coverage_gain=total["added_certified_frames"] / total["scored_frames"],
                    unresolved_run_count=int(len(runs)),
                    unresolved_run_seconds_quantiles={
                        str(q): float(np.quantile(runs, q)) if len(runs) else None
                        for q in (0.5, 0.9, 0.95, 0.99, 1.0)
                    },
                    unresolved_run_ge_30_seconds=int(np.count_nonzero(runs >= 30)),
                    unresolved_run_ge_300_seconds=int(np.count_nonzero(runs >= 300)),
                    margin_bin_edges=rows[0]["margin_bin_edges"],
                    unresolved_margin_hist=np.sum(
                        [r["unresolved_margin_hist"] for r in rows], axis=0
                    ).tolist(),
                    available_margin_hist=np.sum([r["available_margin_hist"] for r in rows], axis=0).tolist(),
                    periods=[],
                )
                # Paired record bootstrap; the same sampled recordings supply all policies.
                rng = np.random.default_rng(20261003)
                take = rng.integers(0, expected, size=(1000, expected))
                denominator = np.array([r["scored_frames"] for r in rows])[take].sum(axis=1)
                numerators = dict(
                    final=np.array([r["final_certified_frames"] for r in rows]),
                    prefix=np.array([r["prefix_certified_frames"] for r in rows]),
                    gain=np.array([r["added_certified_frames"] for r in rows]),
                    global_envelope=np.array([r["global_envelope"]["scored_certified_frames"] for r in rows]),
                )
                group["record_bootstrap_95_ci"] = {
                    name: np.quantile(values[take].sum(axis=1) / denominator, [0.025, 0.975]).tolist()
                    for name, values in numerators.items()
                }
                for start in (0.0, 36000.0, 72000.0):
                    periods = [p for r in rows for p in r["periods"] if p["start_seconds"] == start]
                    if periods:
                        tt = {
                            k: sum(p[k] for p in periods)
                            for k in keys
                            if k != "certified_alarm_disagreements"
                        }
                        group["periods"].append(
                            dict(
                                start_seconds=start,
                                records=len(periods),
                                **tt,
                                final_coverage=tt["final_certified_frames"] / tt["scored_frames"],
                                prefix_coverage=tt["prefix_certified_frames"] / tt["scored_frames"],
                            )
                        )
                groups.append(group)
                gr = [r["global_envelope"] for r in rows]
                group["global_envelope"] = dict(
                    coverage=sum(r["scored_certified_frames"] for r in gr) / total["scored_frames"],
                    scored_certified_frames=sum(r["scored_certified_frames"] for r in gr),
                    state_bytes=gr[0]["state_bytes"],
                    added_by_three_trace_frames=sum(r["added_by_three_trace_frames"] for r in gr),
                    global_only_frames=sum(r["global_only_frames"] for r in gr),
                    certified_alarm_disagreements=sum(r["certified_alarm_disagreements"] for r in gr),
                )
                group["state_with_kernel_bytes"] = group["state_bytes"] + group["kernel_bytes"]
                group["global_envelope"]["state_with_kernel_bytes"] = (
                    gr[0]["state_bytes"] + group["kernel_bytes"]
                )
                for p, r in zip(selected, rows):
                    records.append(
                        dict(
                            dataset=dataset,
                            seed=seed,
                            model_id=p["model_id"],
                            record=p["record"],
                            rank=rank,
                            state_bytes=r["state_bytes"],
                            final_coverage=r["final_coverage"],
                            prefix_coverage=r["prefix_coverage"],
                            coverage_gain=r["coverage_gain"],
                            unresolved_max_run_seconds=r["unresolved_max_run_seconds"],
                            **{k: r[k] for k in keys},
                        )
                    )
    budgets = []
    for dataset in ("afdb", "ltafdb"):
        for seed in (321, 322, 323):
            selected = [g for g in groups if g["dataset"] == dataset and g["seed"] == seed]
            for budget in (65536, 131072):
                for method in ("three_trace", "global_envelope"):
                    feasible = [
                        g
                        for g in selected
                        if (
                            g["state_with_kernel_bytes"]
                            if method == "three_trace"
                            else g["global_envelope"]["state_with_kernel_bytes"]
                        )
                        <= budget
                    ]
                    choice = max(feasible, key=lambda g: g["rank"])
                    budgets.append(
                        dict(
                            dataset=dataset,
                            seed=seed,
                            budget_bytes=budget,
                            method=method,
                            rank=choice["rank"],
                            state_with_kernel_bytes=(
                                choice["state_with_kernel_bytes"]
                                if method == "three_trace"
                                else choice["global_envelope"]["state_with_kernel_bytes"]
                            ),
                            coverage=(
                                choice["final_coverage"]
                                if method == "three_trace"
                                else choice["global_envelope"]["coverage"]
                            ),
                            selection="Largest predeclared rank fitting numerical-state-plus-kernel budget; coverage never enters rank selection.",
                        )
                    )
    write_json(
        out / "summary.json",
        dict(
            schema=SCHEMA,
            complete=True,
            pairs=len(pairs),
            groups=groups,
            budget_comparisons=budgets,
            policy_note="Prefix-gated policy and final interval policy reuse identical full three-trace states. Prefix gate requires every internal spike from record start through current frame to be determined, including EWMA history. Added frames are final interval decisions with an unknown complete prefix. No independent optimized prefix solver is claimed.",
            run_note="Maximal unresolved spans use every input frame; report spans intersecting scoring. Duration is full span length including intervening unscored frames. Scored duration separately retained per pair.",
            timing_note="Bulk mechanism replay elapsed is not isolated inference timing. Existing paired timing results retain their original scope; both audit policies use the same solver.",
            arithmetic_note="Real-arithmetic envelopes evaluated in float64; reference checks are empirical, not directed-rounding guarantees.",
        ),
    )
    with (out / "per_record.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    flat = [
        dict(
            **{
                k: g[k]
                for k in (
                    "dataset",
                    "seed",
                    "rank",
                    "records",
                    "state_bytes",
                    "kernel_bytes",
                    "state_with_kernel_bytes",
                    "final_coverage",
                    "prefix_coverage",
                    "coverage_gain",
                    "scored_frames",
                    "added_certified_frames",
                    "unresolved_frames",
                    "unresolved_run_count",
                )
            },
            global_envelope_coverage=g["global_envelope"]["coverage"],
            global_envelope_state_bytes=g["global_envelope"]["state_bytes"],
            global_envelope_state_with_kernel_bytes=g["global_envelope"]["state_with_kernel_bytes"],
        )
        for g in groups
    ]
    with (out / "coverage_state.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    return groups


def run_timing(root, out, matched_budget=False):
    """Time complete calls after the mechanism replay has finished."""
    from ecg_timing import select_cases, timed_call
    from ecg_compare import _warmup
    import statistics

    if not json.loads((out / "completion.json").read_text())["complete"]:
        raise ValueError("Complete bulk replay first")
    folder = out / "paired_timing"
    if folder.exists():
        raise FileExistsError("Fresh timing directory required")
    folder.mkdir()
    cases = select_cases(root)
    rows = []
    summaries = []
    rng = np.random.default_rng(20261003)
    _warmup()
    if matched_budget:
        plans = json.loads((out / "plan.json").read_text())["plans"]
        methods = [
            ("certified_soe" if p["method"] == "three_trace" else "global_envelope", p["rank"]) for p in plans
        ]
    else:
        methods = [
            ("certified_soe", 32),
            ("certified_soe", 64),
            ("global_envelope", 32),
            ("global_envelope", 64),
        ]

    def call(currents, frozen, method, rank):
        if method == "certified_soe":
            return timed_call(currents, frozen, method, rank)
        start = time.perf_counter()
        q, eta = model.coefficients(frozen["alpha"], frozen["h"], frozen["leak"])
        fit = model.bank(frozen["alpha"], rank, model.HORIZON, 8, True)
        k = model.discrete_kernel(np.arange(1, 9), frozen["alpha"])
        decay = np.exp(-frozen["h"] / frozen["taus"])
        gs, pre, post, B, cert, zlo, zhi, logit = global_envelope(
            currents,
            q,
            eta,
            k,
            fit["weights"],
            fit["rho"],
            fit["epsilon"],
            frozen["threshold"],
            decay,
            frozen["head"],
            frozen["bias"],
            frozen["common"],
            frozen["alpha"],
        )
        solver = time.perf_counter() - start
        begin = time.perf_counter()
        pv = np.ones(len(currents), bool)
        threshold = frozen["probability_threshold"]
        probability = expit(logit)
        lower = expit(zlo)
        upper = expit(zhi)
        scorelo, _, _ = causal_alarm(lower, pv, threshold, 3)
        scorehi, _, _ = causal_alarm(upper, pv, threshold, 3)
        _, alarm, _ = causal_alarm(probability, pv, threshold, 3)
        alarm_cert = (scorelo >= threshold) | (scorehi < threshold)
        read = time.perf_counter() - begin
        elapsed = time.perf_counter() - start
        D = currents.shape[1]
        return dict(
            method=method,
            rank=rank,
            inference_elapsed=elapsed,
            solver_call_elapsed=solver,
            readout_alarm_elapsed=read,
            state_bytes=(rank + 8) * D * 8 + 2 * D * 8 + 3 * D * len(decay) * 8 + 96,
            kernel_bytes=k.nbytes + fit["weights"].nbytes + fit["rho"].nbytes + decay.nbytes,
            spike_count=int(gs.sum()),
            alarm_count=int(alarm.sum()),
            probability_sum=float(probability.sum()),
            alarm_certified_frames=int(alarm_cert.sum()),
        )

    for case in cases:
        frozen = _load_model(case["model_path"])
        with np.load(case["feature_path"], allow_pickle=False) as z:
            X = z["X"]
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
        for method, rank in methods:
            call(currents, frozen, method, rank)
        for repetition in range(5):
            for index in rng.permutation(len(methods)):
                method, rank = methods[index]
                row = call(currents, frozen, method, rank)
                row.update(
                    dataset=case["dataset"],
                    record=case["record"],
                    model_id=case["model_id"],
                    repetition=repetition,
                )
                rows.append(row)
        for method, rank in methods:
            selected = [
                r
                for r in rows
                if r["dataset"] == case["dataset"] and r["method"] == method and r["rank"] == rank
            ]
            vals = [r["inference_elapsed"] for r in selected]
            summaries.append(
                dict(
                    dataset=case["dataset"],
                    record=case["record"],
                    method=method,
                    rank=rank,
                    median_seconds=statistics.median(vals),
                    min_seconds=min(vals),
                    max_seconds=max(vals),
                    state_with_kernel_bytes=selected[0]["state_bytes"] + selected[0]["kernel_bytes"],
                )
            )
        for rank in sorted(set(r for _, r in methods)):
            matched = [r for r in rows if r["dataset"] == case["dataset"] and r["rank"] == rank]
            if len({r["spike_count"] for r in matched}) != 1 or len({r["alarm_count"] for r in matched}) != 1:
                raise ValueError("Timing nominal outputs mismatch")
    write_json(
        folder / "summary.json",
        dict(
            complete=True,
            repeats=5,
            order_seed=20261003,
            groups=summaries,
            scope="Complete cached solver calls plus nominal probability/alarm and interval probability/alarm, excluding projection, loading, warmup, task scoring and serialization. Two records selected by lexicographic ID, main seed321 frozen models. No process peak memory claim.",
            threads={
                k: os.getenv(k)
                for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]
            },
            nominal_output_note="Global-envelope implementation additionally accumulates the nominal logit alongside already-maintained nominal EWMA features. This output does not enter either envelope recurrence or certificate decision.",
        ),
    )
    with (folder / "runs.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def budget_plan(alpha):
    """Largest integer rank under budget; failures cause rank-by-rank descent."""
    plans = []
    for budget in (65536, 131072):
        for method, coefficient, constant in [("three_trace", 1552, 17144), ("global_envelope", 528, 9912)]:
            maximum = (budget - constant) // coefficient
            failures = []
            for rank in range(maximum, 0, -1):
                try:
                    start = time.perf_counter()
                    fit = model.bank(alpha, rank, model.HORIZON, 8, True)
                    if not np.isfinite(fit["epsilon"]) or fit["epsilon"] >= 1:
                        raise ValueError("epsilon must be finite and <1")
                    plans.append(
                        dict(
                            budget_bytes=budget,
                            method=method,
                            maximum_budget_rank=maximum,
                            rank=rank,
                            state_with_kernel_bytes=coefficient * rank + constant,
                            epsilon=float(fit["epsilon"]),
                            bank_fit_validation_seconds=time.perf_counter() - start,
                            failed_ranks=failures,
                        )
                    )
                    break
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    failures.append(dict(rank=rank, error_type=type(exc).__name__, error=str(exc)))
            else:
                raise RuntimeError("No admissible certified bank in budget")
    return plans


def audit_kernel_modes(out):
    rows = []
    for rank in sorted(set(RANKS + (31, 73, 105, 229))):
        fit = model.bank(0.6, rank, model.HORIZON, 8, True)
        active = int(np.count_nonzero(fit["weights"]))
        rows.append(
            dict(
                allocated_modes=rank,
                nonzero_modes=active,
                exact_zero_modes=rank - active,
                epsilon=float(fit["epsilon"]),
                three_trace_allocated_state_with_kernel_bytes=1552 * rank + 17144,
                global_envelope_allocated_state_with_kernel_bytes=528 * rank + 9912,
                three_trace_exact_zero_pruned_state_with_kernel_bytes=1552 * active + 17144,
                global_envelope_exact_zero_pruned_state_with_kernel_bytes=528 * active + 9912,
            )
        )
    write_json(
        out / "kernel_mode_audit.json",
        dict(
            rows=rows,
            scope="Exact zero-weight removal only, no small-positive threshold. Pruned totals are an analytical allocation calculation; full experiments and timings use unpruned allocated modes. They are not measured memory or timing of a pruned implementation. Deleting zero-weight modes leaves the real-arithmetic kernel and envelope unchanged.",
            budget_note="Matched-budget integer-rank comparison fills allocated unpruned mode budgets. It is not an optimal memory allocation or a search over all positive SOE banks.",
        ),
    )


def analyze_budget_pair(comparison_path, root, out, plans):
    previous = json.loads(comparison_path.read_text())
    identity = previous["model_id"]
    dataset = previous["dataset"]
    record = previous["record"]
    target = out / "pairs" / identity / dataset / record / "budget.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if not saved.get("complete") or saved["plans"] != plans:
            raise ValueError("Budget resume differs")
        return saved
    frozen = _load_model(root / "results" / "task" / "models" / (identity + ".npz"))
    if frozen["W"].shape[1] != 64 or len(frozen["taus"]) != 3 or frozen["alpha"] != 0.6:
        raise ValueError("Budget state formula requires main model")
    with np.load(root / "data" / "features" / dataset / (record + ".npz"), allow_pickle=False) as z:
        X = z["X"]
        y = z["y"]
        mask = z["mask"].astype(bool)
    with np.load(comparison_path.parent / "full_reference.npz", allow_pickle=False) as z:
        reference_logit = z["logit"]
        reference_alarm = z["alarm"].astype(bool)
        reference_spikes = (
            np.unpackbits(z["spikes_packed"], bitorder="little")[: len(X) * 64]
            .reshape(len(X), 64)
            .astype(bool)
        )
    scoring = mask & ((y == 0) | (y == 1))
    pv = np.ones(len(X), bool)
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
    threshold = frozen["probability_threshold"]
    rows = []
    for plan in plans:
        rank = plan["rank"]
        method = plan["method"]
        fit = model.bank(0.6, rank, model.HORIZON, 8, True)
        if method == "three_trace":
            result = model.certified_soe(
                currents,
                frozen["head"],
                frozen["bias"],
                common,
                alpha=0.6,
                h=frozen["h"],
                leak=frozen["leak"],
                theta=frozen["threshold"],
                rank=rank,
                taus=frozen["taus"],
            )
            zlo = result["logit_lower"]
            zhi = result["logit_upper"]
            cert = result["certified"]
            spikes = result["spikes"]
            if int(result["state_bytes"] + result["kernel_bytes"] + 96) != plan["state_with_kernel_bytes"]:
                raise ValueError("Budget state formula mismatch")
        else:
            q, eta = model.coefficients(0.6, frozen["h"], frozen["leak"])
            k = model.discrete_kernel(np.arange(1, 9), 0.6)
            decay = np.exp(-frozen["h"] / frozen["taus"])
            spikes, pre, post, B, cert, zlo, zhi, logit = global_envelope(
                currents,
                q,
                eta,
                k,
                fit["weights"],
                fit["rho"],
                fit["epsilon"],
                frozen["threshold"],
                decay,
                frozen["head"],
                frozen["bias"],
                common,
                0.6,
            )
            nominal = model._plain(currents, q, eta, k, fit["weights"], fit["rho"], frozen["threshold"])
            if not np.array_equal(spikes, nominal[0]):
                raise ValueError("Budget global nominal mismatch")
        lower, _, _ = causal_alarm(expit(zlo), pv, threshold, 3)
        upper, _, _ = causal_alarm(expit(zhi), pv, threshold, 3)
        final = (lower >= threshold) | (upper < threshold)
        check = _bound_check(reference_logit, zlo, zhi)
        wrong = int(np.count_nonzero(final & ((lower >= threshold) != reference_alarm)))
        wrong_spikes = int(np.count_nonzero(cert.astype(bool) & (spikes.astype(bool) != reference_spikes)))
        if wrong or wrong_spikes or check["violation_count_beyond_diagnostic_slack"]:
            raise ValueError("Budget reference checks failed")
        rows.append(
            dict(
                budget_bytes=plan["budget_bytes"],
                method=method,
                rank=rank,
                epsilon=float(fit["epsilon"]),
                state_with_kernel_bytes=plan["state_with_kernel_bytes"],
                scored_frames=int(scoring.sum()),
                certified_frames=int(np.count_nonzero(final & scoring)),
                coverage=float(np.mean(final[scoring])),
                certified_alarm_disagreements=wrong,
                certified_internal_wrong_spikes=wrong_spikes,
                logit_bound_check=check,
            )
        )
    saved = dict(
        complete=True,
        plans=plans,
        model_id=identity,
        dataset=dataset,
        record=record,
        seed=int(frozen["seed"]),
        rows=rows,
    )
    write_json(target, saved)
    return saved


def run_budget(root, out, workers, limit=None):
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.json"
    if plan_path.exists():
        plans = json.loads(plan_path.read_text())["plans"]
        for plan in plans:
            model.bank(0.6, plan["rank"], model.HORIZON, 8, True)
    else:
        plans = budget_plan(0.6)
        write_json(
            plan_path,
            dict(
                plans=plans,
                selection="Maximum integer rank under state-plus-kernel budget. On NNLS/epsilon validation failure, descend one integer rank until admissible; never use coverage for fallback.",
                state_formula="D64,W8,M3. Three-trace total1552*K+17144; global-envelope total528*K+9912 bytes. Includes implementation prefix bits for three-trace, nominal/low/high EWMA, three alarm buffers and kernel, excludes frozen models and retained outputs.",
            ),
        )
    print(json.dumps(dict(plans=plans)), flush=True)
    paths = sorted((root / "results" / "comparisons").glob("*/*/*/comparison.json"))
    if len(paths) != 321:
        raise ValueError("Expected321 frozen pairs")
    if limit:
        paths = paths[:limit]
    start = time.perf_counter()
    pairs = []
    if workers == 1:
        for i, path in enumerate(paths):
            pair = analyze_budget_pair(path, root, out, plans)
            pairs.append(pair)
            print(
                json.dumps(
                    dict(
                        completed=i + 1,
                        total=len(paths),
                        elapsed=time.perf_counter() - start,
                        model_id=pair["model_id"],
                        record=pair["record"],
                    )
                ),
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(analyze_budget_pair, path, root, out, plans) for path in paths]
            for i, job in enumerate(as_completed(jobs)):
                pair = job.result()
                pairs.append(pair)
                print(
                    json.dumps(
                        dict(
                            completed=i + 1,
                            total=len(paths),
                            elapsed=time.perf_counter() - start,
                            model_id=pair["model_id"],
                            record=pair["record"],
                        )
                    ),
                    flush=True,
                )
    if limit:
        return
    groups = []
    for dataset in ("afdb", "ltafdb"):
        for seed in (321, 322, 323):
            pp = sorted(
                [p for p in pairs if p["dataset"] == dataset and p["seed"] == seed], key=lambda p: p["record"]
            )
            if len(pp) != (23 if dataset == "afdb" else 84):
                raise ValueError("Incomplete budget pairs")
            for budget in (65536, 131072):
                rng = np.random.default_rng(20261003)
                take = rng.integers(0, len(pp), size=(1000, len(pp)))
                method_rows = {
                    method: [
                        next(r for r in pair["rows"] if r["budget_bytes"] == budget and r["method"] == method)
                        for pair in pp
                    ]
                    for method in ("three_trace", "global_envelope")
                }
                denomin = np.array([r["scored_frames"] for r in method_rows["three_trace"]])
                numerators = {
                    m: np.array([r["certified_frames"] for r in rr]) for m, rr in method_rows.items()
                }
                denom_boot = denomin[take].sum(axis=1)
                group = dict(
                    dataset=dataset,
                    seed=seed,
                    budget_bytes=budget,
                    records=len(pp),
                    scored_frames=int(denomin.sum()),
                    methods={},
                )
                for method, rr in method_rows.items():
                    group["methods"][method] = dict(
                        rank=rr[0]["rank"],
                        epsilon=rr[0]["epsilon"],
                        state_with_kernel_bytes=rr[0]["state_with_kernel_bytes"],
                        coverage=float(numerators[method].sum() / denomin.sum()),
                        certified_frames=int(numerators[method].sum()),
                        record_bootstrap_95_ci=np.quantile(
                            numerators[method][take].sum(axis=1) / denom_boot, [0.025, 0.975]
                        ).tolist(),
                        certified_alarm_disagreements=sum(r["certified_alarm_disagreements"] for r in rr),
                        certified_internal_wrong_spikes=sum(r["certified_internal_wrong_spikes"] for r in rr),
                        max_logit_positive_excess=max(
                            r["logit_bound_check"]["max_positive_excess"] for r in rr
                        ),
                    )
                delta = numerators["three_trace"] - numerators["global_envelope"]
                group.update(
                    coverage_difference_three_minus_global=float(delta.sum() / denomin.sum()),
                    paired_record_bootstrap_difference_95_ci=np.quantile(
                        delta[take].sum(axis=1) / denom_boot, [0.025, 0.975]
                    ).tolist(),
                )
                groups.append(group)
    write_json(
        out / "summary.json",
        dict(
            complete=True,
            pairs=len(pairs),
            plans=plans,
            groups=groups,
            arithmetic_note="Analytical real-arithmetic envelopes evaluated in float64, empirically checked against archived float64 full-history reference; not directed rounding.",
        ),
    )
    write_json(
        out / "completion.json",
        dict(
            complete=True,
            pairs=len(pairs),
            workers=workers,
            elapsed_seconds=time.perf_counter() - start,
            threads={
                k: os.getenv(k)
                for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]
            },
        ),
    )
    export_budget_csv(out)


def export_budget_csv(out):
    summary = json.loads((out / "summary.json").read_text())
    rows = []
    group_rows = []
    for path in sorted((out / "pairs").glob("*/*/*/budget.json")):
        p = json.loads(path.read_text())
        for r in p["rows"]:
            rows.append(
                dict(
                    dataset=p["dataset"],
                    seed=p["seed"],
                    model_id=p["model_id"],
                    record=p["record"],
                    **{
                        k: r[k]
                        for k in (
                            "budget_bytes",
                            "method",
                            "rank",
                            "epsilon",
                            "state_with_kernel_bytes",
                            "scored_frames",
                            "certified_frames",
                            "coverage",
                            "certified_alarm_disagreements",
                            "certified_internal_wrong_spikes",
                        )
                    },
                )
            )
    for g in summary["groups"]:
        for method, r in g["methods"].items():
            group_rows.append(
                dict(
                    dataset=g["dataset"],
                    seed=g["seed"],
                    budget_bytes=g["budget_bytes"],
                    records=g["records"],
                    method=method,
                    rank=r["rank"],
                    epsilon=r["epsilon"],
                    state_with_kernel_bytes=r["state_with_kernel_bytes"],
                    scored_frames=g["scored_frames"],
                    certified_frames=r["certified_frames"],
                    coverage=r["coverage"],
                    coverage_ci_lower=r["record_bootstrap_95_ci"][0],
                    coverage_ci_upper=r["record_bootstrap_95_ci"][1],
                    coverage_difference_three_minus_global=g["coverage_difference_three_minus_global"],
                    difference_ci_lower=g["paired_record_bootstrap_difference_95_ci"][0],
                    difference_ci_upper=g["paired_record_bootstrap_difference_95_ci"][1],
                )
            )
    for name, data in [("per_record.csv", rows), ("summary_groups.csv", group_rows)]:
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecg-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--timing-only", action="store_true")
    p.add_argument("--matched-budget", action="store_true")
    p.add_argument("--kernel-audit", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    root = args.ecg_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.kernel_audit:
        audit_kernel_modes(out)
        return
    if args.timing_only:
        run_timing(root, out, args.matched_budget)
        if args.matched_budget:
            export_budget_csv(out)
        return
    if args.matched_budget:
        run_budget(root, out, args.workers, args.limit)
        return
    if args.summarize_only:
        pairs = [
            json.loads(path.read_text(encoding="utf8"))
            for path in sorted((out / "pairs").glob("*/*/*/mechanism.json"))
        ]
        if len(pairs) != 321 or any(not p["complete"] for p in pairs):
            raise ValueError("Incomplete mechanism pairs")
        summarize(pairs, out)
        return
    paths = sorted((root / "results" / "comparisons").glob("*/*/*/comparison.json"))
    if len(paths) != 321:
        raise ValueError(f"Expected321 pairs, found {len(paths)}")
    if args.limit:
        paths = paths[: args.limit]
    start = time.perf_counter()
    pairs = []
    if args.workers not in (1, 2, 3, 4):
        raise ValueError("Use one to four workers only")
    write_json(
        out / "environment.json",
        dict(
            schema=SCHEMA,
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            threads={
                k: os.getenv(k)
                for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]
            },
            workers=args.workers,
            source="Frozen features/models and archived full reference; no retraining or threshold adjustment",
            rank_list=list(RANKS),
            comparison_count=len(paths),
        ),
    )
    if args.workers == 1:
        for i, path in enumerate(paths):
            pair = analyze_pair(path, root, out)
            pairs.append(pair)
            print(
                json.dumps(
                    dict(
                        completed=i + 1,
                        total=len(paths),
                        model_id=pair["model_id"],
                        dataset=pair["dataset"],
                        record=pair["record"],
                        elapsed=time.perf_counter() - start,
                    )
                ),
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(analyze_pair, path, root, out) for path in paths]
            for i, job in enumerate(as_completed(jobs)):
                pair = job.result()
                pairs.append(pair)
                print(
                    json.dumps(
                        dict(
                            completed=i + 1,
                            total=len(paths),
                            model_id=pair["model_id"],
                            dataset=pair["dataset"],
                            record=pair["record"],
                            elapsed=time.perf_counter() - start,
                        )
                    ),
                    flush=True,
                )
    if not args.limit:
        summarize(pairs, out)
    write_json(
        out / "completion.json",
        dict(complete=not bool(args.limit), pairs=len(pairs), elapsed_seconds=time.perf_counter() - start),
    )


if __name__ == "__main__":
    main()
