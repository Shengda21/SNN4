"""Nonnegative sum-of-exponentials bank with finite-grid error bounds."""

import time
import numpy as np
from baselines import _prepare, discrete_kernel, fit_soe


def _bank(alpha, horizon, rank, recent):
    fit = fit_soe(alpha, max(horizon, recent + 1), rank, recent)
    epsilon = 0.0
    for start in range(recent + 1, horizon + 1, 4096):
        lag = np.arange(start, min(start + 4096, horizon + 1))
        actual = discrete_kernel(lag, alpha)
        approx = np.exp(-np.outer(lag - recent - 1, fit["lambdas"])) @ fit["weights"]
        epsilon = max(epsilon, float(np.max(np.abs(approx - actual) / actual)))
    return dict(weights=fit["weights"], rho=fit["rho"], epsilon=epsilon, rank=rank)


def _run(inputs, alpha, h, leak, threshold, recurrent, ranks, exact_recent, tolerance, diagnostics=False):
    start = time.perf_counter()
    x, q, eta, r = _prepare(inputs, alpha, h, leak, threshold, recurrent)
    if int(exact_recent) != exact_recent or exact_recent < 0:
        raise ValueError("exact_recent must be a nonnegative integer")
    if not ranks or any(int(k) != k or k < 1 for k in ranks):
        raise ValueError("ranks must be positive integers")
    ranks = tuple(sorted(set(int(k) for k in ranks)))
    W = int(exact_recent)
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive")
    T, D = x.shape
    banks = [_bank(alpha, max(T - 1, 0), k, W) for k in ranks]
    for b in banks:
        b["trace"] = np.zeros((3, b["rank"], D))
    recent = np.zeros((3, W, D))
    kernel = discrete_kernel(np.arange(1, min(W, max(T - 1, 0)) + 1), alpha)
    voltage = np.zeros_like(x)
    post = np.zeros_like(x)
    errors = np.zeros_like(x)
    spikes = np.zeros_like(x, dtype=bool)
    certified = np.zeros_like(spikes)
    chosen = np.zeros(T, dtype=int)
    prev = np.zeros(D)
    setup = time.perf_counter() - start
    start = time.perf_counter()
    prefix = True
    first = None
    tol_fail = 0
    ops = 0
    diagnostic_local = np.zeros_like(x) if diagnostics else None
    diagnostic_inherited = np.zeros_like(x) if diagnostics else None
    diagnostic_cushion = np.zeros_like(x) if diagnostics else None
    for n in range(T):
        count = min(n, W)
        if count:
            slots = (n - np.arange(1, count + 1)) % W
            near = np.einsum("l,cld->cd", kernel[:count], recent[:, slots, :])
        else:
            near = np.zeros((3, D))
        current = x[n] if r is None else x[n] + prev @ r
        for b in banks:
            tails = np.einsum("k,ckd->cd", b["weights"], b["trace"])
            v = eta * current + q * (near[0] + tails[0])
            if b["epsilon"] < 1:
                e = q * (near[2] + (tails[2] + b["epsilon"] * tails[1]) / (1 - b["epsilon"]))
                e += 2e-12 * (1 + np.abs(v))
            else:
                e = np.full(D, np.inf)
            sep = np.abs(v - threshold) > e
            ops += 6 * b["rank"] * D
            if np.all(sep) and np.all(e <= tolerance):
                break
        if diagnostics:
            if b["epsilon"] < 1:
                diagnostic_local[n] = q * b["epsilon"] * tails[1] / (1 - b["epsilon"])
                diagnostic_inherited[n] = q * (near[2] + tails[2] / (1 - b["epsilon"]))
            else:
                diagnostic_local[n] = np.inf
                diagnostic_inherited[n] = np.inf
            diagnostic_cushion[n] = 2e-12 * (1 + np.abs(v))
        chosen[n] = b["rank"]
        if not np.all(sep):
            prefix = False
            if first is None:
                first = n
        certified[n] = sep & prefix
        voltage[n] = v
        errors[n] = e
        spikes[n] = v >= threshold
        post[n] = v - threshold * spikes[n]
        prev = spikes[n].astype(float)
        tol_fail += int(np.any(e > tolerance))
        if W == 0:
            incoming = np.stack((post[n], np.abs(post[n]), e))
        elif n >= W:
            incoming = recent[:, n % W, :].copy()
        else:
            incoming = np.zeros((3, D))
        for b in banks:
            b["trace"] *= b["rho"][None, :, None]
            b["trace"] += incoming[:, None, :]
            ops += 6 * b["rank"] * D
        if W:
            recent[:, n % W, :] = np.stack((post[n], np.abs(post[n]), e))
        ops += 6 * count * D + 5 * D + (0 if r is None else 2 * D * D)
    elapsed = time.perf_counter() - start
    state = recent.nbytes + sum(b["trace"].nbytes for b in banks) + 8 * D * 5
    params = kernel.nbytes + sum(b["weights"].nbytes + b["rho"].nbytes for b in banks)
    result = dict(
        voltage=voltage,
        pre=voltage,
        post=post,
        spikes=spikes,
        error_envelope=errors,
        certified=certified,
        first_unresolved=first,
        orders=chosen,
        selected_ranks=chosen,
        elapsed=elapsed,
        setup_elapsed=setup,
        tolerance_fail_steps=tol_fail,
        operation_estimate=ops,
        algorithm_state_bytes=state,
        kernel_parameter_bytes=params,
        per_neuron_history_bytes=state,
        shared_geometry_bytes=params,
        peak_blocks=0,
        retained_result_bytes=voltage.nbytes
        + post.nbytes
        + spikes.nbytes
        + errors.nbytes
        + certified.nbytes
        + chosen.nbytes,
        input_bytes=x.nbytes,
        recurrent_parameter_bytes=0 if r is None else r.nbytes,
        ranks=ranks,
        epsilons={b["rank"]: b["epsilon"] for b in banks},
        exact_recent=W,
        method="certified_soe" if len(ranks) == 1 else "adaptive_certified_soe",
        memory_note="All three traces for every rank bank and three recent rings are counted. "
        "Inputs, retained outputs, fixed parameters, temporary arrays and Python overhead excluded.",
        certificate_note="Exhaustive finite-horizon residual and analytical envelope evaluated in float64; "
        "not a formal floating-point interval enclosure.",
    )
    if diagnostics:
        result.update(
            local_kernel_error=diagnostic_local,
            inherited_feedback_error=diagnostic_inherited,
            numerical_cushion=diagnostic_cushion,
            diagnostic_retained_bytes=diagnostic_local.nbytes
            + diagnostic_inherited.nbytes
            + diagnostic_cushion.nbytes,
        )
        result[
            "memory_note"
        ] += " Optional diagnostic arrays are retained outputs, excluded from streaming state."
    return result


def run_certified_soe(
    inputs, alpha, h, leak, threshold=1.0, recurrent=None, rank=32, exact_recent=8, diagnostics=False
):
    return _run(inputs, alpha, h, leak, threshold, recurrent, (rank,), exact_recent, 1e100, diagnostics)


def run_adaptive_soe(
    inputs,
    alpha,
    h,
    leak,
    threshold=1.0,
    recurrent=None,
    ranks=(8, 16, 32, 48),
    exact_recent=8,
    tolerance=1e-7,
    diagnostics=False,
):
    return _run(inputs, alpha, h, leak, threshold, recurrent, ranks, exact_recent, tolerance, diagnostics)
