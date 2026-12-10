"""Binary64 solvers of the fractional spike recurrence: full history and sum-of-exponentials fits."""

import math
import time
import numpy as np
from scipy.optimize import nnls


def discrete_kernel(lags, alpha):
    x = np.asarray(lags, dtype=np.float64)
    if not 0 < alpha < 1 or np.any(x < 1):
        raise ValueError("Require 0<alpha<1 and lags>=1")
    beta = 1 - alpha
    prev = np.empty_like(x)
    first = x == 1
    prev[first] = 1
    z = x[~first] - 1
    prev[~first] = z**beta * np.expm1(beta * np.log1p(1 / z))
    return prev - x**beta * np.expm1(beta * np.log1p(1 / x))


def _prepare(inputs, alpha, h, leak, threshold, recurrent):
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("inputs must be finite (T,D)")
    if not (0 < alpha < 1 and h > 0 and leak >= 0 and threshold > 0):
        raise ValueError("Require 0<alpha<1, h>0, leak>=0, threshold>0")
    if not all(math.isfinite(v) for v in (alpha, h, leak, threshold)):
        raise ValueError("parameters must be finite")
    d = x.shape[1]
    r = None if recurrent is None else np.asarray(recurrent, dtype=np.float64)
    if r is not None and (r.shape != (d, d) or not np.all(np.isfinite(r))):
        raise ValueError("recurrent must be finite (D,D)")
    c = h ** (-alpha) / math.gamma(2 - alpha)
    return x, c / (c + leak), 1 / (c + leak), r


def fit_soe(alpha, horizon, rank, exact_recent=8, samples=512):
    """NNLS relative-residual fit on logarithmically sampled integer tail lags.

    Tail kernel: sum_k weights[k]*rho[k]**(lag-W-1), lag>=W+1.
    The horizon-limited fit does not certify an infinite-time approximation.
    """
    if rank < 1 or int(rank) != rank or exact_recent < 0 or int(exact_recent) != exact_recent:
        raise ValueError("rank positive integer; exact_recent nonnegative integer")
    rank, w = int(rank), int(exact_recent)
    horizon = max(int(horizon), w + 1)
    lambdas = np.geomspace(0.1 / horizon, max(1.0, 10.0 / (w + 1)), rank)
    rho = np.exp(-lambdas)
    lags = np.unique(
        np.concatenate(
            (
                np.rint(np.geomspace(w + 1, horizon, samples)).astype(int),
                np.arange(w + 1, min(horizon + 1, w + 33)),
            )
        )
    )
    target = discrete_kernel(lags, alpha)
    design = np.exp(-np.outer(lags - w - 1, lambdas))
    weights, _ = nnls(design / target[:, None], np.ones_like(target), maxiter=100 * rank)
    err = (design @ weights - target) / target
    return dict(
        weights=weights,
        rho=rho,
        lambdas=lambdas,
        sample_lags=lags,
        sample_max_relative_error=float(np.max(np.abs(err))),
        sample_rms_relative_error=float(np.sqrt(np.mean(err**2))),
        horizon=horizon,
        exact_recent=w,
    )


def _result(pre, post, spikes, elapsed, setup, state, kernel_bytes, x, r, ops, **extra):
    return dict(
        voltage=pre,
        pre=pre,
        post=post,
        spikes=spikes,
        elapsed=elapsed,
        setup_elapsed=setup,
        algorithm_state_bytes=int(state),
        kernel_parameter_bytes=int(kernel_bytes),
        retained_result_bytes=int(pre.nbytes + post.nbytes + spikes.nbytes),
        input_bytes=int(x.nbytes),
        recurrent_parameter_bytes=0 if r is None else r.nbytes,
        operation_estimate=int(ops),
        memory_note="Algorithm state is peak numeric streaming history and previous spikes; "
        "excludes retained outputs, inputs, fixed kernel/recurrent parameters, "
        "Python overhead and temporary arrays. Full reuses post output as history.",
        **extra,
    )


def run_full(inputs, alpha, h, leak, threshold, recurrent=None):
    begin = time.perf_counter()
    x, q, eta, r = _prepare(inputs, alpha, h, leak, threshold, recurrent)
    t, d = x.shape
    k = discrete_kernel(np.arange(1, max(t, 1)), alpha)
    pre, post, spikes = (np.zeros_like(x) for _ in range(3))
    setup = time.perf_counter() - begin
    start = time.perf_counter()
    for n in range(t):
        drive = x[n] if r is None or n == 0 else x[n] + spikes[n - 1] @ r
        memory = k[:n] @ post[n - 1 :: -1] if n else np.zeros(d)
        pre[n] = q * memory + eta * drive
        spikes[n] = pre[n] >= threshold
        post[n] = pre[n] - threshold * spikes[n]
    elapsed = time.perf_counter() - start
    ops = d * t * (t - 1) + 5 * t * d + (0 if r is None else 2 * max(t - 1, 0) * d * d)
    return _result(
        pre, post, spikes, elapsed, setup, (max(t - 1, 0) * d + d) * 8, k.nbytes, x, r, ops, method="full"
    )


def run_window(inputs, alpha, h, leak, threshold, window, recurrent=None):
    if window < 0 or int(window) != window:
        raise ValueError("window must be a nonnegative integer")
    begin = time.perf_counter()
    x, q, eta, r = _prepare(inputs, alpha, h, leak, threshold, recurrent)
    t, d = x.shape
    m = min(int(window), max(t - 1, 0))
    k = discrete_kernel(np.arange(1, m + 1), alpha)
    history = np.zeros((m, d))
    prev_spike = np.zeros(d)
    pre, post, spikes = (np.zeros_like(x) for _ in range(3))
    setup = time.perf_counter() - begin
    start = time.perf_counter()
    terms = 0
    for n in range(t):
        count = min(n, m)
        drive = x[n] if r is None else x[n] + prev_spike @ r
        memory = np.zeros(d)
        for lag in range(1, count + 1):
            memory += k[lag - 1] * history[(n - lag) % m]
        pre[n] = q * memory + eta * drive
        spikes[n] = pre[n] >= threshold
        post[n] = pre[n] - threshold * spikes[n]
        prev_spike[:] = spikes[n]
        if m:
            history[n % m] = post[n]
        terms += count
    elapsed = time.perf_counter() - start
    ops = 2 * d * terms + 5 * t * d + (0 if r is None else 2 * t * d * d)
    return _result(
        pre,
        post,
        spikes,
        elapsed,
        setup,
        (m * d + d) * 8,
        k.nbytes,
        x,
        r,
        ops,
        method="window",
        window=int(window),
    )


def run_soe(inputs, alpha, h, leak, threshold, rank, exact_recent=8, recurrent=None):
    begin = time.perf_counter()
    x, q, eta, r = _prepare(inputs, alpha, h, leak, threshold, recurrent)
    t, d = x.shape
    fit = fit_soe(alpha, max(t - 1, 1), rank, exact_recent)
    w = int(exact_recent)
    b, rho = fit["weights"], fit["rho"]
    k = discrete_kernel(np.arange(1, w + 1), alpha)
    recent = np.zeros((w, d))
    tail = np.zeros((int(rank), d))
    prev_spike = np.zeros(d)
    pre, post, spikes = (np.zeros_like(x) for _ in range(3))
    setup = time.perf_counter() - begin
    start = time.perf_counter()
    terms = 0
    for n in range(t):
        count = min(n, w)
        memory = b @ tail
        for lag in range(1, count + 1):
            memory += k[lag - 1] * recent[(n - lag) % w]
        drive = x[n] if r is None else x[n] + prev_spike @ r
        pre[n] = q * memory + eta * drive
        spikes[n] = pre[n] >= threshold
        post[n] = pre[n] - threshold * spikes[n]
        prev_spike[:] = spikes[n]
        # At next time step this oldest recent sample has lag W+1.
        tail *= rho[:, None]
        if w == 0:
            tail += post[n]
        elif n >= w:
            tail += recent[n % w]
        if w:
            recent[n % w] = post[n]
        terms += count
    elapsed = time.perf_counter() - start
    ops = 2 * d * terms + 4 * t * int(rank) * d + 5 * t * d + (0 if r is None else 2 * t * d * d)
    meta = {
        key: value for key, value in fit.items() if key not in ("weights", "rho", "lambdas", "sample_lags")
    }
    return _result(
        pre,
        post,
        spikes,
        elapsed,
        setup,
        ((w + int(rank)) * d + d) * 8,
        k.nbytes + b.nbytes + rho.nbytes,
        x,
        r,
        ops,
        method="soe",
        rank=int(rank),
        fit=meta,
    )
