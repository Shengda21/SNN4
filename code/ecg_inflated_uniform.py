"""Corrected uniform certificate: grouped magnitude histories in binary32 with the corrected query."""

from __future__ import annotations
import time
import numpy as np
from numba import njit
import ecg_model as model
from ecg_adaptive_history import W, pruned_bank, _sigmoid
from ecg_reset_envelope import _reset_radius
from ecg_inflated_bound import (
    _nearest_update32,
    _inflation_factor,
    inflation_constants as _shared_constants,
    TINY32,
    TINY64,
)

SCHEMA = "inflated_uniform_v1"


@njit(cache=True)
def _core_uniform(
    x,
    q,
    eta,
    k,
    b,
    rho,
    eps,
    theta,
    decay,
    head,
    bias,
    common,
    alpha,
    threshold,
    mode,
    diagnostics,
    groups,
    group_index,
    tight,
    offsetA,
):
    """Aggregate-readout uniform (mode 1) or full three-trace (mode 3)."""
    T, D = x.shape
    K = len(b)
    M = len(decay)
    signed = np.zeros((K, D))
    group_a = np.zeros((K, groups), np.float32)
    group_incoming = np.zeros(groups)
    group_tail = np.zeros(groups)
    magnitude = np.zeros((K, D)) if mode == 3 else np.zeros((0, 0))
    error = np.zeros((K, D)) if mode == 3 else np.zeros((0, 0))
    recent_u = np.zeros((W, D))
    recent_e = np.zeros((W, D)) if mode == 3 else np.zeros((0, 0))
    umax = np.zeros(D) if mode == 1 else np.zeros(0)
    emax = np.zeros(D) if mode == 1 else np.zeros(0)
    aggregate = np.zeros(M)
    aggregate_lo = np.zeros(M)
    aggregate_hi = np.zeros(M)
    spikes = np.zeros((T, D), np.uint8)
    logits = np.zeros(T)
    lower = np.zeros(T)
    upper = np.zeros(T)
    probability = np.zeros(T)
    alarm = np.zeros(T, np.uint8)
    alarm_cert = np.zeros(T, np.uint8)
    alarm_lower = np.zeros(T)
    alarm_upper = np.zeros(T)
    bounds = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    post_bounds = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    certified = np.zeros((T, D), np.uint8) if diagnostics else np.zeros((0, 0), np.uint8)
    voltage = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    uncertain = 0
    m_round = 2 * K + 4
    aw = (W + 1.0) ** (1.0 - alpha) - W ** (1.0 - alpha)
    for n in range(T):
        factor = _inflation_factor(n, m_round)
        an = (n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha)
        mass = 1.0 - an
        tailmass = max(0.0, aw - an) if n > W else 0.0
        if groups:
            for g in range(groups):
                group_incoming[g] = 0.0
                group_tail[g] = 0.0
                for r in range(K):
                    group_tail[g] += b[r] * np.float64(group_a[r, g])
                group_tail[g] = factor * group_tail[g] + offsetA
                if not np.isfinite(group_tail[g]):
                    raise OverflowError("Nonfinite inflated group magnitude query")
            if n >= W:
                for d in range(D):
                    g = group_index[d]
                    old_abs = abs(recent_u[n % W, d])
                    if old_abs > group_incoming[g]:
                        group_incoming[g] = old_abs
        for m in range(M):
            aggregate[m] *= decay[m]
            aggregate_lo[m] *= decay[m]
            aggregate_hi[m] *= decay[m]
        for d in range(D):
            tail_u = 0.0
            tail_a = 0.0
            tail_e = 0.0
            near_u = 0.0
            near_e = 0.0
            for r in range(K):
                tail_u += b[r] * signed[r, d]
                if mode == 3:
                    tail_a += b[r] * magnitude[r, d]
                    tail_e += b[r] * error[r, d]
            for l in range(min(n, W)):
                idx = (n - l - 1) % W
                near_u += k[l] * recent_u[idx, d]
                if mode == 3:
                    near_e += k[l] * recent_e[idx, d]
            v = q * (near_u + tail_u) + eta * x[n, d]
            if mode == 1:
                if groups:
                    allowance = tailmass * umax[d]
                    grouped = group_tail[group_index[d]] / (1.0 - eps)
                    if grouped < allowance:
                        allowance = grouped
                    B = q * (mass * emax[d] + eps * allowance)
                else:
                    B = q * (mass * emax[d] + eps * tailmass * umax[d])
            else:
                B = q * (near_e + (tail_e + eps * tail_a) / (1.0 - eps))
            B += 2e-12 * (1.0 + abs(v))
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = _reset_radius(v, B, theta, decided, tight)
            spikes[n, d] = s
            if diagnostics:
                voltage[n, d] = v
                bounds[n, d] = B
                post_bounds[n, d] = E
                certified[n, d] = decided
            if not decided:
                uncertain += 1
            if mode == 1:
                if E > emax[d]:
                    emax[d] = E
                if abs(u) > umax[d]:
                    umax[d] = abs(u)
            bit = 1.0 if s else 0.0
            sl = bit if decided else 0.0
            su = bit if decided else 1.0
            for m in range(M):
                p = 1.0 - decay[m]
                w = head[d * M + m]
                aggregate[m] += p * w * bit
                if w >= 0.0:
                    aggregate_lo[m] += p * w * sl
                    aggregate_hi[m] += p * w * su
                else:
                    aggregate_lo[m] += p * w * su
                    aggregate_hi[m] += p * w * sl
            incoming_u = recent_u[n % W, d] if n >= W else 0.0
            incoming_e = recent_e[n % W, d] if mode == 3 and n >= W else 0.0
            for r in range(K):
                signed[r, d] = rho[r] * signed[r, d] + incoming_u
                if mode == 3:
                    magnitude[r, d] = rho[r] * magnitude[r, d] + abs(incoming_u)
                    error[r, d] = rho[r] * error[r, d] + incoming_e
            recent_u[n % W, d] = u
            if mode == 3:
                recent_e[n % W, d] = E
        if groups:
            for g in range(groups):
                for r in range(K):
                    group_a[r, g] = _nearest_update32(rho[r], group_a[r, g], group_incoming[g])
        z = bias + common[n]
        zl = z
        zh = z
        for m in range(M):
            z += aggregate[m]
            zl += aggregate_lo[m]
            zh += aggregate_hi[m]
        logits[n] = z
        lower[n] = zl
        upper[n] = zh
        probability[n] = _sigmoid(z)
        score = 0.0
        score_l = 0.0
        score_u = 0.0
        for l in range(min(n + 1, 3)):
            idx = n - l
            score += probability[idx]
            score_l += _sigmoid(lower[idx])
            score_u += _sigmoid(upper[idx])
        divisor = min(n + 1, 3)
        score /= divisor
        score_l /= divisor
        score_u /= divisor
        alarm[n] = score >= threshold
        alarm_cert[n] = (score_l >= threshold) or (score_u < threshold)
        alarm_lower[n] = score_l
        alarm_upper[n] = score_u
    return (
        spikes,
        logits,
        lower,
        upper,
        probability,
        alarm,
        alarm_cert,
        alarm_lower,
        alarm_upper,
        bounds,
        certified,
        post_bounds,
        uncertain,
        voltage,
        group_a,
    )


def inflation_constants(weights, horizon):
    """Query factor and the single offset of the uniform certificate.

    m=2*K+4 because there is no error bank; factor_n and offsetA cost 16 bytes.
    """
    full = _shared_constants(weights, np.zeros(0), horizon)
    result = {key: value for key, value in full.items() if key not in ("offsetE", "weight_sums_upper")}
    result["weight_sum_upper"] = full["weight_sums_upper"][0]
    result["positive_queries"] = 1
    return result


def storage(K, D=64, M=3, groups=32):
    if not 1 <= groups <= D:
        raise ValueError("Require 1<=groups<=D")
    states = dict(
        inflation_factor=1,
        nominal_signed=K * D,
        nominal_recent=W * D,
        nominal_group_history=K * groups,
        nominal_group_incoming=groups,
        nominal_group_tail=groups,
        individual_umax=D,
        individual_emax=D,
        aggregate_readout=3 * M,
        group_index_int64=D,
    )
    dtypes = {
        name: (
            "float32"
            if name == "nominal_group_history"
            else "int64" if name == "group_index_int64" else "float64"
        )
        for name in states
    }
    state_item_bytes = {name: count * np.dtype(dtypes[name]).itemsize for name, count in states.items()}
    kernels = dict(inflation_offset=1, recent_kernel=W, nominal_weights_and_poles=2 * K, decay=M)
    state_bytes = sum(state_item_bytes.values())
    kernel_bytes = 8 * sum(kernels.values())
    saved = 4 * K * groups
    return dict(
        state_items=states,
        state_dtypes=dtypes,
        state_item_bytes=state_item_bytes,
        kernel_items=kernels,
        state_bytes=state_bytes,
        kernel_bytes=kernel_bytes,
        stream_queue_bytes=96,
        numeric_bytes=state_bytes + kernel_bytes + 96,
        bound_history_saved_numeric_bytes=saved,
        saved_numeric_bytes=saved - 16,
        equivalent_float64_numeric_bytes=state_bytes + kernel_bytes + 96 + saved - 16,
    )


def solve(
    currents,
    head,
    bias,
    common,
    alpha=0.6,
    h=2.0,
    leak=0.05,
    theta=1.0,
    taus=model.TAUS,
    *,
    fit=None,
    groups=32,
    probability_threshold=0.5,
    capture_diagnostics=False,
    reset_policy="tight",
    store_rounding="nearest_inflated",
    positive_dot_mode="legacy",
):
    """Corrected uniform certificate on one record.

    Groups are the contiguous mapping d*G//D. For D=64, W=8, M=3 and G>0 the numeric
    bytes, including the 96-byte queue, are 5904+16*G+(528+4*G)*K. Requires gradual underflow.
    """
    if store_rounding != "nearest_inflated" or positive_dot_mode != "legacy" or reset_policy != "tight":
        raise ValueError("Only nearest_inflated/legacy-dot/tight is supported")
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    tau = model._taus(taus)
    T, D = x.shape
    M = len(tau)
    if not 0.0 < alpha < 1.0 or not isinstance(groups, (int, np.integer)) or not 1 <= groups <= D:
        raise ValueError("Require fractional alpha and integer 1<=groups<=D")
    groups = int(groups)
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if (
        hd.shape != (D * M,)
        or cm.shape != (T,)
        or not np.isfinite(bias)
        or not np.all(np.isfinite(hd))
        or not np.all(np.isfinite(cm))
        or not 0.0 < probability_threshold < 1.0
    ):
        raise ValueError("Invalid readout")
    start = time.perf_counter()
    fit = pruned_bank(alpha) if fit is None else fit
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    eps = float(fit["epsilon"])
    if (
        b.ndim != 1
        or not len(b)
        or rho.shape != b.shape
        or not np.all(np.isfinite(b))
        or not np.all(np.isfinite(rho))
        or np.any(b <= 0.0)
        or np.any((rho < 0.0) | (rho > 1.0))
        or not 0.0 <= eps < 1.0
    ):
        raise ValueError("Invalid positive nominal bank")
    horizon = int(fit.get("horizon", model.HORIZON))
    if T - 1 > horizon or int(fit.get("recent", W)) != W or ("alpha" in fit and float(fit["alpha"]) != alpha):
        raise ValueError("Bank alpha/horizon/recent mismatch")
    constants = inflation_constants(b, horizon)
    if float(_nearest_update32(1.0, np.float32(TINY32), 0.0)) != TINY32 or np.float64(TINY64) == 0.0:
        raise RuntimeError("Gradual underflow is required")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    group_index = np.ascontiguousarray(np.arange(D, dtype=np.int64) * groups // D)
    setup_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    values = _core_uniform(
        x,
        q,
        eta,
        k,
        b,
        rho,
        eps,
        theta,
        decay,
        hd,
        float(bias),
        cm,
        alpha,
        probability_threshold,
        1,
        bool(capture_diagnostics),
        groups,
        group_index,
        True,
        constants["offsetA"],
    )
    elapsed = time.perf_counter() - start
    (spikes, z, lo, hi, p, alarm, cert, slo, shi, bpre, known, epost, uncertain, v, group_a) = values
    ledger = storage(len(b), D, M, groups)
    out = dict(
        spikes=spikes,
        logit=z,
        logit_lower=lo,
        logit_upper=hi,
        probability=p,
        alarm=alarm.astype(bool),
        alarm_certified=cert.astype(bool),
        alarm_score_lower=slo,
        alarm_score_upper=shi,
        epsilon=eps,
        active_modes=len(b),
        error_active_modes=0,
        groups=groups,
        elapsed=elapsed,
        setup_elapsed=setup_elapsed,
        schema=SCHEMA,
        policy="uniform",
        reset_policy=reset_policy,
        store_rounding=store_rounding,
        positive_dot_mode=positive_dot_mode,
        inflation_constants=constants,
        query_inflation="per_frame",
        horizon=horizon,
        bound_state_dtype="float32",
        nominal_state_dtype="float64",
        stats=dict(uncertain_spikes=int(uncertain)),
        **ledger,
        rounding_scope=constants["scope"],
        scope="Uniform coarse certificate with inflated positive grouped history only; 16B factor/offset included, no float64 shadow or fine history. Shared model/input/batched outputs/instrumentation excluded; remaining float64 guard/reset/readout retain original cushions.",
    )
    if capture_diagnostics:
        out.update(
            voltage=v,
            error_pre=bpre,
            error_post=epost,
            certified=known.astype(bool),
            group_magnitude_final=group_a,
        )
    return out


run = solve
fused_uniform = solve
