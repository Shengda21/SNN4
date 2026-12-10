"""Uniform certificate with error histories shared within neuron groups."""

from __future__ import annotations
import time
import numpy as np
from numba import njit
import ecg_model as model
from ecg_adaptive_history import W, _sigmoid
from ecg_reset_envelope import _reset_radius

SCHEMA = "grouped_temporal_error_v1"


@njit(cache=True)
def _core(
    x,
    q,
    eta,
    k,
    b,
    rho,
    eps,
    be,
    re,
    eps_e,
    theta,
    decay,
    head,
    bias,
    common,
    alpha,
    threshold,
    diagnostics,
    groups,
    group_index,
):
    T, D = x.shape
    K = len(b)
    L = len(be)
    M = len(decay)
    signed = np.zeros((K, D))
    recent_u = np.zeros((W, D))
    group_a = np.zeros((K, groups))
    group_incoming = np.zeros(groups)
    group_tail = np.zeros(groups)
    umax = np.zeros(D)
    emax = np.zeros(D)
    error_history = np.zeros((L, groups))
    error_incoming = np.zeros(groups)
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
    inherited_coarse = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    inherited_fine = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    nominal_allowance = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    uncertain = 0
    aw = (W + 1.0) ** (1.0 - alpha) - W ** (1.0 - alpha)
    for n in range(T):
        an = (n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha)
        mass = 1.0 - an
        tailmass = max(0.0, aw - an) if n > W else 0.0
        for g in range(groups):
            group_incoming[g] = 0.0
            group_tail[g] = 0.0
            error_incoming[g] = 0.0
            for r in range(K):
                group_tail[g] += b[r] * group_a[r, g]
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
            near_u = 0.0
            for r in range(K):
                tail_u += b[r] * signed[r, d]
            for l in range(min(n, W)):
                near_u += k[l] * recent_u[(n - l - 1) % W, d]
            v = q * (near_u + tail_u) + eta * x[n, d]
            g = group_index[d]
            allowance = tailmass * umax[d]
            grouped = group_tail[g] / (1.0 - eps)
            if grouped < allowance:
                allowance = grouped
            coarse = mass * emax[d]
            fine = 0.0
            for r in range(L):
                fine += be[r] * error_history[r, g]
            fine /= 1.0 - eps_e
            inherited = coarse
            if fine < inherited:
                inherited = fine
            B = q * (inherited + eps * allowance) + 2e-12 * (1.0 + abs(v))
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = _reset_radius(v, B, theta, decided, True)
            spikes[n, d] = s
            if diagnostics:
                bounds[n, d] = B
                post_bounds[n, d] = E
                certified[n, d] = decided
                voltage[n, d] = v
                inherited_coarse[n, d] = coarse
                inherited_fine[n, d] = fine
                nominal_allowance[n, d] = eps * allowance
            if not decided:
                uncertain += 1
            if E > emax[d]:
                emax[d] = E
            if abs(u) > umax[d]:
                umax[d] = abs(u)
            if E > error_incoming[g]:
                error_incoming[g] = E
            bit = 1.0 if s else 0.0
            sl = bit if decided else 0.0
            su = bit if decided else 1.0
            for m in range(M):
                p = 1.0 - decay[m]
                weight = head[d * M + m]
                aggregate[m] += p * weight * bit
                if weight >= 0.0:
                    aggregate_lo[m] += p * weight * sl
                    aggregate_hi[m] += p * weight * su
                else:
                    aggregate_lo[m] += p * weight * su
                    aggregate_hi[m] += p * weight * sl
            incoming_u = recent_u[n % W, d] if n >= W else 0.0
            for r in range(K):
                signed[r, d] = rho[r] * signed[r, d] + incoming_u
            recent_u[n % W, d] = u
        for g in range(groups):
            for r in range(K):
                group_a[r, g] = rho[r] * group_a[r, g] + group_incoming[g]
            # Includes current Epost only AFTER all current guard decisions;
            # the next frame thus sees lags 1..n+1 with the correct rho powers.
            for r in range(L):
                error_history[r, g] = re[r] * error_history[r, g] + error_incoming[g]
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
        post_bounds,
        certified,
        voltage,
        inherited_coarse,
        inherited_fine,
        nominal_allowance,
        uncertain,
    )


def storage(K, L, D=64, M=3, groups=32):
    """Enumerate every nonempty persistent state allocated in _core/setup."""
    states = dict(
        nominal_signed=K * D,
        nominal_recent=W * D,
        nominal_group_history=K * groups,
        nominal_group_incoming=groups,
        nominal_group_tail=groups,
        individual_umax=D,
        individual_emax=D,
        aggregate_readout=3 * M,
        group_index_int64=D,
        error_group_history=L * groups,
        error_group_incoming=groups,
    )
    kernels = dict(recent_kernel=W, nominal_weights_and_poles=2 * K, error_weights_and_poles=2 * L, decay=M)
    state_bytes = 8 * sum(states.values())
    kernel_bytes = 8 * sum(kernels.values())
    extra = 8 * (L * groups + groups + 2 * L)
    return dict(
        state_items=states,
        kernel_items=kernels,
        state_bytes=state_bytes,
        kernel_bytes=kernel_bytes,
        stream_queue_bytes=96,
        numeric_bytes=state_bytes + kernel_bytes + 96,
        extra_numeric_bytes=extra,
    )


def solve(
    currents,
    head,
    bias,
    common,
    *,
    fit,
    error_fit,
    alpha=0.6,
    h=2.0,
    leak=0.05,
    theta=1.0,
    taus=model.TAUS,
    probability_threshold=0.5,
    groups=32,
    capture_diagnostics=False,
    reset_policy="tight",
):
    """Uniform candidate plus a group-shared error bound (Q=11 active modes).

    error_fit must approximate all positive integer lags (recent=0); it is not refitted here.
    inherited_* and nominal_allowance diagnostics are reported before multiplication by q.
    """
    if reset_policy != "tight":
        raise ValueError("Only frozen tight reset is supported")
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    tau = model._taus(taus)
    T, D = x.shape
    M = len(tau)
    if not 0.0 < alpha < 1.0 or not isinstance(groups, (int, np.integer)) or not 1 <= groups <= D:
        raise ValueError("Invalid fractional alpha/group count")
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
    setup_started = time.perf_counter()
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    be = np.ascontiguousarray(error_fit["weights"], np.float64)
    re = np.ascontiguousarray(error_fit["rho"], np.float64)
    eps = float(fit["epsilon"])
    eps_e = float(error_fit["epsilon"])
    for weights, poles in [(b, rho), (be, re)]:
        if (
            weights.ndim != 1
            or not len(weights)
            or poles.shape != weights.shape
            or not np.all(np.isfinite(weights))
            or not np.all(np.isfinite(poles))
            or np.any(weights <= 0.0)
            or np.any((poles < 0.0) | (poles > 1.0))
        ):
            raise ValueError("Invalid positive bank")
    if len(be) != 11:
        raise ValueError("This frozen prototype uses active Q11")
    if not 0.0 <= eps < 1.0 or not 0.0 <= eps_e < 1.0:
        raise ValueError("Invalid residual bound")
    horizon = min(int(fit.get("horizon", model.HORIZON)), int(error_fit.get("horizon", model.HORIZON)))
    if T - 1 > horizon or int(fit.get("recent", W)) != W or int(error_fit.get("recent", -1)) != 0:
        raise ValueError("Bank recent/horizon mismatch")
    for bank in [fit, error_fit]:
        if "alpha" in bank and float(bank["alpha"]) != alpha:
            raise ValueError("Bank alpha mismatch")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    group_index = np.ascontiguousarray(np.arange(D, dtype=np.int64) * groups // D)
    setup_elapsed = time.perf_counter() - setup_started
    started = time.perf_counter()
    values = _core(
        x,
        q,
        eta,
        k,
        b,
        rho,
        eps,
        be,
        re,
        eps_e,
        theta,
        decay,
        hd,
        float(bias),
        cm,
        alpha,
        probability_threshold,
        bool(capture_diagnostics),
        groups,
        group_index,
    )
    elapsed = time.perf_counter() - started
    (
        spikes,
        z,
        lo,
        hi,
        p,
        alarm,
        cert,
        slo,
        shi,
        bpre,
        epost,
        known,
        v,
        coarse,
        fine,
        allowance,
        uncertain,
    ) = values
    ledger = storage(len(b), len(be), D, M, groups)
    indices = np.argwhere(~known.astype(bool)) if capture_diagnostics else np.empty((0, 2), dtype=int)
    first_unknown = indices[0].tolist() if len(indices) else None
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
        elapsed=elapsed,
        setup_elapsed=setup_elapsed,
        epsilon=eps,
        error_epsilon=eps_e,
        active_modes=len(b),
        error_active_modes=len(be),
        groups=groups,
        error_groups=groups,
        shared_group_index=True,
        error_gain=float(q / (1 - eps_e)),
        error_gain_below_one=bool(q / (1 - eps_e) < 1),
        first_unknown=first_unknown,
        stats=dict(uncertain_spikes=int(uncertain)),
        schema=SCHEMA,
        policy="grouped_temporal_error",
        reset_policy="tight",
        horizon=horizon,
        **ledger,
        scope="Positive finite-horizon real-arithmetic inclusion evaluated with float64 cushions; not directed rounding. T-sized diagnostic/output arrays and instrumentation are offline outputs, excluded from the numerical stream-history subbudget.",
    )
    if capture_diagnostics:
        out.update(
            voltage=v,
            error_pre=bpre,
            error_post=epost,
            certified=known.astype(bool),
            inherited_coarse=coarse,
            inherited_group_fine=fine,
            nominal_allowance=allowance,
        )
    return out
