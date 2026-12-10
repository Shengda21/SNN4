"""Binary64 fine and uniform certificates with the additive ('legacy') or sharp ('tight') reset image."""

from __future__ import annotations

import time
import numpy as np
from numba import njit

import ecg_model as model
from ecg_adaptive_history import W, pruned_bank, _sigmoid

SCHEMA = "reset_envelope_v1"


def _validate_reset_policy(reset_policy):
    if reset_policy not in ("legacy", "tight"):
        raise ValueError("reset_policy must be legacy or tight")
    return reset_policy == "tight"


@njit(cache=True)
def _reset_radius(v, B, theta, decided, tight):
    """Radius of the reset image about the candidate reset.

    At a crossing the image closure is [min(v-B,0), max(theta,v+B-theta)]; the left
    limit theta is kept even when v+B equals theta. B already contains the voltage
    cushion, and a small extra allowance covers endpoint arithmetic. The minimum with
    the additive radius keeps that bound valid.
    """
    legacy = B + (0.0 if decided else theta)
    if not tight or decided:
        return legacy
    u = v - theta * (v >= theta)
    lower = min(v - B, 0.0)
    upper = max(theta, v + B - theta)
    radius = max(abs(lower - u), abs(upper - u))
    rounding = 8.0 * np.finfo(np.float64).eps * (1.0 + abs(v) + B + theta + abs(u))
    return min(legacy, radius + rounding)


def soft_reset_radius(vhat, radius, theta=1.0, reset_policy="tight"):
    """Scalar post-reset radius for finite theta > 0 and radius >= 0.

    Compares threshold distances to avoid cancellation for tiny radii. The ECG cores
    keep their own predicate and voltage cushion.
    """
    tight = _validate_reset_policy(reset_policy)
    if not (
        np.isfinite(vhat) and np.isfinite(radius) and np.isfinite(theta) and radius >= 0.0 and theta > 0.0
    ):
        raise ValueError("Require finite center, radius>=0 and theta>0")
    decided = (vhat < theta and radius < theta - vhat) or (vhat >= theta and radius <= vhat - theta)
    return float(_reset_radius(float(vhat), float(radius), float(theta), decided, tight))


def pruned_error_bank(alpha=0.6, rank=11, horizon=model.HORIZON):
    """Certified positive all-lag bank, removing only exact zero weights."""
    original = model.bank(alpha, rank, horizon, 0, True)
    weights = np.asarray(original["weights"], np.float64)
    keep = weights != 0.0
    if np.any(weights[keep] < 0.0):
        raise ValueError("Error envelope requires nonnegative SOE weights")
    return dict(
        weights=np.ascontiguousarray(weights[keep]),
        rho=np.ascontiguousarray(np.asarray(original["rho"], np.float64)[keep]),
        epsilon=float(original["epsilon"]),
        rank=rank,
        active_modes=int(keep.sum()),
        horizon=horizon,
        recent=0,
    )


@njit(cache=True)
def _core_asymmetric(
    x,
    q,
    eta,
    k,
    b,
    rho,
    eps_k,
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
    adaptive,
    diagnostics,
    tight,
):
    T, D = x.shape
    K = len(b)
    L = len(be)
    M = len(decay)
    signed = np.zeros((K, D))
    magnitude = np.zeros((K, D))
    error = np.zeros((L, D))
    recent_u = np.zeros((W, D))
    emax = np.zeros(D)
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
    uncertain = 0
    fine_queries = 0
    for n in range(T):
        an = (n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha)
        mass = 1.0 - an
        for m in range(M):
            aggregate[m] *= decay[m]
            aggregate_lo[m] *= decay[m]
            aggregate_hi[m] *= decay[m]
        for d in range(D):
            tail_u = 0.0
            tail_a = 0.0
            near_u = 0.0
            for r in range(K):
                tail_u += b[r] * signed[r, d]
                tail_a += b[r] * magnitude[r, d]
            for l in range(min(n, W)):
                near_u += k[l] * recent_u[(n - l - 1) % W, d]
            v = q * (near_u + tail_u) + eta * x[n, d]
            cushion = 2e-12 * (1.0 + abs(v))
            delta = q * eps_k * tail_a / (1.0 - eps_k)
            coarse = q * mass * emax[d] + delta + cushion
            B = coarse
            coarse_unknown = (v + coarse >= theta) and (v - coarse < theta)
            if not adaptive or coarse_unknown:
                tail_e = 0.0
                for r in range(L):
                    tail_e += be[r] * error[r, d]
                fine = q * tail_e / (1.0 - eps_e) + delta + cushion
                if fine < B:
                    B = fine
                fine_queries += 1
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = _reset_radius(v, B, theta, decided, tight)
            if E > emax[d]:
                emax[d] = E
            spikes[n, d] = s
            if diagnostics:
                bounds[n, d] = B
                post_bounds[n, d] = E
                certified[n, d] = decided
            if not decided:
                uncertain += 1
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
            incoming = recent_u[n % W, d] if n >= W else 0.0
            for r in range(K):
                signed[r, d] = rho[r] * signed[r, d] + incoming
                magnitude[r, d] = rho[r] * magnitude[r, d] + abs(incoming)
            for r in range(L):
                error[r, d] = re[r] * error[r, d] + E
            recent_u[n % W, d] = u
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
        fine_queries,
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
    fit=None,
    error_fit=None,
    error_rank=18,
    probability_threshold=0.5,
    capture_diagnostics=False,
    policy="full_fine",
    reset_policy="tight",
):
    """Run one record with accurate nominal modes and low-rank error modes."""
    tight = _validate_reset_policy(reset_policy)
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    if not 0.0 < alpha < 1.0:
        raise ValueError("The certified fractional solver requires 0<alpha<1")
    tau = model._taus(taus)
    D = x.shape[1]
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if hd.shape != (D * len(tau),) or cm.shape != (len(x),):
        raise ValueError("Readout shape mismatch")
    if not np.isfinite(bias) or not np.all(np.isfinite(hd)) or not np.all(np.isfinite(cm)):
        raise ValueError("Readout must be finite")
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError("Invalid alarm probability threshold")
    if policy not in ("full_fine", "adaptive"):
        raise ValueError("policy must be full_fine or adaptive")
    start = time.perf_counter()
    if fit is None:
        fit = pruned_bank(alpha)
    if error_fit is None:
        error_fit = pruned_error_bank(alpha, error_rank, int(fit.get("horizon", model.HORIZON)))
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    eps_k = float(fit["epsilon"])
    be = np.ascontiguousarray(error_fit["weights"], np.float64)
    re = np.ascontiguousarray(error_fit["rho"], np.float64)
    eps_e = float(error_fit["epsilon"])
    if (
        b.ndim != 1
        or rho.shape != b.shape
        or not len(b)
        or be.ndim != 1
        or re.shape != be.shape
        or not len(be)
        or np.any(b <= 0.0)
        or np.any(be <= 0.0)
        or np.any((rho < 0.0) | (rho > 1.0))
        or np.any((re < 0.0) | (re > 1.0))
        or not 0.0 <= eps_k < 1.0
        or not 0.0 <= eps_e < 1.0
    ):
        raise ValueError("Invalid certified banks")
    if (
        len(x) > int(fit.get("horizon", model.HORIZON)) + 1
        or len(x) > int(error_fit.get("horizon", model.HORIZON)) + 1
        or int(fit.get("recent", W)) != W
        or int(error_fit.get("recent", 0)) != 0
    ):
        raise ValueError("Bank horizon/recent mismatch")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    setup_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    values = _core_asymmetric(
        x,
        q,
        eta,
        k,
        b,
        rho,
        eps_k,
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
        policy == "adaptive",
        bool(capture_diagnostics),
        tight,
    )
    elapsed = time.perf_counter() - start
    (
        spikes,
        logit,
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
        fine_queries,
    ) = values
    K = len(b)
    L = len(be)
    M = len(tau)
    state_bytes = 8 * ((2 * K + L + W + 1) * D + 3 * M)
    kernel_bytes = k.nbytes + b.nbytes + rho.nbytes + be.nbytes + re.nbytes + decay.nbytes
    out = dict(
        spikes=spikes,
        logit=logit,
        logit_lower=lower,
        logit_upper=upper,
        probability=probability,
        alarm=alarm.astype(bool),
        alarm_certified=alarm_cert.astype(bool),
        alarm_score_lower=alarm_lower,
        alarm_score_upper=alarm_upper,
        elapsed=elapsed,
        setup_elapsed=setup_elapsed,
        state_bytes=int(state_bytes),
        kernel_bytes=int(kernel_bytes),
        epsilon=eps_k,
        error_epsilon=eps_e,
        active_modes=K,
        error_active_modes=L,
        policy=policy,
        error_gain=float(q / (1.0 - eps_e)),
        error_gain_below_one=bool(q / (1.0 - eps_e) < 1.0),
        reset_policy=reset_policy,
        schema=SCHEMA,
        stats=dict(uncertain_spikes=int(uncertain), fine_queries=int(fine_queries)),
        scope="Real-arithmetic bounds evaluated in float64 with numerical cushion; not directed-rounding intervals.",
    )
    if capture_diagnostics:
        out["error_pre"] = bounds
        out["error_post"] = post_bounds
        out["certified"] = certified.astype(bool)
    return out


@njit(cache=True)
def _core_baseline(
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
):
    """Aggregate-readout uniform (mode 1) or full three-trace (mode 3)."""
    T, D = x.shape
    K = len(b)
    M = len(decay)
    signed = np.zeros((K, D))
    group_a = np.zeros((K, groups))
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
    uncertain = 0
    aw = (W + 1.0) ** (1.0 - alpha) - W ** (1.0 - alpha)
    for n in range(T):
        an = (n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha)
        mass = 1.0 - an
        tailmass = max(0.0, aw - an) if n > W else 0.0
        if groups:
            for g in range(groups):
                group_incoming[g] = 0.0
                group_tail[g] = 0.0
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
                    group_a[r, g] = rho[r] * group_a[r, g] + group_incoming[g]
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
    )


def _fused_baseline(
    currents,
    head,
    bias,
    common,
    alpha,
    h,
    leak,
    theta,
    taus,
    fit,
    probability_threshold,
    capture_diagnostics,
    mode,
    groups,
    reset_policy,
):
    tight = _validate_reset_policy(reset_policy)
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    if not 0.0 < alpha < 1.0:
        raise ValueError("The certified fractional solver requires 0<alpha<1")
    tau = model._taus(taus)
    D = x.shape[1]
    if not isinstance(groups, (int, np.integer)) or groups < 0 or groups > D:
        raise ValueError("groups must be an integer in [0,D]")
    groups = int(groups)
    if mode == 3 and groups:
        raise ValueError("Three-trace baseline does not use grouped magnitude")
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if hd.shape != (D * len(tau),) or cm.shape != (len(x),):
        raise ValueError("Readout shape mismatch")
    if not np.isfinite(bias) or not np.all(np.isfinite(hd)) or not np.all(np.isfinite(cm)):
        raise ValueError("Readout must be finite")
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError("Invalid alarm probability threshold")
    start = time.perf_counter()
    if fit is None:
        fit = pruned_bank(alpha)
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    eps = float(fit["epsilon"])
    if (
        b.ndim != 1
        or rho.shape != b.shape
        or not len(b)
        or np.any(b <= 0.0)
        or np.any((rho < 0.0) | (rho > 1.0))
        or not 0.0 <= eps < 1.0
    ):
        raise ValueError("Invalid certified bank")
    if len(x) > int(fit.get("horizon", model.HORIZON)) + 1 or int(fit.get("recent", W)) != W:
        raise ValueError("Bank horizon/recent mismatch")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    group_index = (
        np.ascontiguousarray(np.arange(D, dtype=np.int64) * groups // D) if groups else np.zeros(0, np.int64)
    )
    setup_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    values = _core_baseline(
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
        mode,
        bool(capture_diagnostics),
        groups,
        group_index,
        tight,
    )
    elapsed = time.perf_counter() - start
    (
        spikes,
        logit,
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
    ) = values
    K = len(b)
    M = len(tau)
    state_bytes = 8 * (((K + W) * D + 2 * D + 3 * M) if mode == 1 else (3 * K + 2 * W) * D + 3 * M)
    if groups:
        state_bytes += 8 * (K * groups + 2 * groups + D)
    kernel_bytes = k.nbytes + b.nbytes + rho.nbytes + decay.nbytes
    out = dict(
        spikes=spikes,
        logit=logit,
        logit_lower=lower,
        logit_upper=upper,
        probability=probability,
        alarm=alarm.astype(bool),
        alarm_certified=alarm_cert.astype(bool),
        alarm_score_lower=alarm_lower,
        alarm_score_upper=alarm_upper,
        elapsed=elapsed,
        setup_elapsed=setup_elapsed,
        state_bytes=int(state_bytes),
        kernel_bytes=int(kernel_bytes),
        epsilon=eps,
        active_modes=K,
        reset_policy=reset_policy,
        schema=SCHEMA,
        policy="uniform" if mode == 1 else "full_three",
        groups=groups,
        stats=dict(uncertain_spikes=int(uncertain)),
        scope="Real-arithmetic bounds evaluated in float64 with numerical cushion; not directed-rounding intervals.",
    )
    if capture_diagnostics:
        out["error_pre"] = bounds
        out["error_post"] = post_bounds
        out["certified"] = certified.astype(bool)
    return out


def fused_uniform(
    currents,
    head,
    bias,
    common,
    alpha=0.6,
    h=2.0,
    leak=0.05,
    theta=1.0,
    taus=model.TAUS,
    fit=None,
    probability_threshold=0.5,
    capture_diagnostics=False,
    groups=0,
    reset_policy="tight",
):
    """Global-maxima certificate with the same aggregate readout."""
    return _fused_baseline(
        currents,
        head,
        bias,
        common,
        alpha,
        h,
        leak,
        theta,
        taus,
        fit,
        probability_threshold,
        capture_diagnostics,
        1,
        groups,
        reset_policy,
    )


def fused_three(
    currents,
    head,
    bias,
    common,
    alpha=0.6,
    h=2.0,
    leak=0.05,
    theta=1.0,
    taus=model.TAUS,
    fit=None,
    probability_threshold=0.5,
    capture_diagnostics=False,
    reset_policy="tight",
):
    """Full signed/absolute/error history with the same aggregate readout."""
    return _fused_baseline(
        currents,
        head,
        bias,
        common,
        alpha,
        h,
        leak,
        theta,
        taus,
        fit,
        probability_threshold,
        capture_diagnostics,
        3,
        0,
        reset_policy,
    )
