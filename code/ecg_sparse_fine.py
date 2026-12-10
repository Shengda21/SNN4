"""Uniform certificate with fine error histories for a selected subset of neurons."""

from __future__ import annotations
import time
import numpy as np
from numba import njit
import ecg_model as model
from ecg_adaptive_history import W, pruned_bank, _sigmoid
from ecg_reset_envelope import _reset_radius, _validate_reset_policy

SCHEMA = "ecg_sparse_fine_v1"


@njit(cache=True)
def _core(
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
    be,
    re,
    eps_e,
    selected_ids,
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
    fine_error = np.zeros((len(be), len(selected_ids)))
    voltage = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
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
        slot_pointer = 0
        for d in range(D):
            slot = -1
            if slot_pointer < len(selected_ids) and selected_ids[slot_pointer] == d:
                slot = slot_pointer
                slot_pointer += 1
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
            allowance = tailmass * umax[d]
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
            if slot >= 0:
                inherited = 0.0
                for r in range(len(be)):
                    inherited += be[r] * fine_error[r, slot]
                fine = q * inherited / (1.0 - eps_e) + q * eps * allowance
                fine += 2e-12 * (1.0 + abs(v))
                if fine < B:
                    B = fine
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
            if slot >= 0:
                for r in range(len(be)):
                    fine_error[r, slot] = re[r] * fine_error[r, slot] + E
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
        voltage,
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
    selected_ids=(),
    groups=32,
    probability_threshold=0.5,
    capture_diagnostics=False,
    reset_policy="tight",
):
    """Uniform candidate and forcing; fine error histories on the sorted selected ids.

    Extra persistent bytes: 8*Q*S (error state) + 16*Q (bank) + 8*S (int64 ids).
    S=0 needs no error bank and reproduces the uniform path exactly; S=D gives the
    full fine certificate at its full cost.
    """
    tight = _validate_reset_policy(reset_policy)
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    tau = model._taus(taus)
    D = x.shape[1]
    if not 0.0 < alpha < 1.0:
        raise ValueError("Require 0<alpha<1")
    if not isinstance(groups, (int, np.integer)) or not 0 <= groups <= D:
        raise ValueError("groups must be an integer in [0,D]")
    groups = int(groups)
    raw_ids = np.asarray(selected_ids)
    if raw_ids.ndim != 1 or (raw_ids.size and not np.issubdtype(raw_ids.dtype, np.integer)):
        raise ValueError("selected_ids must be a sorted integer vector")
    ids = np.ascontiguousarray(raw_ids, np.int64)
    if np.any(ids < 0) or np.any(ids >= D) or np.any(np.diff(ids) <= 0):
        raise ValueError("selected_ids must be sorted, unique and within [0,D)")
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if hd.shape != (D * len(tau),) or cm.shape != (len(x),):
        raise ValueError("Readout shape mismatch")
    if not np.isfinite(bias) or not np.all(np.isfinite(hd)) or not np.all(np.isfinite(cm)):
        raise ValueError("Readout must be finite")
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError("Invalid alarm probability threshold")
    start = time.perf_counter()
    fit = pruned_bank(alpha) if fit is None else fit
    b, rho, eps = _bank(fit, W, len(x), alpha)
    if len(ids):
        if error_fit is None:
            raise ValueError("Selected histories require error_fit")
        be, re, eps_e = _bank(error_fit, 0, len(x), alpha)
    else:
        be = np.zeros(0)
        re = np.zeros(0)
        eps_e = 0.0
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    group_index = (
        np.ascontiguousarray(np.arange(D, dtype=np.int64) * groups // D) if groups else np.zeros(0, np.int64)
    )
    setup_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    values = _core(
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
        tight,
        be,
        re,
        eps_e,
        ids,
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
        voltage,
    ) = values
    K, Q, S, M = len(b), len(be), len(ids), len(tau)
    base_state_bytes = 8 * ((K + W) * D + 2 * D + 3 * M)
    if groups:
        base_state_bytes += 8 * (K * groups + 2 * groups + D)
    state_bytes = base_state_bytes + 8 * Q * S + ids.nbytes
    base_kernel_bytes = k.nbytes + b.nbytes + rho.nbytes + decay.nbytes
    kernel_bytes = base_kernel_bytes + be.nbytes + re.nbytes
    extra = 8 * Q * S + ids.nbytes + be.nbytes + re.nbytes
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
        stream_queue_bytes=96,
        numeric_bytes=int(state_bytes + kernel_bytes + 96),
        base_numeric_bytes=int(base_state_bytes + base_kernel_bytes + 96),
        extra_numeric_bytes=int(extra),
        epsilon=eps,
        error_epsilon=eps_e,
        active_modes=K,
        error_active_modes=Q,
        slots=S,
        selected_ids=ids.copy(),
        groups=groups,
        reset_policy=reset_policy,
        schema=SCHEMA,
        policy="sparse_fine",
        stats=dict(uncertain_spikes=int(uncertain), fine_updates=len(x) * S),
        scope="Frozen uniform candidate/forcing with sparse all-lag inherited-error bounds; float64 cushion, not directed rounding. Shared model and batched offline outputs excluded from numerical ledger.",
    )
    if capture_diagnostics:
        out.update(
            error_pre=bounds, error_post=post_bounds, certified=certified.astype(bool), voltage=voltage
        )
    return out


def _bank(fit, recent, length, alpha):
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    eps = float(fit["epsilon"])
    if (
        b.ndim != 1
        or rho.shape != b.shape
        or not len(b)
        or not np.all(np.isfinite(b))
        or not np.all(np.isfinite(rho))
        or np.any(b <= 0.0)
        or np.any((rho < 0.0) | (rho > 1.0))
        or not 0.0 <= eps < 1.0
    ):
        raise ValueError("Invalid positive certified bank")
    if length > int(fit.get("horizon", model.HORIZON)) + 1 or int(fit.get("recent", recent)) != recent:
        raise ValueError("Bank horizon/recent mismatch")
    if "alpha" in fit and abs(float(fit["alpha"]) - alpha) > 1e-14:
        raise ValueError("Bank alpha mismatch")
    return b, rho, eps


run = solve
