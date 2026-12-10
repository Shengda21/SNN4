"""Fine and uniform certificate cores with a fixed nominal bank, and bank helpers shared by the other certificate modules."""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import ecg_model as model

W = 8
SCHEMA = "ecg_adaptive_history_impl_v2"


def pruned_bank(alpha=0.6, rank=64, horizon=model.HORIZON):
    """Canonical certified bank with exactly zero weights removed."""
    original = model.bank(alpha, rank, horizon, W, True)
    weights = np.asarray(original["weights"], np.float64)
    keep = weights != 0.0
    if np.any(weights[keep] < 0.0):
        raise ValueError("Certified envelope requires nonnegative SOE weights")
    return dict(
        weights=np.ascontiguousarray(weights[keep]),
        rho=np.ascontiguousarray(np.asarray(original["rho"], np.float64)[keep]),
        epsilon=float(original["epsilon"]),
        rank=rank,
        active_modes=int(keep.sum()),
        horizon=horizon,
        recent=W,
    )


@njit(cache=True)
def _sigmoid(v):
    if v >= 0.0:
        t = np.exp(-v)
        return 1.0 / (1.0 + t)
    t = np.exp(v)
    return t / (1.0 + t)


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
    slots,
    mode,
    static_order,
    dwell,
    hysteresis,
    threshold,
    diagnostics,
):
    T, D = x.shape
    K = len(b)
    M = len(decay)
    trace = np.zeros((K, D))
    recent_u = np.zeros((W, D))
    recent_e = np.zeros((W, D)) if mode != 0 else np.zeros((0, 0))
    umax = np.zeros(D)
    emax = np.zeros(D)
    old_emax = np.zeros(D) if mode == 3 else np.zeros(0)
    fine_f = np.zeros((K, slots))
    owner = np.full(slots, -1, np.int64)
    slot_of = np.full(D, -1, np.int64) if mode != 0 else np.zeros(0, np.int64)
    last_change = np.full(D, -dwell, np.int64) if mode == 3 else np.zeros(0, np.int64)
    phi = np.zeros((D, M))
    lo = np.zeros((D, M))
    hi = np.zeros((D, M))
    spikes = np.zeros((T, D), np.uint8)
    logits = np.zeros(T)
    lower = np.zeros(T)
    upper = np.zeros(T)
    prob = np.zeros(T)
    alarm = np.zeros(T, np.uint8)
    alarm_cert = np.zeros(T, np.uint8)
    alarm_lower = np.zeros(T)
    alarm_upper = np.zeros(T)
    bounds = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    certified = np.zeros((T, D), np.uint8) if diagnostics else np.zeros((0, 0), np.uint8)
    priority = np.zeros(D) if mode == 3 else np.zeros(0)
    cached_v = np.zeros(D) if mode == 3 else np.zeros(0)
    cached_coarse = np.zeros(D) if mode == 3 else np.zeros(0)
    promotions = 0
    demotions = 0
    fine_updates = 0
    uncertain = 0
    occupancy_sum = 0
    peak_occupancy = 0
    occupancy = 0
    if mode == 1 or mode == 2:
        for j in range(slots):
            d = j if mode == 1 else static_order[j]
            owner[j] = d
            slot_of[d] = j
            occupancy += 1
    aw = (W + 1.0) ** (1.0 - alpha) - W ** (1.0 - alpha)
    for n in range(T):
        an = (n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha)
        mass = 1.0 - an
        tailmass = max(0.0, aw - an) if n > W else 0.0
        if mode == 3:
            # Read only the pre-frame state; no reset, error or interval state is
            # committed until the slot decision and fine evaluation finish.
            for d in range(D):
                tail_u = 0.0
                near_u = 0.0
                for r in range(K):
                    tail_u += b[r] * trace[r, d]
                for l in range(min(n, W)):
                    near_u += k[l] * recent_u[(n - l - 1) % W, d]
                v = q * (tail_u + near_u) + eta * x[n, d]
                coarse = q * (mass * emax[d] + eps * tailmass * umax[d])
                coarse += 2e-12 * (1.0 + abs(v))
                cbad = (v + coarse >= theta) and (v - coarse < theta)
                cached_v[d] = v
                cached_coarse[d] = coarse
                pscore = 0.0
                for m in range(M):
                    a = decay[m]
                    w = head[d * M + m]
                    pscore += abs(w) * (a * (hi[d, m] - lo[d, m]) + ((1.0 - a) if cbad else 0.0))
                priority[d] = pscore
            if slots:
                for j in range(slots):
                    if owner[j] >= 0:
                        continue
                    best = -1
                    best_p = 0.0
                    for d in range(D):
                        if slot_of[d] < 0 and priority[d] > best_p:
                            best = d
                            best_p = priority[d]
                    if best < 0:
                        break
                    owner[j] = best
                    slot_of[best] = j
                    last_change[best] = n
                    promotions += 1
                    occupancy += 1
                    count = max(n - W, 0)
                    for r in range(K):
                        seed = (1.0 - rho[r] ** count) / (1.0 - rho[r]) if rho[r] < 1.0 else count
                        fine_f[r, j] = old_emax[best] * seed
                if occupancy == slots:
                    best = -1
                    best_p = 0.0
                    for d in range(D):
                        if slot_of[d] < 0 and priority[d] > best_p:
                            best = d
                            best_p = priority[d]
                    worst_slot = -1
                    worst_p = np.inf
                    for j in range(slots):
                        d = owner[j]
                        if n - last_change[d] >= dwell and priority[d] < worst_p:
                            worst_slot = j
                            worst_p = priority[d]
                    if best >= 0 and worst_slot >= 0 and best_p > hysteresis * worst_p:
                        old = owner[worst_slot]
                        slot_of[old] = -1
                        last_change[old] = n
                        demotions += 1
                        owner[worst_slot] = best
                        slot_of[best] = worst_slot
                        last_change[best] = n
                        promotions += 1
                        count = max(n - W, 0)
                        for r in range(K):
                            seed = (1.0 - rho[r] ** count) / (1.0 - rho[r]) if rho[r] < 1.0 else count
                            fine_f[r, worst_slot] = old_emax[best] * seed
        z = bias + common[n]
        zl = z
        zh = z
        for d in range(D):
            tail_u = 0.0
            tail_f = 0.0
            j = slot_of[d] if mode != 0 else -1
            for r in range(K):
                if mode != 3:
                    tail_u += b[r] * trace[r, d]
                if j >= 0:
                    tail_f += b[r] * fine_f[r, j]
            near_u = 0.0
            near_e = 0.0
            for l in range(min(n, W)):
                idx = (n - l - 1) % W
                if mode != 3:
                    near_u += k[l] * recent_u[idx, d]
                if j >= 0:
                    near_e += k[l] * recent_e[idx, d]
            if mode == 3:
                v = cached_v[d]
                coarse = cached_coarse[d]
            else:
                v = q * (tail_u + near_u) + eta * x[n, d]
                coarse = q * (mass * emax[d] + eps * tailmass * umax[d])
                coarse += 2e-12 * (1.0 + abs(v))
            cushion = 2e-12 * (1.0 + abs(v))
            B = coarse
            if j >= 0:
                fine = q * (near_e + tail_f / (1.0 - eps) + eps * tailmass * umax[d]) + cushion
                if fine < B:
                    B = fine
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = B + (0.0 if decided else theta)
            spikes[n, d] = s
            if diagnostics:
                bounds[n, d] = B
                certified[n, d] = decided
            if not decided:
                uncertain += 1
            if E > emax[d]:
                emax[d] = E
            au = abs(u)
            if au > umax[d]:
                umax[d] = au
            bit = 1.0 if s else 0.0
            sl = bit if decided else 0.0
            su = bit if decided else 1.0
            for m in range(M):
                a = decay[m]
                p = 1.0 - a
                phi[d, m] = a * phi[d, m] + p * bit
                lo[d, m] = a * lo[d, m] + p * sl
                hi[d, m] = a * hi[d, m] + p * su
                w = head[d * M + m]
                z += w * phi[d, m]
                if w >= 0.0:
                    zl += w * lo[d, m]
                    zh += w * hi[d, m]
                else:
                    zl += w * hi[d, m]
                    zh += w * lo[d, m]
            incoming_u = recent_u[n % W, d] if n >= W else 0.0
            incoming_e = recent_e[n % W, d] if mode != 0 and n >= W else 0.0
            if mode == 3 and incoming_e > old_emax[d]:
                old_emax[d] = incoming_e
            for r in range(K):
                trace[r, d] = rho[r] * trace[r, d] + incoming_u
                if j >= 0:
                    fine_f[r, j] = rho[r] * fine_f[r, j] + incoming_e
            if j >= 0:
                fine_updates += 1
            recent_u[n % W, d] = u
            if mode != 0:
                recent_e[n % W, d] = E
        logits[n] = z
        lower[n] = zl
        upper[n] = zh
        prob[n] = _sigmoid(z)
        score_l = 0.0
        score_u = 0.0
        score = 0.0
        for l in range(min(n + 1, 3)):
            idx = n - l
            score_l += _sigmoid(lower[idx])
            score_u += _sigmoid(upper[idx])
            score += prob[idx]
        divisor = min(n + 1, 3)
        score_l /= divisor
        score_u /= divisor
        score /= divisor
        alarm_lower[n] = score_l
        alarm_upper[n] = score_u
        alarm[n] = score >= threshold
        alarm_cert[n] = (score_l >= threshold) or (score_u < threshold)
        occupancy_sum += occupancy
        if occupancy > peak_occupancy:
            peak_occupancy = occupancy
    stats = np.array(
        (promotions, demotions, fine_updates, uncertain, occupancy_sum, peak_occupancy), np.int64
    )
    return (
        spikes,
        logits,
        lower,
        upper,
        prob,
        alarm,
        alarm_cert,
        alarm_lower,
        alarm_upper,
        bounds,
        certified,
        stats,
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
    slots=16,
    policy="reactive",
    dwell=128,
    hysteresis=1.5,
    probability_threshold=0.5,
    capture_diagnostics=False,
):
    """Stream one record with fixed nominal SOE and bounded fine-history slots.

    ``policy`` is uniform, full_fine, static, or reactive. A static allocation
    picks the largest absolute readout impact, sum_m abs(head[d,m]).
    """
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    if not 0.0 < alpha < 1.0:
        raise ValueError("The certified fractional solver requires 0<alpha<1")
    taus = model._taus(taus)
    D = x.shape[1]
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if hd.shape != (D * len(taus),) or cm.shape != (len(x),):
        raise ValueError("Readout shape mismatch")
    if not np.isfinite(bias) or not np.all(np.isfinite(hd)) or not np.all(np.isfinite(cm)):
        raise ValueError("Readout must be finite")
    if policy not in ("uniform", "full_fine", "static", "reactive"):
        raise ValueError("Unknown allocation policy")
    if not isinstance(slots, (int, np.integer)) or slots < 0 or slots > D:
        raise ValueError("slots must be an integer in [0,D]")
    if policy == "uniform":
        slots = 0
    if policy == "full_fine":
        slots = D
    if dwell != 128 or hysteresis != 1.5:
        raise ValueError("Controller uses fixed dwell=128 and hysteresis=1.5")
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError("Invalid alarm probability threshold")
    t = time.perf_counter()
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
        raise ValueError("Invalid pruned certified bank")
    if len(x) > int(fit.get("horizon", model.HORIZON)) + 1 or int(fit.get("recent", W)) != W:
        raise ValueError("Bank horizon/recent mismatch")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / taus))
    mode = {"uniform": 0, "full_fine": 1, "static": 2, "reactive": 3}[policy]
    static_order = (
        np.argsort(-np.abs(hd.reshape(D, len(taus))).sum(axis=1)).astype(np.int64)
        if mode == 2
        else np.zeros(0, np.int64)
    )
    setup_elapsed = time.perf_counter() - t
    t = time.perf_counter()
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
        slots,
        mode,
        static_order,
        dwell,
        hysteresis,
        probability_threshold,
        bool(capture_diagnostics),
    )
    elapsed = time.perf_counter() - t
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
        counts,
    ) = values
    T = len(x)
    K = len(b)
    M = len(decay)
    # Persistent state per policy, excluding currents, readout and returned arrays.
    state_bytes = 8 * (K * D + W * D + 2 * D + 3 * D * M)
    if mode != 0:
        state_bytes += 8 * (W * D + K * slots + slots + D)
    if mode == 2:
        state_bytes += 8 * D
    if mode == 3:
        state_bytes += 8 * (5 * D)
    kernel_bytes = k.nbytes + b.nbytes + rho.nbytes + decay.nbytes
    stats = dict(
        promotions=int(counts[0]),
        demotions=int(counts[1]),
        fine_updates=int(counts[2]),
        uncertain_spikes=int(counts[3]),
        slot_occupancy_mean=float(counts[4] / T) if T else 0.0,
        slot_occupancy_peak=int(counts[5]),
        slots=slots,
    )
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
        policy=policy,
        stats=stats,
        schema=SCHEMA,
        scope="Real-arithmetic bounds evaluated in float64 with numerical cushion; not directed-rounding intervals.",
    )
    if capture_diagnostics:
        out["error_pre"] = bounds
        out["certified"] = certified.astype(bool)
    return out


@njit(cache=True)
def _core_three(x, q, eta, k, b, rho, eps, theta, decay, head, bias, common, threshold):
    """Fused full three-trace reference with no retained T-by-D diagnostics."""
    T, D = x.shape
    K = len(b)
    M = len(decay)
    trace = np.zeros((3, K, D))
    recent = np.zeros((3, W, D))
    phi = np.zeros((D, M))
    lo = np.zeros((D, M))
    hi = np.zeros((D, M))
    spikes = np.zeros((T, D), np.uint8)
    logits = np.zeros(T)
    lower = np.zeros(T)
    upper = np.zeros(T)
    probability = np.zeros(T)
    alarm = np.zeros(T, np.uint8)
    alarm_cert = np.zeros(T, np.uint8)
    alarm_lower = np.zeros(T)
    alarm_upper = np.zeros(T)
    uncertain = 0
    for n in range(T):
        z = bias + common[n]
        zl = z
        zh = z
        for d in range(D):
            tail_u = 0.0
            tail_a = 0.0
            tail_e = 0.0
            near_u = 0.0
            near_e = 0.0
            for r in range(K):
                tail_u += b[r] * trace[0, r, d]
                tail_a += b[r] * trace[1, r, d]
                tail_e += b[r] * trace[2, r, d]
            for l in range(min(n, W)):
                idx = (n - l - 1) % W
                near_u += k[l] * recent[0, idx, d]
                near_e += k[l] * recent[2, idx, d]
            v = q * (near_u + tail_u) + eta * x[n, d]
            B = q * (near_e + (tail_e + eps * tail_a) / (1.0 - eps))
            B += 2e-12 * (1.0 + abs(v))
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            E = B + (0.0 if decided else theta)
            if not decided:
                uncertain += 1
            spikes[n, d] = s
            bit = 1.0 if s else 0.0
            sl = bit if decided else 0.0
            su = bit if decided else 1.0
            for m in range(M):
                a = decay[m]
                p = 1.0 - a
                phi[d, m] = a * phi[d, m] + p * bit
                lo[d, m] = a * lo[d, m] + p * sl
                hi[d, m] = a * hi[d, m] + p * su
                w = head[d * M + m]
                z += w * phi[d, m]
                if w >= 0.0:
                    zl += w * lo[d, m]
                    zh += w * hi[d, m]
                else:
                    zl += w * hi[d, m]
                    zh += w * lo[d, m]
            incoming_u = recent[0, n % W, d] if n >= W else 0.0
            incoming_a = recent[1, n % W, d] if n >= W else 0.0
            incoming_e = recent[2, n % W, d] if n >= W else 0.0
            for r in range(K):
                trace[0, r, d] = rho[r] * trace[0, r, d] + incoming_u
                trace[1, r, d] = rho[r] * trace[1, r, d] + incoming_a
                trace[2, r, d] = rho[r] * trace[2, r, d] + incoming_e
            recent[0, n % W, d] = u
            recent[1, n % W, d] = abs(u)
            recent[2, n % W, d] = E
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
    return (spikes, logits, lower, upper, probability, alarm, alarm_cert, alarm_lower, alarm_upper, uncertain)


def fused_pruned_three_trace(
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
):
    """Run the full three-trace certificate with a fixed pruned bank.

    State accounting excludes returned outputs, readout parameters and the three
    probability queues (96 bytes, added by the caller).
    """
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
    setup_start = time.perf_counter()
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
        raise ValueError("Invalid pruned certified bank")
    if len(x) > int(fit.get("horizon", model.HORIZON)) + 1 or int(fit.get("recent", W)) != W:
        raise ValueError("Bank horizon/recent mismatch")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    setup_elapsed = time.perf_counter() - setup_start
    start = time.perf_counter()
    values = _core_three(x, q, eta, k, b, rho, eps, theta, decay, hd, float(bias), cm, probability_threshold)
    elapsed = time.perf_counter() - start
    (spikes, logit, lower, upper, probability, alarm, alarm_cert, alarm_lower, alarm_upper, uncertain) = (
        values
    )
    state_bytes = 8 * (3 * (len(b) + W) * D + 3 * D * len(tau))
    kernel_bytes = k.nbytes + b.nbytes + rho.nbytes + decay.nbytes
    return dict(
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
        active_modes=len(b),
        policy="fused_pruned_three_trace",
        stats=dict(uncertain_spikes=int(uncertain)),
        scope="Real-arithmetic bounds evaluated in float64 with numerical cushion; not directed-rounding intervals.",
    )
