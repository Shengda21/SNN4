"""Corrected fine certificate: nonnegative histories stored in binary32 and read with the corrected query.

Signed candidate states, the recent ring, banks and readout stay in binary64.
Requires IEEE round-to-nearest with gradual underflow.
"""

from __future__ import annotations
import time
import numpy as np
from numba import njit
import ecg_model as model
from ecg_adaptive_history import W, _sigmoid
from ecg_reset_envelope import _reset_radius

SCHEMA = "inflated_positive_bound_v1"


# IEEE round-to-nearest unit roundoffs; gradual underflow is required.
U32 = 2.0**-24
U64 = 2.0**-53
U_EFFECTIVE = U32 + 2.0 * U64
TINY32 = 2.0**-149
TINY64 = np.nextafter(0.0, 1.0)


@njit(cache=True)
def _inflation_factor(n, m):
    """Directed scalar factor, once per frame; no per-history nextafter."""
    loss = np.nextafter(n * U_EFFECTIVE, np.inf)
    loss = np.nextafter(loss + m * U64, np.inf)
    den = np.nextafter(1.0 - loss, -np.inf)
    if den <= 0.0:
        raise ValueError("Inflation denominator is not positive")
    return np.nextafter(1.0 / den, np.inf)


@njit(cache=True)
def _nearest_update32(coefficient, state, incoming):
    product = coefficient * np.float64(state)
    value = product + incoming
    if not np.isfinite(value) or value < 0.0 or value > np.finfo(np.float32).max:
        raise OverflowError("Positive bound history overflows finite float32")
    return np.float32(value)


def _up(value):
    return float(np.nextafter(float(value), np.inf))


def inflation_constants(weights, error_weights, horizon):
    """Outward-rounded offsets for all query counts <= H+1.

    Each stored history is bounded by a^-n*(stored+n*2^-149). F also covers the
    binary64 positive dot product and the final query rounding; the offsets keep
    the binary32 and binary64 subnormal terms.
    """
    N = int(horizon) + 1
    m = 2 * max(len(weights), len(error_weights)) + 4
    FN = float(_inflation_factor(N, m))
    if not np.isfinite(FN):
        raise ValueError("Invalid inflation factor")
    offsets = []
    sums = []
    for bank in (weights, error_weights):
        Wsum = 0.0
        for w in bank:
            Wsum = _up(Wsum + float(w))
        # N*TINY32 is an exact dyadic for the supported finite horizon.
        additive = _up(_up((N * TINY32) * Wsum) + _up((m + 2) * TINY64))
        offset = _up(_up(FN * additive) / (1.0 - U64))
        if not np.isfinite(offset):
            raise OverflowError("Inflation offset overflow")
        sums.append(Wsum)
        offsets.append(offset)
    return dict(
        horizon=int(horizon),
        N=N,
        m=m,
        u32=U32,
        u64=U64,
        u_effective=U_EFFECTIVE,
        tiny32=TINY32,
        tiny64=TINY64,
        max_factor=FN,
        offsetA=offsets[0],
        offsetE=offsets[1],
        weight_sums_upper=sums,
        factor_rule="up(1 / down(1 - up(up(n*u_effective) + m*u64)))",
        query_rule="RN64(RN64(F_n * ordinary_positive_dot64) + offset)",
        update_rule="RN32(RN64(RN64(rho * stored32) + input64))",
        assumptions=[
            "round-to-nearest IEEE float32/float64",
            "gradual underflow; no FTZ/DAZ",
            "no fastmath or reassociation",
            "finite nonnegative histories, inputs and weights; poles in [0,1]",
            "no overflow",
            "n <= horizon+1",
        ],
        scope="Only same-input positive-history queries are protected. Signed candidate, kernel-fit bounds, reset/guard/readout and their existing cushions are unchanged; this is not a fully directed-rounding solver.",
    )


@njit(cache=True)
def _core_inflated(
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
    offsetA,
    offsetE,
    horizon,
):
    T, D = x.shape
    K = len(b)
    L = len(be)
    M = len(decay)
    signed = np.zeros((K, D))
    magnitude = np.zeros((K, D), np.float32)
    error = np.zeros((L, D), np.float32)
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
    voltage = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    uncertain = 0
    fine_queries = 0
    m_round = 2 * max(K, L) + 4
    for n in range(T):
        factor = _inflation_factor(n, m_round)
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
                tail_a += b[r] * np.float64(magnitude[r, d])
            tail_a = factor * tail_a + offsetA
            if not np.isfinite(tail_a):
                raise OverflowError("Nonfinite positive magnitude query")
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
                    tail_e += be[r] * np.float64(error[r, d])
                tail_e = factor * tail_e + offsetE
                if not np.isfinite(tail_e):
                    raise OverflowError("Nonfinite positive error query")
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
                voltage[n, d] = v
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
                magnitude[r, d] = _nearest_update32(rho[r], magnitude[r, d], abs(incoming))
            for r in range(L):
                error[r, d] = _nearest_update32(re[r], error[r, d], E)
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
        voltage,
        magnitude,
        error,
    )


def storage(K, L, D=64, M=3):
    states = dict(
        inflation_factor=1,
        nominal_signed=K * D,
        nominal_recent=W * D,
        individual_emax=D,
        aggregate_readout=3 * M,
        nominal_magnitude=K * D,
        error_history=L * D,
    )
    dtypes = {
        name: ("float32" if name in ("nominal_magnitude", "error_history") else "float64") for name in states
    }
    state_item_bytes = {name: count * np.dtype(dtypes[name]).itemsize for name, count in states.items()}
    kernels = dict(
        inflation_offsets=2,
        recent_kernel=W,
        nominal_weights_and_poles=2 * K,
        error_weights_and_poles=2 * L,
        decay=M,
    )
    state_bytes = sum(state_item_bytes.values())
    kernel_bytes = 8 * sum(kernels.values())
    saved = 4 * (K + L) * D
    return dict(
        state_items=states,
        state_dtypes=dtypes,
        state_item_bytes=state_item_bytes,
        kernel_items=kernels,
        state_bytes=state_bytes,
        kernel_bytes=kernel_bytes,
        stream_queue_bytes=96,
        numeric_bytes=state_bytes + kernel_bytes + 96,
        saved_numeric_bytes=saved - 24,
        bound_history_saved_numeric_bytes=saved,
        equivalent_float64_numeric_bytes=state_bytes + kernel_bytes + 96 + saved - 24,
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
    fit,
    error_fit,
    probability_threshold=0.5,
    capture_diagnostics=False,
    policy="full_fine",
    reset_policy="tight",
    store_rounding="nearest_inflated",
    positive_dot_mode="legacy",
):
    """Corrected fine certificate on one record.

    The candidate arithmetic is unchanged. Requires gradual underflow.
    """
    if store_rounding != "nearest_inflated":
        raise ValueError("Only nearest_inflated storage is supported")
    if positive_dot_mode != "legacy":
        raise ValueError("Only legacy dot plus analytic inflation is supported")
    if policy != "full_fine" or reset_policy != "tight":
        raise ValueError("Only full_fine/tight is supported")
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    tau = model._taus(taus)
    T, D = x.shape
    M = len(tau)
    if not 0.0 < alpha < 1.0:
        raise ValueError("Require fractional alpha")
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
    eps_k = float(fit["epsilon"])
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
    if not 0.0 <= eps_k < 1.0 or not 0.0 <= eps_e < 1.0:
        raise ValueError("Invalid residual bounds")
    horizon = min(int(fit.get("horizon", model.HORIZON)), int(error_fit.get("horizon", model.HORIZON)))
    if T - 1 > horizon or int(fit.get("recent", W)) != W or int(error_fit.get("recent", -1)) != 0:
        raise ValueError("Bank horizon/recent mismatch")
    for bank in [fit, error_fit]:
        if "alpha" in bank and float(bank["alpha"]) != alpha:
            raise ValueError("Bank alpha mismatch")
    constants = inflation_constants(b, be, horizon)
    if float(_nearest_update32(1.0, np.float32(TINY32), 0.0)) != TINY32 or np.float64(TINY64) == 0.0:
        raise RuntimeError("Gradual underflow is required")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.ascontiguousarray(np.exp(-h / tau))
    setup_elapsed = time.perf_counter() - setup_started
    started = time.perf_counter()
    values = _core_inflated(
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
        False,
        bool(capture_diagnostics),
        True,
        constants["offsetA"],
        constants["offsetE"],
        horizon,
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
        known,
        epost,
        uncertain,
        fine_queries,
        v,
        magnitude,
        error,
    ) = values
    ledger = storage(len(b), len(be), D, M)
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
        epsilon=eps_k,
        error_epsilon=eps_e,
        active_modes=len(b),
        error_active_modes=len(be),
        error_gain=float(q / (1 - eps_e)),
        error_gain_below_one=bool(q / (1 - eps_e) < 1),
        elapsed=elapsed,
        setup_elapsed=setup_elapsed,
        policy=policy,
        reset_policy=reset_policy,
        store_rounding=store_rounding,
        positive_dot_mode=positive_dot_mode,
        inflation_constants=constants,
        query_inflation="per_frame",
        schema=SCHEMA,
        horizon=horizon,
        bound_state_dtype="float32",
        nominal_state_dtype="float64",
        stats=dict(uncertain_spikes=int(uncertain), fine_queries=int(fine_queries)),
        **ledger,
        rounding_scope=constants["scope"],
        scope="Persistent numeric-history subbudget, including 96B queue and 24B inflation factor/offsets; no float64 shadow histories. Inputs/shared model/batch outputs/instrumentation/Python overhead excluded.",
    )
    if capture_diagnostics:
        out.update(
            voltage=v,
            error_pre=bpre,
            error_post=epost,
            certified=known.astype(bool),
            magnitude_final=magnitude,
            error_final=error,
        )
    return out
