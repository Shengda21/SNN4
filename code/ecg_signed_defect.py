"""Certificate that tracks the kernel defect with a signed bank (centre and radius)."""

from __future__ import annotations
import time
import numpy as np
from numba import njit
import ecg_model as model
from ecg_reset_envelope import _reset_radius
from ecg_adaptive_history import _sigmoid, W


@njit(cache=True)
def _core(
    x,
    q,
    eta,
    k,
    b,
    rho,
    eps_k,
    dc,
    eps_d,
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
    groups,
    gindex,
    enabled,
    diagnostics,
    forcing_only=False,
    refit_nominal=False,
):
    T, D = x.shape
    K = len(b)
    Q = len(be)
    M = len(decay)
    signed = np.zeros((K, D))
    magnitude = np.zeros((K, groups))
    recent = np.zeros((W, D))
    center = np.zeros((Q, D)) if enabled else np.zeros((0, 0))
    radii = np.zeros((Q, D))
    cmax = np.zeros(D) if enabled else np.zeros(0)
    rmax = np.zeros(D)
    group_tail = np.zeros(groups)
    incoming = np.zeros(groups)
    agg = np.zeros(M)
    agglo = np.zeros(M)
    agghi = np.zeros(M)
    spikes = np.zeros((T, D), np.uint8)
    logit = np.zeros(T)
    lo = np.zeros(T)
    hi = np.zeros(T)
    prob = np.zeros(T)
    alarm = np.zeros(T, np.uint8)
    cert = np.zeros(T, np.uint8)
    scorelo = np.zeros(T)
    scorehi = np.zeros(T)
    cvout = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    rvout = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    cpout = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    rpout = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    vout = np.zeros((T, D)) if diagnostics else np.zeros((0, 0))
    internal = np.zeros((T, D), np.uint8) if diagnostics else np.zeros((0, 0), np.uint8)
    unknown = 0
    reference_unknown = 0
    known_disagree = 0
    for n in range(T):
        mass = 1.0 - ((n + 1.0) ** (1.0 - alpha) - n ** (1.0 - alpha))
        for g in range(groups):
            group_tail[g] = 0.0
            incoming[g] = 0.0
            for j in range(K):
                group_tail[g] += b[j] * magnitude[j, g]
        if n >= W:
            for d in range(D):
                g = gindex[d]
                incoming[g] = max(incoming[g], abs(recent[n % W, d]))
        for m in range(M):
            agg[m] *= decay[m]
            agglo[m] *= decay[m]
            agghi[m] *= decay[m]
        for d in range(D):
            tail = 0.0
            near = 0.0
            defect = 0.0
            defect_abs = 0.0
            center_tail = 0.0
            center_abs = 0.0
            radius_tail = 0.0
            for j in range(K):
                tail += b[j] * signed[j, d]
                if enabled or forcing_only or refit_nominal:
                    term = dc[j] * signed[j, d]
                    defect += term
                    defect_abs += abs(term)
            for lag in range(min(n, W)):
                near += k[lag] * recent[(n - lag - 1) % W, d]
            v = q * (near + tail + (defect if refit_nominal else 0.0)) + eta * x[n, d]
            shat = v >= theta
            uhat = v - theta * shat
            for j in range(Q):
                radius_tail += be[j] * radii[j, d]
                if enabled:
                    term = be[j] * center[j, d]
                    center_tail += term
                    center_abs += abs(term)
            cv = q * (center_tail + defect) if enabled else 0.0
            allowance = group_tail[gindex[d]] / (1.0 - eps_k)
            forcing = q * (eps_d if enabled or forcing_only or refit_nominal else eps_k) * allowance
            if forcing_only:
                forcing += abs(q * defect)
            center_slack = q * eps_e * mass * cmax[d] if enabled else 0.0
            inherited = min(q * radius_tail / (1.0 - eps_e), q * mass * rmax[d])
            cushion = 2e-12 * (1.0 + abs(v) + abs(cv) + q * (center_abs + defect_abs))
            rv = inherited + forcing + center_slack + cushion
            mid = v + cv
            lower = mid - rv
            upper = mid + rv
            known = (upper < theta) or (lower >= theta)
            sref = lower >= theta
            agree = known and (sref == shat)
            if not agree:
                unknown += 1
            if not known:
                reference_unknown += 1
            if known and not agree:
                known_disagree += 1
            if enabled:
                if known:
                    cp = cv - theta * (int(sref) - int(shat))
                    rp = rv
                else:
                    image_lo = min(lower, 0.0)
                    image_hi = max(theta, upper - theta)
                    cp = 0.5 * (image_lo + image_hi) - uhat
                    rp = 0.5 * (image_hi - image_lo)
                rp += 8.0 * np.finfo(np.float64).eps * (1.0 + abs(v) + abs(cv) + rv + abs(cp) + abs(uhat))
                cmax[d] = max(cmax[d], abs(cp))
            else:
                cp = 0.0
                rp = _reset_radius(v, rv, theta, agree, True)
            rmax[d] = max(rmax[d], rp)
            spikes[n, d] = shat
            if diagnostics:
                cvout[n, d] = cv
                rvout[n, d] = rv
                cpout[n, d] = cp
                rpout[n, d] = rp
                vout[n, d] = v
                internal[n, d] = agree
            # Union at the spike level encloses both candidate and reference.
            bit = 1.0 if shat else 0.0
            sl = min(bit, 1.0 if sref else 0.0) if known else 0.0
            su = max(bit, 1.0 if sref else 0.0) if known else 1.0
            for m in range(M):
                p = 1.0 - decay[m]
                w = head[d * M + m]
                agg[m] += p * w * bit
                agglo[m] += p * w * (sl if w >= 0 else su)
                agghi[m] += p * w * (su if w >= 0 else sl)
            old = recent[n % W, d] if n >= W else 0.0
            for j in range(K):
                signed[j, d] = rho[j] * signed[j, d] + old
            for j in range(Q):
                radii[j, d] = re[j] * radii[j, d] + rp
                if enabled:
                    center[j, d] = re[j] * center[j, d] + cp
            recent[n % W, d] = uhat
        for g in range(groups):
            for j in range(K):
                magnitude[j, g] = rho[j] * magnitude[j, g] + incoming[g]
        z = bias + common[n]
        zl = z
        zh = z
        for m in range(M):
            z += agg[m]
            zl += agglo[m]
            zh += agghi[m]
        logit[n] = z
        lo[n] = zl
        hi[n] = zh
        prob[n] = _sigmoid(z)
        s = 0.0
        sl = 0.0
        su = 0.0
        for lag in range(min(n + 1, 3)):
            s += prob[n - lag]
            sl += _sigmoid(lo[n - lag])
            su += _sigmoid(hi[n - lag])
        denom = min(n + 1, 3)
        s /= denom
        sl /= denom
        su /= denom
        alarm[n] = s >= threshold
        scorelo[n] = sl
        scorehi[n] = su
        cert[n] = (alarm[n] and sl >= threshold) or (not alarm[n] and su < threshold)
    return (
        spikes,
        logit,
        lo,
        hi,
        prob,
        alarm,
        cert,
        scorelo,
        scorehi,
        cvout,
        rvout,
        cpout,
        rpout,
        vout,
        internal,
        unknown,
        reference_unknown,
        known_disagree,
    )


def solve(
    currents,
    head,
    bias,
    common,
    *,
    fit,
    error_fit,
    defect_fit,
    alpha=0.6,
    h=2.0,
    leak=0.05,
    theta=1.0,
    taus=model.TAUS,
    probability_threshold=0.5,
    groups=32,
    center_enabled=True,
    capture_diagnostics=False,
    forcing_only=False,
    refit_nominal=False,
):
    if int(bool(center_enabled)) + int(bool(forcing_only)) + int(bool(refit_nominal)) > 1:
        raise ValueError("Choose one correction mode")
    model._validate_parameters(alpha, h, leak, theta)
    x = model._inputs(currents)
    tau = model._taus(taus)
    T, D = x.shape
    M = len(tau)
    if not 0 < alpha < 1 or not isinstance(groups, int) or not 1 <= groups <= D:
        raise ValueError("Invalid alpha/groups")
    hd = np.ascontiguousarray(head, np.float64)
    cm = np.ascontiguousarray(common, np.float64)
    if (
        hd.shape != (D * M,)
        or cm.shape != (T,)
        or not np.all(np.isfinite(hd))
        or not np.all(np.isfinite(cm))
        or not np.isfinite(bias)
        or not 0 < probability_threshold < 1
    ):
        raise ValueError("Invalid readout")
    b = np.ascontiguousarray(fit["weights"], np.float64)
    rho = np.ascontiguousarray(fit["rho"], np.float64)
    be = np.ascontiguousarray(error_fit["weights"], np.float64)
    re = np.ascontiguousarray(error_fit["rho"], np.float64)
    dc = np.ascontiguousarray(defect_fit["weights"], np.float64)
    ek = float(fit["epsilon"])
    ee = float(error_fit["epsilon"])
    ed = float(defect_fit["epsilon"])
    if (
        b.ndim != 1
        or be.ndim != 1
        or len(b) == 0
        or len(be) == 0
        or rho.shape != b.shape
        or dc.shape != b.shape
        or re.shape != be.shape
    ):
        raise ValueError("Bank shape")
    if (
        not all(np.all(np.isfinite(a)) for a in [b, rho, dc, be, re])
        or np.any(b <= 0)
        or np.any(be <= 0)
        or np.any(rho < 0)
        or np.any(rho > 1)
        or np.any(re < 0)
        or np.any(re > 1)
        or not (0 <= ek < 1 and 0 <= ee < 1 and 0 <= ed < 1)
    ):
        raise ValueError("Bank values")
    if not np.array_equal(rho, np.asarray(defect_fit["rho"])):
        raise ValueError("Defect poles must match nominal poles")
    if int(fit["recent"]) != W or int(error_fit["recent"]) != 0 or int(defect_fit["recent"]) != W:
        raise ValueError("Bank recent")
    if any(T > int(f["horizon"]) + 1 for f in [fit, error_fit, defect_fit]):
        raise ValueError("Bank horizon")
    if float(defect_fit["alpha"]) != alpha:
        raise ValueError("Defect alpha")
    if "nominal_weights" in defect_fit and not np.array_equal(b, np.asarray(defect_fit["nominal_weights"])):
        raise ValueError("Defect belongs to a different nominal bank")
    q, eta = model.coefficients(alpha, h, leak)
    k = np.ascontiguousarray(model.discrete_kernel(np.arange(1, W + 1), alpha))
    decay = np.exp(-h / tau)
    gindex = np.ascontiguousarray(np.arange(D, dtype=np.int64) * groups // D)
    if not (center_enabled or forcing_only or refit_nominal):
        dc = np.zeros(0, dtype=np.float64)
    started = time.perf_counter()
    values = _core(
        x,
        q,
        eta,
        k,
        b,
        rho,
        ek,
        dc,
        ed,
        be,
        re,
        ee,
        theta,
        decay,
        hd,
        float(bias),
        cm,
        alpha,
        probability_threshold,
        groups,
        gindex,
        bool(center_enabled),
        bool(capture_diagnostics),
        bool(forcing_only),
        bool(refit_nominal),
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
        cv,
        rv,
        cp,
        rp,
        v,
        ic,
        unknown,
        ref_unknown,
        known_disagree,
    ) = values
    K = len(b)
    Q = len(be)
    states = {
        "nominal_signed": K * D,
        "group_magnitude": K * groups,
        "nominal_recent": W * D,
        "radius_history": Q * D,
        "radius_max": D,
        "group_scratch": 2 * groups,
        "readout": 3 * M,
        "group_index_int64": D,
    }
    if center_enabled:
        states.update(center_history=Q * D, center_absmax=D)
    kernels = {
        "recent_kernel": W,
        "nominal_weights_and_poles": 2 * K,
        "error_weights_and_poles": 2 * Q,
        "decay": M,
    }
    if center_enabled or forcing_only or refit_nominal:
        kernels["defect_weights"] = K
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
        state_bytes=8 * sum(states.values()),
        kernel_bytes=8 * sum(kernels.values()),
        state_items=states,
        kernel_items=kernels,
        schema="signed_defect_v1",
        groups=groups,
        center_enabled=center_enabled,
        forcing_only=forcing_only,
        refit_nominal=refit_nominal,
        epsilon=ek,
        error_epsilon=ee,
        defect_epsilon=ed,
        stats=dict(
            uncertain_spikes=int(unknown),
            reference_unknown=int(ref_unknown),
            reference_known_disagree=int(known_disagree),
        ),
        scope="Finite-horizon real-arithmetic bounds, evaluated with float64 cushions. Candidate/reference spike union for readout. No directed rounding.",
    )
    if capture_diagnostics:
        out.update(
            voltage=v, center_pre=cv, radius_pre=rv, center_post=cp, radius_post=rp, certified=ic.astype(bool)
        )
    return out
