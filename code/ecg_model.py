"""Fractional spiking detector: input currents, L1 kernel coefficients, sum-of-exponentials solvers and readout."""

from __future__ import annotations
import math, sys, time
from pathlib import Path
import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import discrete_kernel, fit_soe
from certified_soe import _bank

DT = 2.0
TAUS = np.array([8.0, 32.0, 128.0])
HORIZON = 65536


@njit(cache=True)
def _plain(x, q, eta, k, b, rho, theta):
    T, D = x.shape
    K = len(b)
    W = len(k)
    trace = np.zeros((K, D))
    recent = np.zeros((W, D))
    spikes = np.zeros((T, D), np.uint8)
    post = np.zeros((T, D))
    pre = np.zeros((T, D))
    for n in range(T):
        for d in range(D):
            v = 0.0
            for r in range(K):
                v += b[r] * trace[r, d]
            for l in range(min(n, W)):
                v += k[l] * recent[(n - l - 1) % W, d]
            v = q * v + eta * x[n, d]
            s = v >= theta
            u = v - theta * s
            pre[n, d] = v
            post[n, d] = u
            spikes[n, d] = s
            incoming = u if W == 0 else (recent[n % W, d] if n >= W else 0.0)
            for r in range(K):
                trace[r, d] = rho[r] * trace[r, d] + incoming
            if W:
                recent[n % W, d] = u
    return spikes, post, pre


@njit(cache=True)
def _integer(x, q, eta, theta):
    T, D = x.shape
    u = np.zeros(D)
    spikes = np.zeros((T, D), np.uint8)
    for n in range(T):
        for d in range(D):
            v = q * u[d] + eta * x[n, d]
            s = v >= theta
            spikes[n, d] = s
            u[d] = v - theta * s
    return spikes


@njit(cache=True)
def filtered_spikes(spikes, decay):
    T, D = spikes.shape
    M = len(decay)
    phi = np.zeros((D, M))
    out = np.zeros((T, D * M))
    for n in range(T):
        for d in range(D):
            for m in range(M):
                phi[d, m] = decay[m] * phi[d, m] + (1 - decay[m]) * spikes[n, d]
                out[n, d * M + m] = phi[d, m]
    return out


@njit(cache=True)
def _certified(x, q, eta, k, b, rho, eps, theta, decay, head, bias, common):
    T, D = x.shape
    K = len(b)
    W = len(k)
    M = len(decay)
    trace = np.zeros((3, K, D))
    recent = np.zeros((3, W, D))
    phi = np.zeros((D, M))
    lo = np.zeros((D, M))
    hi = np.zeros((D, M))
    spikes = np.zeros((T, D), np.uint8)
    cert = np.zeros((T, D), np.uint8)
    pre = np.zeros((T, D))
    post = np.zeros((T, D))
    bounds = np.zeros((T, D))
    logit = np.zeros(T)
    lower = np.zeros(T)
    upper = np.zeros(T)
    prefix = np.ones(D, np.uint8)
    prefix_count = np.zeros(T, np.int64)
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
                slot = (n - l - 1) % W
                near_u += k[l] * recent[0, slot, d]
                near_e += k[l] * recent[2, slot, d]
            v = q * (near_u + tail_u) + eta * x[n, d]
            B = q * (near_e + (tail_e + eps * tail_a) / (1 - eps)) + 2e-12 * (1 + abs(v))
            decided = (v + B < theta) or (v - B >= theta)
            s = v >= theta
            u = v - theta * s
            # Propagate the reset error unconditionally, also after an unresolved spike.
            E = B + (0.0 if decided else theta)
            pre[n, d] = v
            post[n, d] = u
            bounds[n, d] = B
            spikes[n, d] = s
            cert[n, d] = decided
            prefix[d] = prefix[d] and decided
            prefix_count[n] += prefix[d]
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
            for c in range(3):
                val = u if c == 0 else (abs(u) if c == 1 else E)
                incoming = val if W == 0 else (recent[c, n % W, d] if n >= W else 0.0)
                for r in range(K):
                    trace[c, r, d] = rho[r] * trace[c, r, d] + incoming
                if W:
                    recent[c, n % W, d] = val
        logit[n] = z
        lower[n] = zl
        upper[n] = zh
    return spikes, post, pre, bounds, cert, logit, lower, upper, prefix_count


_CACHE = {}


def _validate_parameters(alpha, h, leak, theta=1.0):
    if not all(np.isfinite(v) for v in (alpha, h, leak, theta)) or not (
        0 < alpha <= 1 and h > 0 and leak >= 0 and theta > 0
    ):
        raise ValueError("Require finite 0<alpha<=1, h>0, leak>=0 and theta>0")


def _validate_bank(rank, horizon, recent):
    for name, value, minimum in [("rank", rank, 1), ("horizon", horizon, 0), ("recent", recent, 0)]:
        if not np.isfinite(value) or int(value) != value or value < minimum:
            raise ValueError(name + " has invalid integer value")


def _inputs(currents):
    x = np.ascontiguousarray(currents, np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or not np.all(np.isfinite(x)):
        raise ValueError("Currents must be finite (T,D) with D>=1")
    return x


def _taus(taus):
    result = np.asarray(taus, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("Time constants must be a positive finite vector")
    return result


def coefficients(alpha, h=DT, leak=0.05):
    _validate_parameters(alpha, h, leak)
    if alpha == 1:
        c = 1 / h
    else:
        c = h ** (-alpha) / math.gamma(2 - alpha)
    return c / (c + leak), 1 / (c + leak)


def bank(alpha, rank, horizon=HORIZON, recent=8, certified=False):
    _validate_parameters(alpha, 1.0, 0.0)
    if alpha == 1:
        raise ValueError("SOE bank requires 0<alpha<1")
    _validate_bank(rank, horizon, recent)
    rank, horizon, recent = int(rank), int(horizon), int(recent)
    key = (float(alpha), rank, horizon, recent, bool(certified))
    if key not in _CACHE:
        if certified:
            fit = _bank(alpha, horizon, rank, recent)
            if not np.isfinite(fit["epsilon"]) or fit["epsilon"] >= 1:
                raise ValueError("Invalid kernel bound")
        else:
            fit = fit_soe(alpha, horizon, rank, recent)
        _CACHE[key] = fit
    return _CACHE[key]


def soe(currents, alpha=0.6, rank=48, h=DT, leak=0.05, theta=1.0, recent=8, horizon=HORIZON):
    _validate_parameters(alpha, h, leak, theta)
    _validate_bank(rank, horizon, recent)
    rank, horizon, recent = int(rank), int(horizon), int(recent)
    x = _inputs(currents)
    if len(x) > horizon + 1:
        raise ValueError("Record exceeds declared kernel horizon")
    t = time.perf_counter()
    q, eta = coefficients(alpha, h, leak)
    if alpha == 1:
        setup = time.perf_counter() - t
        t = time.perf_counter()
        s = _integer(x, q, eta, theta)
        return dict(
            spikes=s,
            elapsed=time.perf_counter() - t,
            setup_elapsed=setup,
            state_bytes=x.shape[1] * 8,
            kernel_bytes=0,
        )
    fit = bank(alpha, rank, horizon, recent)
    k = discrete_kernel(np.arange(1, recent + 1), alpha)
    setup = time.perf_counter() - t
    t = time.perf_counter()
    s, u, v = _plain(x, q, eta, k, fit["weights"], fit["rho"], theta)
    return dict(
        spikes=s,
        post=u,
        pre=v,
        elapsed=time.perf_counter() - t,
        setup_elapsed=setup,
        state_bytes=(rank + recent) * x.shape[1] * 8,
        kernel_bytes=k.nbytes + fit["weights"].nbytes + fit["rho"].nbytes,
    )


def certified_soe(
    currents,
    head,
    bias,
    common,
    alpha=0.6,
    rank=16,
    h=DT,
    leak=0.05,
    theta=1.0,
    recent=8,
    horizon=HORIZON,
    taus=TAUS,
):
    _validate_parameters(alpha, h, leak, theta)
    _validate_bank(rank, horizon, recent)
    if alpha == 1:
        raise ValueError("Certified SOE requires 0<alpha<1; use the integer solver explicitly")
    rank, horizon, recent = int(rank), int(horizon), int(recent)
    taus = _taus(taus)
    x = _inputs(currents)
    head = np.ascontiguousarray(head, np.float64)
    common = np.ascontiguousarray(common, np.float64)
    if not np.isfinite(bias) or not np.all(np.isfinite(head)) or not np.all(np.isfinite(common)):
        raise ValueError("Readout parameters and common features must be finite")
    if len(x) > horizon + 1:
        raise ValueError("Record exceeds declared kernel horizon")
    if head.shape != (x.shape[1] * len(taus),) or common.shape != (len(x),):
        raise ValueError("Head shape mismatch")
    t = time.perf_counter()
    q, eta = coefficients(alpha, h, leak)
    fit = bank(alpha, rank, horizon, recent, True)
    k = discrete_kernel(np.arange(1, recent + 1), alpha)
    decay = np.exp(-h / taus)
    setup = time.perf_counter() - t
    t = time.perf_counter()
    s, u, v, E, mask, z, zlo, zhi, prefix = _certified(
        x, q, eta, k, fit["weights"], fit["rho"], fit["epsilon"], theta, decay, head, float(bias), common
    )
    return dict(
        spikes=s,
        post=u,
        pre=v,
        error_pre=E,
        certified=mask.astype(bool),
        logit=z,
        logit_lower=zlo,
        logit_upper=zhi,
        prefix_count=prefix,
        elapsed=time.perf_counter() - t,
        setup_elapsed=setup,
        epsilon=fit["epsilon"],
        state_bytes=3 * (rank + recent) * x.shape[1] * 8 + 3 * x.shape[1] * len(taus) * 8 + x.shape[1],
        kernel_bytes=k.nbytes + fit["weights"].nbytes + fit["rho"].nbytes + decay.nbytes,
        scope="Real-arithmetic bounds evaluated in float64 with numerical cushion; not directed-rounding intervals.",
    )


def projection(p, seed, d=64):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(p, d)) / np.sqrt(p)
    # Fixed mix of individual features and random projections.
    for j in range(min(p, d // 2)):
        W[:, 2 * j] = 0.0
        W[j, 2 * j] = 1.0
        W[:, 2 * j + 1] = 0.0
        W[j, 2 * j + 1] = -1.0
    bias = rng.uniform(-0.35, 0.35, d)
    return W, bias


def currents_from_features(X, mean, scale, W, bias, alpha=0.6, leak=0.05, h=DT):
    standardized = np.clip((np.asarray(X) - mean) / scale, -5.0, 5.0)
    # Immediate voltage contribution, identical across solvers.
    immediate = 0.40 + 0.65 * np.tanh(standardized @ W + bias)
    eta = coefficients(alpha, h, leak)[1]
    return np.ascontiguousarray(immediate / eta), standardized


def readout_features(spikes, h=DT, taus=TAUS):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Feature step must be positive and finite")
    taus = _taus(taus)
    s = np.asarray(spikes)
    if s.ndim != 2 or not np.all(np.isfinite(s)) or np.any((s != 0) & (s != 1)):
        raise ValueError("Spikes must be a finite binary (T,D) array")
    return filtered_spikes(np.ascontiguousarray(s, np.uint8), np.exp(-h / taus))


def warmup():
    x = np.ones((16, 2))
    soe(x)
    soe(x, alpha=1)
    readout_features(np.zeros((16, 2), np.uint8))
    certified_soe(x, np.ones(6), 0.0, np.zeros(16), rank=16)
