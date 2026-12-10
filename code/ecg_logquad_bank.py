"""Log-Laplace quadrature bank for the discrete L1 kernel (protocol/recent_logquad_banks.json)."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution


def kernel(lags, alpha=0.6):
    x = np.asarray(lags, dtype=float)
    beta = 1 - alpha
    a = x**beta * np.expm1(beta * np.log1p(1 / x))
    z = x - 1
    previous = np.ones_like(x)
    mask = z > 0
    previous[mask] = z[mask] ** beta * np.expm1(beta * np.log1p(1 / z[mask]))
    return previous - a


def quadrature(rank, ymin, ymax, alpha=0.6, recent=8):
    if rank < 2 or ymax <= ymin:
        raise ValueError("Need ordered endpoints and rank >= 2")
    step = (ymax - ymin) / (rank - 1)
    y = np.linspace(ymin, ymax, rank)
    t = np.exp(y)
    rho = np.exp(-t)
    # All nodes have full trapezoid weight: finite truncation of an infinite
    # equally spaced sum, not a composite finite-interval endpoint rule.
    b = (
        (1 - alpha)
        / math.gamma(alpha)
        * step
        * np.exp(-recent * t)
        * (-np.expm1(-t)) ** 2
        * np.exp(-(1 - alpha) * y)
    )
    if np.any(b <= 0) or np.any(rho <= 0) or np.any(rho >= 1):
        raise ValueError("Nonpositive or degenerate node")
    return b, rho


def evaluate(b, rho, lags, recent=8):
    return np.exp(np.outer(np.asarray(lags) - recent - 1, np.log(rho))) @ b


def fit(rank, alpha=0.6, recent=8, horizon=65536):
    train = np.unique(
        np.r_[
            np.arange(recent + 1, recent + 65), np.rint(np.geomspace(recent + 1, horizon, 1024)).astype(int)
        ]
    )
    truth = kernel(train, alpha)

    def objective(v):
        b, rho = quadrature(rank, *v, alpha, recent)
        return float(np.max(np.abs(evaluate(b, rho, train, recent) / truth - 1)))

    # Bounds, grid and seed depend on the kernel settings only.
    result = differential_evolution(
        objective,
        [(-25.0, -12.0), (-2.0, 1.5)],
        seed=605,
        popsize=8,
        maxiter=45,
        tol=1e-7,
        polish=True,
        workers=1,
    )
    b, rho = quadrature(rank, *result.x, alpha, recent)
    lags = np.arange(recent + 1, horizon + 1)
    approx = evaluate(b, rho, lags, recent)
    exact = kernel(lags, alpha)
    residual = np.abs(approx / exact - 1)
    worst = int(np.argmax(residual))
    # High precision evaluates stored binary64 poles and weights, not ideal nodes.
    import mpmath as mp

    mp.mp.dps = 70
    probe_lags = np.unique(
        np.r_[
            lags[np.argsort(residual)[-32:]],
            np.rint(np.geomspace(recent + 1, horizon, 64)).astype(int),
            recent + 1,
            horizon,
        ]
    )
    probes = []
    beta = mp.mpf(1) - mp.mpf(float(alpha))
    for lag in probe_lags:
        l = int(lag)
        v = 2 * mp.power(l, beta) - mp.power(l - 1, beta) - mp.power(l + 1, beta)
        a = mp.fsum(mp.mpf(float(w)) * mp.power(mp.mpf(float(r)), l - recent - 1) for w, r in zip(b, rho))
        probes.append(dict(lag=l, relative_error=float(abs(a / v - 1))))
    mpmax = max(p["relative_error"] for p in probes)
    scan = float(residual.max())
    epsilon = float(np.nextafter(max(scan, mpmax) + 2e-9, np.inf))
    return dict(
        weights=b.tolist(),
        rho=rho.tolist(),
        epsilon=epsilon,
        alpha=alpha,
        recent=recent,
        horizon=horizon,
        rank=rank,
        active_modes=rank,
        source="Positive log-Laplace trapezoidal quadrature of exact discrete L1 kernel; independent adaptation, not literal published solver reproduction.",
        source_trace=dict(
            identity="w_l = beta/Gamma(1-beta) * integral_0^inf exp(-(l-1)t)*(1-exp(-t))^2*t^(-1-beta) dt",
            change_of_variables="t=exp(y); b_j=c*dy*exp(-W*t_j)*(1-exp(-t_j))^2*t_j^(-beta); rho_j=exp(-t_j)",
            literature_family="William McLean, Exponential Sum Approximations for t^(-beta), 2018, DOI 10.1007/978-3-319-72456-0_40. Formula here is derived for discrete L1 differences, not copied from that solver.",
        ),
        fit_info=dict(
            method="positive equally spaced log-Laplace quadrature; optimize endpoints only",
            ymin=float(result.x[0]),
            ymax=float(result.x[1]),
            spacing=float((result.x[1] - result.x[0]) / (rank - 1)),
            bounds=[[-25.0, -12.0], [-2.0, 1.5]],
            seed=605,
            training_lags=len(train),
            objective=float(result.fun),
            optimizer_success=bool(result.success),
            optimizer_message=str(result.message),
            no_reweighting=True,
            no_ecg_inputs=True,
        ),
        validation=dict(
            scan_lags=len(lags),
            scan_epsilon=scan,
            worst_lag=int(lags[worst]),
            decimal_probe_count=len(probes),
            decimal_probe_maximum=mpmax,
            padding=2e-9,
            scope="Finite integer horizon binary64 exhaustive scan plus 70-digit probes; empirical validated allowance, not interval proof.",
        ),
        decimal_probes=probes,
        parameter_bytes=16 * rank,
    )


def high_precision_full_scan(bank, dps=55):
    """All-lag mpmath check of the stored binary64 bank."""
    import mpmath as mp

    mp.mp.dps = dps
    beta = mp.mpf(1) - mp.mpf(float(bank["alpha"]))
    W = bank["recent"]
    H = bank["horizon"]
    b = [mp.mpf(float(x)) for x in bank["weights"]]
    rho = [mp.mpf(float(x)) for x in bank["rho"]]
    states = [mp.mpf(1)] * len(b)
    maximum = mp.mpf(0)
    worst = W + 1
    # Recurrence avoids K expensive arbitrary-precision powers per lag.
    for lag in range(W + 1, H + 1):
        exact = 2 * mp.power(lag, beta) - mp.power(lag - 1, beta) - mp.power(lag + 1, beta)
        approx = mp.fsum(w * s for w, s in zip(b, states))
        error = abs(approx / exact - 1)
        if error > maximum:
            maximum = error
            worst = lag
        states = [s * r for s, r in zip(states, rho)]
    result = dict(
        dps=dps,
        lags=H - W,
        max_relative_error=float(maximum),
        worst_lag=worst,
        epsilon_passed=bool(maximum <= bank["epsilon"]),
    )
    if not result["epsilon_passed"]:
        raise AssertionError(result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output", type=Path, default=Path(__file__).parents[1] / "protocol/recent_logquad_banks.json"
    )
    p.add_argument("--full-mp", action="store_true")
    args = p.parse_args()
    banks = {}
    for rank in [31, 40, 50]:
        banks[str(rank)] = fit(rank)
        if args.full_mp:
            banks[str(rank)]["validation"]["full_mp_scan"] = high_precision_full_scan(banks[str(rank)])
        print(rank, banks[str(rank)]["epsilon"], flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                schema="recent_logquad_banks_v1",
                nominal_banks=banks,
                scope="Kernel-only endpoint optimization; finite H; no ECG outcome selection.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
