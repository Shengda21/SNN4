"""Finite-grid and Decimal audit of the kernel banks in protocol/frozen_adaptive_v4.json."""

from __future__ import annotations
import argparse
from decimal import Decimal, localcontext
import inspect
import json
import math
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stable_kernel(lags, alpha):
    """Positive even-binomial expansion of 2*l^beta-(l-1)^beta-(l+1)^beta.

    At l>=2, k=l^(beta-2)*[-2*sum_m binom(beta,2m)*l^(-2m+2)].
    Every summed term is positive for 0<beta<1; no small differences occur.
    At l=2, the omitted terms after order 122 are below 2^-120 in scale.
    """
    lag = np.asarray(lags, dtype=np.float64)
    beta = 1.0 - alpha
    result = np.empty_like(lag)
    first = lag == 1
    result[first] = 2.0 - 2.0**beta
    x = lag[~first]
    inverse_square = 1.0 / (x * x)
    term = np.full_like(x, beta * (1.0 - beta))
    total = term.copy()
    for i in range(2, 122, 2):
        term *= (beta - i) * (beta - i - 1) / ((i + 1) * (i + 2)) * inverse_square
        total += term
    result[~first] = x ** (beta - 2.0) * total
    return result


def decimal_sample(lag, alpha, weights, rho, recent):
    with localcontext() as ctx:
        ctx.prec = 80
        beta = Decimal(1) - Decimal.from_float(alpha)
        x = Decimal(lag)
        actual = 2 * x**beta - (x - 1) ** beta - (x + 1) ** beta
        power = lag - recent - 1
        approximate = sum(
            (Decimal.from_float(w) * Decimal.from_float(r) ** power for w, r in zip(weights, rho)), Decimal(0)
        )
        residual = (approximate - actual) / actual
        stable = stable_kernel([lag], alpha)[0]
        return dict(
            lag=lag,
            kernel_decimal=str(actual),
            soe_decimal=str(approximate),
            signed_relative_residual_decimal=str(residual),
            stable_kernel_relative_error_decimal=str((Decimal.from_float(float(stable)) - actual) / actual),
        )


def audit_bank(bank, alpha):
    import ecg_model as model

    weights = np.asarray(bank["weights"], dtype=float)
    rho = np.asarray(bank["rho"], dtype=float)
    recent, horizon = int(bank["recent"]), int(bank["horizon"])
    lag = np.arange(recent + 1, horizon + 1)
    actual = stable_kernel(lag, alpha)
    approximate = np.power(rho[None, :], (lag - recent - 1)[:, None]) @ weights
    residual = (approximate - actual) / actual
    original_kernel = model.discrete_kernel(lag, alpha)
    grid = {}
    for endpoint in (43199, 43200, horizon):
        mask = lag <= endpoint
        index = int(np.argmax(np.abs(residual[mask])))
        grid[str(endpoint)] = dict(
            max_relative_residual=float(abs(residual[index])),
            argmax_lag=int(lag[index]),
            signed_residual=float(residual[index]),
            stored_over_recomputed=float(bank["epsilon"] / abs(residual[index])),
        )
    worst = int(lag[np.argmax(abs(residual))])
    samples = [
        decimal_sample(int(n), alpha, weights.tolist(), rho.tolist(), recent)
        for n in sorted(set([recent + 1, 12, 10248, 43199, 43200, 63286, horizon, worst]))
        if n > recent
    ]
    finite_mass = {}
    for endpoint in (43199, 43200, horizon):
        count = endpoint - recent
        finite_mass[str(endpoint)] = float(np.sum(weights * (-np.expm1(count * np.log(rho))) / (1 - rho)))
    wrong_shift = 9 if recent == 0 else 1
    wrong_approximate = np.power(rho[None, :], (lag - wrong_shift)[:, None]) @ weights
    return dict(
        rank_label=bank["rank"],
        actual_positive_modes=len(weights),
        stored_active_modes=bank["active_modes"],
        recent=recent,
        horizon=horizon,
        positive_weights=bool(np.all(weights > 0)),
        rho_in_unit_interval=bool(np.all((rho > 0) & (rho < 1))),
        epsilon_stored=bank["epsilon"],
        grid=grid,
        decimal_samples=samples,
        kernel_float64_implementation_max_relative_difference=float(
            np.max(abs((original_kernel - actual) / actual))
        ),
        kernel_float64_difference_argmax_lag=int(lag[np.argmax(abs((original_kernel - actual) / actual))]),
        relative_residual_range=[float(residual.min()), float(residual.max())],
        finite_approximate_kernel_mass=finite_mass,
        infinite_approximate_kernel_mass=float(np.sum(weights / (1 - rho))),
        counterfactual_wrong_shift=wrong_shift,
        counterfactual_wrong_shift_max_residual=float(np.max(abs((wrong_approximate - actual) / actual))),
        metadata_extras={
            k: bank[k] for k in ("approximate_mass", "feedback_mass", "amplification_ratio") if k in bank
        },
    )


def trace_parameters(manifest, frozen):
    import ecg_reset_envelope as reset
    import ecg_reset_experiment as experiment

    rows = []

    class StopAtCore(Exception):
        pass

    for name in ("full_fine_r64_e16", "three_r64", "uniform_r64_g64"):
        cfg = next(c for c in manifest["configurations"] if c["name"] == name)
        core_name = "_core_asymmetric" if cfg["policy"] == "full_fine" else "_core_baseline"
        signature = inspect.signature(getattr(reset, core_name))
        captured = {}

        def capture(*args):
            captured.update(signature.bind(*args).arguments)
            raise StopAtCore

        D = len(frozen["head"]) // len(frozen["taus"])
        with patch.object(reset, core_name, capture):
            try:
                experiment.new_solve(frozen, np.zeros((1, D)), np.zeros(1), cfg, manifest, "tight", True)
            except StopAtCore:
                pass
        nominal = manifest["banks"]["64"]
        error = manifest["error_banks"]["16"]
        row = dict(
            configuration=name,
            alpha=float(frozen["alpha"]),
            h=float(frozen["h"]),
            leak=float(frozen["leak"]),
            threshold=float(captured["theta"]),
            q=float(captured["q"]),
            eta=float(captured["eta"]),
            probability_threshold=float(captured["threshold"]),
            nominal_weight_count=len(captured["b"]),
            nominal_weights_exact=bool(np.array_equal(captured["b"], nominal["weights"])),
            nominal_rho_exact=bool(np.array_equal(captured["rho"], nominal["rho"])),
            nominal_epsilon=float(captured.get("eps_k", captured.get("eps"))),
            recent_exact_kernel=bool(
                np.array_equal(captured["k"], reset.model.discrete_kernel(np.arange(1, 9), frozen["alpha"]))
            ),
            decay_exact=bool(np.array_equal(captured["decay"], np.exp(-frozen["h"] / frozen["taus"]))),
            tight=bool(captured["tight"]),
            diagnostics=bool(captured["diagnostics"]),
        )
        if "mode" in captured:
            row.update(mode=int(captured["mode"]), groups=int(captured["groups"]))
            if captured["groups"]:
                row["group_partition_exact"] = bool(
                    np.array_equal(captured["group_index"], np.arange(D) * captured["groups"] // D)
                )
        if "be" in captured:
            row.update(
                error_weight_count=len(captured["be"]),
                error_weights_exact=bool(np.array_equal(captured["be"], error["weights"])),
                error_rho_exact=bool(np.array_equal(captured["re"], error["rho"])),
                error_epsilon=float(captured["eps_e"]),
                adaptive=bool(captured["adaptive"]),
            )
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/reset_parameter_bank_audit.json")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text())
    models = []
    frozen = None
    for seed in (321, 322, 323):
        with np.load(ROOT / f"results/task/models/fexternal_frac_a06_s{seed}.npz", allow_pickle=False) as z:
            model = {k: z[k].copy() for k in z.files}
        models.append(
            {
                k: model[k].tolist()
                for k in (
                    "seed",
                    "alpha",
                    "h",
                    "leak",
                    "threshold",
                    "horizon",
                    "taus",
                    "probability_threshold",
                    "rank_training",
                )
            }
        )
        if seed == 321:
            frozen = model
    alpha, h, leak = (float(frozen[k]) for k in ("alpha", "h", "leak"))
    c = h ** (-alpha) / math.gamma(2 - alpha)
    q, eta = c / (c + leak), 1 / (c + leak)
    records = []
    for rec in ("01", "112", "13"):
        with np.load(ROOT / f"data/features/ltafdb/{rec}.npz", allow_pickle=False) as z:
            records.append(
                dict(
                    record=rec,
                    frames=len(z["X"]),
                    max_history_lag=len(z["X"]) - 1,
                    feature_dimension=z["X"].shape[1],
                    first_time=float(z["t"][0]),
                    last_time=float(z["t"][-1]),
                )
            )
    result = dict(
        schema="reset_parameter_bank_audit_v1",
        complete=True,
        models=models,
        records=records,
        numeric_primitive=dict(
            np_longdouble_bits=np.finfo(np.longdouble).bits,
            stable_kernel="positive even-binomial series to order 122, no cancellation",
            decimal_precision=80,
        ),
        coefficient_derivation=dict(c=c, q=q, eta=eta, manifest_q=manifest["q"]),
        banks={
            kind: audit_bank(manifest[kind][rank], alpha)
            for kind, rank in (("banks", "64"), ("error_banks", "16"))
        },
        parameter_trace=trace_parameters(manifest, frozen),
    )
    error = manifest["error_banks"]["16"]
    eps = error["epsilon"]
    result["feedback"] = dict(
        pointwise_gain=q / (1 - eps),
        pointwise_gain_below_one=q / (1 - eps) < 1,
        uniform_additive_fixed_point=q / (1 - eps) / (1 - q / (1 - eps)),
        rough_legacy_post_fixed_point=1 / (1 - q / (1 - eps)),
        finite_feedback_gain={
            h: q * mass / (1 - eps)
            for h, mass in result["banks"]["error_banks"]["finite_approximate_kernel_mass"].items()
        },
        metadata_amplification_ratio_recomputed=(1 - q) / (1 - error["feedback_mass"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("coefficient_derivation", "feedback", "parameter_trace")}, indent=2
        )
    )
    for kind, b in result["banks"].items():
        print(kind, b["grid"])


if __name__ == "__main__":
    main()
