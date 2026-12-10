"""Refit bank coefficients on the fixed nominal poles: a signed kernel-defect bank and a nonnegative refit.

Writes protocol/signed_defect_bank_v1.json; the refitted bank is the entry positive_refitted_fit.
"""

from __future__ import annotations
import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path
import numpy as np
from scipy.linalg import lstsq, svd
from scipy.optimize import linprog
from scipy.signal import find_peaks
from audit_parameter_bank import stable_kernel

ROOT = Path(__file__).resolve().parents[1]


def decimal_check(lag, alpha, recent, nominal, correction, rho):
    with localcontext() as ctx:
        ctx.prec = 80
        x = Decimal(lag)
        beta = Decimal(1) - Decimal.from_float(alpha)
        kernel = 2 * x**beta - (x - 1) ** beta - (x + 1) ** beta
        powers = [Decimal.from_float(float(r)) ** (lag - recent - 1) for r in rho]
        base = sum((Decimal.from_float(float(b)) * p for b, p in zip(nominal, powers)), Decimal(0))
        defect = sum((Decimal.from_float(float(c)) * p for c, p in zip(correction, powers)), Decimal(0))
        # Separate exact representations of b and c avoid an extra rounding
        # from constructing float64 corrected weights b+c.
        original = (kernel - base) / kernel
        corrected = (kernel - base - defect) / kernel
        return dict(
            lag=int(lag),
            original_relative_defect=str(original),
            remaining_relative_defect=str(corrected),
            kernel=str(kernel),
            signed_defect_approximation=str(defect),
        )


def minimax_exchange(U, S, Vt, lag, powers, kernel, nominal, target, positive_floor=None):
    # Orthonormal coordinates keep the ill-conditioned coefficient basis away from the LP solver.
    basis = U * np.sqrt(len(lag))
    target_scale = float(max(abs(target)))
    scaled_target = target / target_scale
    indices = np.unique(np.r_[np.arange(128), np.rint(np.geomspace(1, len(lag), 512)).astype(int) - 1])
    coefficient_map = Vt.T * (np.sqrt(len(lag)) * target_scale / S)[None, :]
    iterations = []
    for iteration in range(12):
        local = basis[indices]
        rhs = scaled_target[indices]
        constraints = np.r_[
            np.column_stack([local, -np.ones(len(local))]), np.column_stack([-local, -np.ones(len(local))])
        ]
        bound_rhs = np.r_[rhs, -rhs]
        if positive_floor is not None:
            constraints = np.r_[constraints, np.column_stack([-coefficient_map, np.zeros(len(nominal))])]
            bound_rhs = np.r_[bound_rhs, np.full(len(nominal), 1.0 - positive_floor)]
        objective = np.r_[np.zeros(len(nominal)), 1.0]
        solution = linprog(
            objective,
            A_ub=constraints,
            b_ub=bound_rhs,
            bounds=[(None, None)] * len(nominal) + [(0, None)],
            method="highs",
            options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        coordinates = solution.x[:-1]
        t = coefficient_map @ coordinates
        c = nominal * t
        remaining = target - (powers @ c) / kernel
        predicted = scaled_target - basis @ coordinates
        predicted_max = float(max(abs(predicted)))
        iterations.append(
            dict(
                iteration=iteration,
                constraints_lags=len(indices),
                lp_objective_relative=float(solution.x[-1] * target_scale),
                full_grid_predicted_max=float(predicted_max * target_scale),
                stored_coefficients_full_grid_max=float(max(abs(remaining))),
                worst_lag=int(lag[np.argmax(abs(remaining))]),
            )
        )
        if predicted_max <= solution.x[-1] + 2e-6:
            break
        peaks = find_peaks(abs(predicted))[0]
        peaks = peaks[np.argsort(abs(predicted[peaks]))[-100:]]
        indices = np.unique(np.r_[indices, peaks, 0, len(lag) - 1])
    else:
        raise RuntimeError("Minimax exchange did not converge within 12 kernel-only scans")
    return c, remaining, iterations


def fit_bank(source, alpha=0.6):
    nominal = np.asarray(source["weights"], float)
    rho = np.asarray(source["rho"], float)
    recent, horizon = int(source["recent"]), int(source["horizon"])
    assert recent == 8 and horizon == 65536 and len(nominal) == 50
    lag = np.arange(recent + 1, horizon + 1)
    kernel = stable_kernel(lag, alpha)
    powers = rho[None, :] ** (lag - recent - 1)[:, None]
    nominal_approx = powers @ nominal
    target = (kernel - nominal_approx) / kernel
    # c_j=b_j*t_j equalizes columns while preserving exactly the same poles.
    design = (powers * nominal) / kernel[:, None]
    U, S, Vt = svd(design, full_matrices=False, lapack_driver="gesdd")
    comparisons = []
    for density_power in (0.0, 0.5, 0.75):
        scale = lag.astype(float) ** (-density_power)
        t, _, rank, s = lstsq(design * scale[:, None], target * scale, cond=1e-13, lapack_driver="gelsd")
        c = nominal * t
        err = target - (powers @ c) / kernel
        comparisons.append(
            dict(
                method="relative_least_squares",
                density_power=density_power,
                effective_rank=int(rank),
                condition_number=float(s[0] / s[-1]),
                maximum_relative_residual=float(max(abs(err))),
                worst_lag=int(lag[np.argmax(abs(err))]),
                coefficient_l1=float(sum(abs(c))),
            )
        )
    c, remaining, iterations = minimax_exchange(U, S, Vt, lag, powers, kernel, nominal, target)
    # Exact and floating evaluation can both show cancellation in sum(c*rho^m); enlarge the scanned residual.
    cancellation_ratio = (powers @ abs(c)) / kernel
    scan_max = float(max(abs(remaining)))
    peaks = find_peaks(abs(remaining))[0]
    peaks = peaks[np.argsort(abs(remaining[peaks]))[-50:]]
    check_indices = np.unique(
        np.clip(
            np.r_[
                peaks - 1,
                peaks,
                peaks + 1,
                np.arange(16),
                np.rint(np.geomspace(1, len(lag), 24)).astype(int) - 1,
                np.argmax(abs(target)),
                np.argmax(abs(remaining)),
                len(lag) - 1,
            ],
            0,
            len(lag) - 1,
        )
    )
    checks = [decimal_check(int(lag[i]), alpha, recent, nominal, c, rho) for i in check_indices]
    decimal_max = max(abs(float(s["remaining_relative_defect"])) for s in checks)
    sample_scan_discrepancy = max(
        abs(float(s["remaining_relative_defect"]) - remaining[i]) for s, i in zip(checks, check_indices)
    )
    # Padding: 64 eps times the absolute-sum scale, at least 1e-12.
    padding = max(1e-12, 64 * np.finfo(float).eps * (1 + float(max(cancellation_ratio))))
    epsilon = float(np.nextafter(max(scan_max, decimal_max) + padding, np.inf))
    if not epsilon < source["epsilon"]:
        raise RuntimeError("No padded finite-grid improvement; no bank emitted")
    if sample_scan_discrepancy > padding:
        raise RuntimeError("Decimal probe differs from scan beyond numerical padding")
    bank = dict(
        schema="ecg_signed_defect_bank_v1",
        role="signed_kernel_defect",
        polarity="true_minus_nominal",
        source_manifest="protocol/frozen_adaptive_v4.json",
        source_bank="banks/64",
        alpha=alpha,
        recent=recent,
        horizon=horizon,
        nominal_rank_label=source["rank"],
        active_modes=len(c),
        weights=c.tolist(),
        rho=rho.tolist(),
        nominal_weights=nominal.tolist(),
        epsilon=epsilon,
        epsilon_reference="absolute residual divided by true discrete kernel",
        nominal_epsilon_stored=source["epsilon"],
        formula="dhat(lag)=sum(weights[j]*rho[j]**(lag-recent-1)); lag>recent; exact defect=0 for lag<=recent",
        intended_use="Add q*sum(c_j*signed_nominal_trace_j) to the center of the reference-voltage interval; preserve original nominal candidate trajectory.",
        approximation_scope="Finite integer lags 1..65536 only; lag1..8 have exactly zero defect. Not a directed-rounding certificate.",
        validation=dict(
            scan_lags=len(lag),
            maximum_relative_residual=scan_max,
            worst_lag=int(lag[np.argmax(abs(remaining))]),
            decimal_probe_count=len(checks),
            decimal_probe_maximum=decimal_max,
            decimal_scan_max_discrepancy=sample_scan_discrepancy,
            relative_padding=padding,
            padding_rule="max(1e-12,64*machine_eps*(1+max(sum(abs(c)*rho^m)/k)))",
            improvement_factor=float(source["epsilon"] / epsilon),
            original_scan_maximum=float(max(abs(target))),
        ),
        conditioning=dict(
            column_scaling="c_j=b_j*t_j; orthonormal full-grid SVD coordinates",
            scaled_design_condition_number=float(S[0] / S[-1]),
            singular_values=S.tolist(),
            effective_rank=len(S),
            largest_abs_coefficient=float(max(abs(c))),
            coefficient_l1=float(sum(abs(c))),
            positive_coefficients=int(sum(c > 0)),
            negative_coefficients=int(sum(c < 0)),
            maximum_abs_c_over_b=float(max(abs(c / nominal))),
            maximum_pointwise_absolute_sum_over_kernel=float(max(cancellation_ratio)),
            infinite_absolute_coefficient_mass=float(sum(abs(c) / (1 - rho))),
            infinite_signed_mass=float(sum(c / (1 - rho))),
            finite_horizon_signed_mass=float(
                sum(c * (-np.expm1((horizon - recent) * np.log(rho))) / (1 - rho))
            ),
        ),
        fit=dict(
            method="relative Chebyshev minimax exchange in fixed full-rank SVD basis",
            convergence_tolerance_scaled=2e-6,
            iterations=iterations,
            least_squares_comparisons=comparisons,
        ),
        decimal_probes=checks,
    )
    # The corrected bank may be signed and cannot serve as a positive envelope fit;
    # fit a separate nonnegative bank on the same poles.
    corrected = nominal + c
    bank["corrected_nominal_positive"] = bool(np.all(corrected > 0))
    bank["corrected_nominal_nonpositive_count"] = int(np.count_nonzero(corrected <= 0))
    bank["refitted_fit"] = None
    positive_c, positive_remaining, positive_iterations = minimax_exchange(
        U, S, Vt, lag, powers, kernel, nominal, target, positive_floor=1e-6
    )
    positive_b = nominal + positive_c
    if not np.all(positive_b > 0):
        raise RuntimeError("Positivity-constrained stored weights are not positive")
    refit_remaining = (kernel - powers @ positive_b) / kernel
    positive_peaks = find_peaks(abs(refit_remaining))[0]
    positive_peaks = positive_peaks[np.argsort(abs(refit_remaining[positive_peaks]))[-40:]]
    positive_indices = np.unique(
        np.clip(
            np.r_[
                positive_peaks - 1,
                positive_peaks,
                positive_peaks + 1,
                np.arange(16),
                np.argmax(abs(refit_remaining)),
                len(lag) - 1,
            ],
            0,
            len(lag) - 1,
        )
    )
    positive_checks = [
        decimal_check(int(lag[i]), alpha, recent, nominal, positive_c, rho) for i in positive_indices
    ]
    refit_checks = [
        decimal_check(int(lag[i]), alpha, recent, positive_b, np.zeros(len(rho)), rho)
        for i in positive_indices
    ]
    positive_decimal_max = max(
        abs(float(s["remaining_relative_defect"])) for s in positive_checks + refit_checks
    )
    positive_cancel = float(max((powers @ abs(positive_c)) / kernel))
    positive_padding = max(1e-12, 64 * np.finfo(float).eps * (1 + positive_cancel))
    positive_scan_max = float(max(max(abs(positive_remaining)), max(abs(refit_remaining))))
    positive_epsilon = float(
        np.nextafter(max(positive_scan_max, positive_decimal_max) + positive_padding, np.inf)
    )
    positive_validation = dict(
        maximum_relative_residual=positive_scan_max,
        refitted_stored_weights_scan_max=float(max(abs(refit_remaining))),
        refitted_worst_lag=int(lag[np.argmax(abs(refit_remaining))]),
        decimal_probe_count=len(positive_checks) + len(refit_checks),
        decimal_probe_maximum=positive_decimal_max,
        relative_padding=positive_padding,
        separate_vs_refitted_scan_discrepancy=float(max(abs(refit_remaining - positive_remaining))),
        maximum_abs_c_over_b=float(max(abs(positive_c / nominal))),
        maximum_pointwise_absolute_sum_over_kernel=positive_cancel,
        improvement_factor=float(source["epsilon"] / positive_epsilon),
        positivity_floor_relative_to_original=1e-6,
        iterations=positive_iterations,
    )
    bank["positive_defect_bank"] = dict(
        schema="ecg_signed_defect_bank_v1",
        role="signed_kernel_defect",
        polarity="true_minus_nominal",
        alpha=alpha,
        weights=positive_c.tolist(),
        rho=rho.tolist(),
        nominal_weights=nominal.tolist(),
        epsilon=positive_epsilon,
        recent=recent,
        horizon=horizon,
        active_modes=len(rho),
        validation=positive_validation,
        decimal_probes=positive_checks,
    )
    bank["positive_refitted_fit"] = dict(
        weights=positive_b.tolist(),
        rho=rho.tolist(),
        epsilon=positive_epsilon,
        alpha=alpha,
        rank=source["rank"],
        active_modes=len(rho),
        horizon=horizon,
        recent=recent,
        epsilon_reference="relative to true kernel; includes separate-vs-rounded-(b+c) difference",
        validation=positive_validation,
        decimal_probes=refit_checks,
    )
    if bank["corrected_nominal_positive"]:
        # Refers to the unconstrained c, not the nonnegative refit above.
        main_refit_scan = float(max(abs((kernel - powers @ corrected) / kernel)))
        epsilon_refit = float(np.nextafter(max(epsilon, main_refit_scan + padding), np.inf))
        bank["refitted_fit"] = dict(
            weights=corrected.tolist(),
            rho=rho.tolist(),
            epsilon=epsilon_refit,
            alpha=alpha,
            rank=source["rank"],
            active_modes=len(rho),
            recent=recent,
            horizon=horizon,
        )
    return bank


def write_report(path, bank):
    v, c = bank["validation"], bank["conditioning"]
    text = f"""# Fixed-pole signed defect bank

Built on 2026-12-03 from the frozen rank64 nominal bank. No ECG record data,
new poles, nominal-trajectory changes, old-manifest edits, or server access.

The signed defect is `d_l=k_l-khat_l`. We fit
`dhat_l=sum(c_j*rho_j**(l-9))` for integer lags 9..65536, and use exactly zero
defect at lags 1..8. All 50 frozen rho values are retained in their existing
order, so `sum(c_j*signed_trace_j)` shares the nominal trace array.

The padded remaining relative defect is **{bank['epsilon']:.16g}**, versus the
stored original epsilon **{bank['nominal_epsilon_stored']:.16g}**: an improvement
factor **{v['improvement_factor']:.4f}**, not an order-of-magnitude reduction.
Full-grid remaining maximum before padding is {v['maximum_relative_residual']:.16g}
at lag {v['worst_lag']}. There are {v['scan_lags']} scanned nonzero-defect lags and
{v['decimal_probe_count']} Decimal probes at 80-digit precision, including the
extreme samples and their neighbors. Decimal/scan disagreement on these probes
is at most {v['decimal_scan_max_discrepancy']:.3g}.

The real discrete kernel is computed using the positive even-binomial series
from `audit_parameter_bank.stable_kernel`; the original cancellation-prone
float64 kernel implementation is not used as truth. Decimal probes evaluate
the original kernel definition and the separate frozen b and c coefficients,
without first rounding b+c.

Relative least squares (uniform, inverse-sqrt-lag, and lag^-0.75 row weights)
was inferior to minimax for the maximum error. SVD coordinates precondition the
fixed 50-column design; exchange only selects constraints from the frozen
integer horizon and scans that whole horizon after every step. No pole is
refitted or added. The full-rank scaled design condition number is
{c['scaled_design_condition_number']:.6g}; this is an ill-conditioned problem.
The method improves the measured bank, but is not presented as a certified
proof of the globally optimal minimax value.

Coefficient max absolute value: {c['largest_abs_coefficient']:.9g}; L1 norm:
{c['coefficient_l1']:.9g}; positive/negative counts:
{c['positive_coefficients']}/{c['negative_coefficients']}. The largest |c_j/b_j|
is {c['maximum_abs_c_over_b']:.6g}. The largest pointwise
`sum(abs(c_j)*rho_j**m)/k_l` is {c['maximum_pointwise_absolute_sum_over_kernel']:.6g},
so the small signed defect results from cancellation across modes. This
conditioning and the signed sum need to remain visible in downstream numeric
checks; the defect weights must not be treated as a positive envelope bank.

An explicit relative padding of {v['relative_padding']:.6g} is added:
`max(1e-12,64*machine_eps*(1+maximum_pointwise_absolute_sum_over_kernel))`, then
the final scalar epsilon is rounded upward by one float64 ulp. This is a
heuristic numeric allowance backed by the Decimal probes; the scan, padding,
BLAS/power arithmetic, and solver as a whole are **not** directed-rounding
interval certificates. No infinite-horizon bound is claimed. In particular,
the infinite signed coefficient mass is {c['infinite_signed_mass']:.6g}, while
the finite-horizon signed mass is {c['finite_horizon_signed_mass']:.6g}; extrapolating
these fixed-horizon coefficients beyond lag65536 is inappropriate.

Use `protocol/signed_defect_bank_v1.json`: `weights` contains signed c, `rho`
contains the unchanged nominal poles, `epsilon` bounds the numerically scanned
remaining residual relative to true k. `nominal_weights` supports an exact
compatibility check; `recent=8` and `horizon=65536` must match. JSON also contains
fit iterations, conditioning, padding, and all Decimal probe values.

For integration, let the frozen nominal pre-voltage be vhat and nominal signed
trace be z. Keep candidate `spike=(vhat>=theta)` and its original reset state.
Use `Delta=q*sum(c*z)` to center a reference-voltage interval at `vhat+Delta`,
with the propagated state-error radius plus the remaining defect allowance.
For a positive nominal magnitude trace A, a valid real-arithmetic conversion
of `epsD*sum(k_l*abs(uhat))` is
`epsD*A/(1-epsK)`, using the original nominal epsK for this conversion.
Reset-image and reference-spike tests must use this displaced interval and the
unchanged candidate reset center. Merely replacing epsK by epsD in the old
interval centered at vhat would omit the signed correction and is invalid.

The primary b+c has {bank['corrected_nominal_nonpositive_count']} nonpositive
weights, so `refitted_fit` is null and must not be passed to the standard
positive-bank backend. A separate positivity-constrained fixed-pole minimax fit
is provided as `positive_refitted_fit`, with a matching signed correction in
`positive_defect_bank`. Its epsilon is
{bank['positive_refitted_fit']['epsilon']:.16g}, improving the original by
{bank['positive_refitted_fit']['validation']['improvement_factor']:.4f} times.
The positivity constraint is b+c>=1e-6*b, and all stored refitted weights are
positive. The shared epsilon is verified against both the separate b/c sum and
the actual stored float64 b+c weights, so the refit baseline includes addition
rounding. Both variants have separate Decimal probes and full-grid scans.
This offers a controlled same-coefficient correction-versus-positive-refit
comparison without pretending the strongest unconstrained bank is positive.

Reproduce: `python code/build_signed_defect_bank.py`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "protocol/signed_defect_bank_v1.json")
    ap.add_argument("--report", type=Path, default=ROOT / "results/signed_defect_bank.md")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text())
    bank = fit_bank(manifest["banks"]["64"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bank, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(args.report, bank)
    print(
        json.dumps(
            dict(
                output=str(args.out),
                epsilon=bank["epsilon"],
                validation=bank["validation"],
                coefficient_max=bank["conditioning"]["largest_abs_coefficient"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
