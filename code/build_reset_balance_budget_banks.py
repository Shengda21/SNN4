"""Fit the catalogue of nonnegative sum-of-exponentials banks for each memory cap (protocol/reset_balance_budget_banks.json)."""

from __future__ import annotations
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.linalg import svd
from scipy.optimize import nnls, linprog
from scipy.signal import find_peaks
from audit_parameter_bank import stable_kernel, decimal_sample

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "protocol/reset_balance_budget_builder_policy.json"
DEFAULT_OUT = ROOT / "protocol/reset_balance_budget_banks.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write a unique temporary file and replace, so an interrupted write keeps the last checkpoint.
    temporary = path.with_name(path.name + f".{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(50):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def required_caps(policy):
    caps = set()
    c = policy["bytes"]
    for budget in policy["budgets"]:
        for L in policy["error_modes"]:
            for extra in (0, c["balance_extra"]):
                caps.add(
                    (budget - c["fullfine_fixed"] - c["fullfine_per_L"] * L - extra) // c["fullfine_per_K"]
                )
        for G in (32, 64):
            caps.add((budget - c[f"uniform_g{G}_fixed"]) // c[f"uniform_g{G}_per_K"])
    return sorted(caps)


def audit_positive(weights, rho, policy, bank_id, *, source_epsilon=None, source=None, fit_info=None):
    weights = np.asarray(weights, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    if weights.ndim != 1 or rho.shape != weights.shape or not len(weights):
        raise ValueError("Invalid coefficient shape")
    if (
        not np.all(np.isfinite(weights))
        or not np.all(np.isfinite(rho))
        or np.any(weights < 0)
        or np.any((rho <= 0) | (rho >= 1))
    ):
        raise ValueError("Positive finite weights and interior poles required")
    allocated = len(weights)
    keep = weights != 0.0
    weights = weights[keep]
    rho = rho[keep]
    if not len(weights):
        raise ValueError("All coefficients zero")
    recent = policy["recent"]
    H = policy["horizon"]
    alpha = policy["alpha"]
    lag = np.arange(recent + 1, H + 1)
    kernel = stable_kernel(lag, alpha)
    powers = rho[None, :] ** (lag - recent - 1)[:, None]
    approx = powers @ weights
    signed = (approx - kernel) / kernel
    absolute = np.abs(signed)
    scan = float(np.max(absolute))
    worst = int(np.argmax(absolute))
    extrema = find_peaks(absolute)[0]
    extrema = extrema[np.argsort(absolute[extrema])[-policy["validation"]["decimal_top_extrema"] :]]
    picked = np.unique(
        np.clip(
            np.r_[
                extrema - 1,
                extrema,
                extrema + 1,
                worst - 1,
                worst,
                worst + 1,
                np.arange(4),
                len(lag) - 1,
                np.rint(np.geomspace(1, len(lag), policy["validation"]["decimal_geometric_probes"])).astype(
                    int
                )
                - 1,
            ],
            0,
            len(lag) - 1,
        )
    )
    probes = [decimal_sample(int(lag[i]), alpha, weights.tolist(), rho.tolist(), recent) for i in picked]
    decimal_max = max(abs(float(p["signed_relative_residual_decimal"])) for p in probes)
    discrepancy = max(
        abs(float(p["signed_relative_residual_decimal"]) - signed[i]) for p, i in zip(probes, picked)
    )
    ratio = float(np.max(approx / kernel))
    padding = max(1e-12, 64 * np.finfo(float).eps * (1.0 + ratio))
    if discrepancy > padding:
        raise RuntimeError(f"Decimal disagreement {discrepancy} exceeds padding {padding}")
    runtime = float(np.nextafter(max(scan, decimal_max) + padding, np.inf))
    if source_epsilon is not None:
        runtime = max(runtime, float(source_epsilon))
    if not runtime < 1.0:
        raise ValueError(f"Relative epsilon >=1: {runtime}")
    bank = dict(
        id=bank_id,
        weights=weights.tolist(),
        rho=rho.tolist(),
        epsilon=runtime,
        alpha=alpha,
        recent=recent,
        horizon=H,
        rank=allocated,
        active_modes=len(weights),
        source=source,
        fit_info=fit_info or {},
        epsilon_reference="Absolute residual divided by true discrete kernel; finite integer horizon.",
        validation=dict(
            scan_lags=len(lag),
            scan_epsilon=scan,
            worst_lag=int(lag[worst]),
            decimal_probe_count=len(probes),
            decimal_probe_maximum=decimal_max,
            decimal_scan_max_discrepancy=discrepancy,
            padding=padding,
            source_epsilon=source_epsilon,
            allocated_modes=allocated,
            exact_zero_modes_removed=int(allocated - len(weights)),
            coefficient_l1=float(weights.sum()),
            maximum_pointwise_absolute_sum_over_kernel=ratio,
            scope="Float64 exhaustive scan and 80-digit probes, not formal interval arithmetic.",
        ),
        decimal_probes=probes,
    )
    return bank


def fit_nominal(cap, rule, policy):
    """Fit two candidates on the cap's fixed poles; exact zeros may be pruned."""
    W = policy["recent"]
    H = policy["horizon"]
    alpha = policy["alpha"]
    f = policy["fitting"]
    maximum = max(1.0, 10.0 / (W + 1)) if rule["id"] == "canonical" else 1.0
    rates = np.geomspace(rule["minimum_rate_factor"] / H, maximum, cap)
    rho = np.exp(-rates)
    lag = np.arange(W + 1, H + 1)
    kernel = stable_kernel(lag, alpha)
    powers = rho[None, :] ** (lag - W - 1)[:, None]
    design = powers / kernel[:, None]
    sample_lags = np.unique(
        np.r_[
            np.arange(W + 1, min(H + 1, W + 1 + f["training_dense_initial_lags"])),
            np.rint(np.geomspace(W + 1, H, f["training_log_samples"])).astype(int),
        ]
    )
    train = sample_lags - W - 1
    column_scale = 1.0 / np.max(design, axis=0)
    relative = design * column_scale[None, :]
    coefficients, _ = nnls(relative[train], np.ones(len(train)), maxiter=f["nnls_maxiter_factor"] * cap)
    initial = coefficients * column_scale
    yield (
        "nnls",
        initial,
        rho,
        dict(
            method="relative NNLS",
            Kcap=cap,
            rule=rule["id"],
            training_lags=len(train),
            minimum_rate=float(rates[0]),
            maximum_rate=float(rates[-1]),
        ),
    )
    # SVD preconditioning on the kernel training grid; directions below the cutoff are dropped.
    U, S, Vt = svd(relative[train], full_matrices=False, lapack_driver="gesdd")
    resolved = S > S[0] * f["minimax_svd_rcond"]
    rank = int(np.count_nonzero(resolved))
    target = 1.0 - design @ initial
    target_scale = float(np.max(np.abs(target)))
    if not target_scale > 1e-15:
        yield (
            "minimax",
            initial.copy(),
            rho,
            dict(
                method="positive minimax exchange",
                Kcap=cap,
                rule=rule["id"],
                status="initial at numerical floor",
                resolved_rank=rank,
                iterations=[],
            ),
        )
        return
    coefficient_map = (Vt[resolved].T / S[resolved][None, :]) * (target_scale * np.sqrt(len(train)))
    weights_map = column_scale[:, None] * coefficient_map
    indices = np.unique(np.r_[train, 0, len(lag) - 1])
    best = initial.copy()
    best_error = target_scale
    iterations = []
    status = "exchange_limit"
    for it in range(f["minimax_max_exchanges"]):
        local = (design[indices] @ weights_map) / target_scale
        rhs = target[indices] / target_scale
        constraints = np.r_[
            np.column_stack([local, -np.ones(len(indices))]),
            np.column_stack([-local, -np.ones(len(indices))]),
            np.column_stack([-coefficient_map, np.zeros(cap)]),
        ]
        bound_rhs = np.r_[rhs, -rhs, coefficients]
        objective = np.r_[np.zeros(rank), 1.0]
        result = linprog(
            objective,
            A_ub=constraints,
            b_ub=bound_rhs,
            bounds=[(None, None)] * rank + [(0, None)],
            method="highs",
            options={
                "time_limit": f["lp_time_limit_seconds"],
                "primal_feasibility_tolerance": f["lp_primal_tolerance"],
                "dual_feasibility_tolerance": f["lp_dual_tolerance"],
            },
        )
        if not result.success:
            status = "LP_failed: " + result.message
            iterations.append(dict(iteration=it, status=status))
            break
        raw = initial + weights_map @ result.x[:-1]
        # Clip the LP solution to nonnegative weights; the stored weights are rescanned below.
        candidate = np.maximum(raw, 0.0)
        residual = 1.0 - design @ candidate
        maximum_error = float(np.max(np.abs(residual)))
        predicted = target - design @ (weights_map @ result.x[:-1])
        predicted_max = float(np.max(np.abs(predicted)))
        objective_error = float(result.x[-1] * target_scale)
        iterations.append(
            dict(
                iteration=it,
                constraint_lags=len(indices),
                lp_objective=objective_error,
                scan_epsilon=maximum_error,
                predicted_scan_epsilon=predicted_max,
                projected_negative_count=int(np.count_nonzero(raw < 0)),
                max_projection=float(max(0.0, -float(raw.min()))),
                worst_lag=int(lag[np.argmax(np.abs(residual))]),
            )
        )
        if maximum_error < best_error:
            best = candidate
            best_error = maximum_error
        stop = max(f["minimax_absolute_stop"], f["minimax_scaled_stop"] * target_scale)
        if predicted_max <= objective_error + stop:
            status = "converged"
            break
        peaks = find_peaks(np.abs(predicted))[0]
        peaks = peaks[np.argsort(np.abs(predicted[peaks]))[-f["minimax_extrema_per_exchange"] :]]
        indices = np.unique(np.r_[indices, peaks, np.argmax(np.abs(predicted)), 0, len(lag) - 1])
    yield (
        "minimax",
        best,
        rho,
        dict(
            method="positive minimax exchange in resolved SVD coordinates",
            Kcap=cap,
            rule=rule["id"],
            resolved_rank=rank,
            svd_rcond=f["minimax_svd_rcond"],
            scaled_design_condition_number=float(S[0] / S[-1]),
            resolved_condition_number=float(S[0] / S[resolved][-1]),
            minimum_rate=float(rates[0]),
            maximum_rate=float(rates[-1]),
            initial_nnls_scan_epsilon=target_scale,
            best_scan_epsilon=best_error,
            status=status,
            iterations=iterations,
        ),
    )


def load_error_banks(manifest, policy):
    result = {}
    for L in policy["error_modes"]:
        label = policy["error_source_labels"][str(L)]
        bank = dict(manifest["error_banks"][label])
        if len(bank["weights"]) != L or any(float(w) <= 0 for w in bank["weights"]):
            raise ValueError("Frozen error-bank active count mismatch")
        bank.update(
            id=f"frozen_error_l{L}",
            active_modes=L,
            alpha=policy["alpha"],
            epsilon=float(bank["epsilon"]) + policy["error_epsilon_addition"],
            source=f"frozen_adaptive_v4/error_banks/{label}",
        )
        result[str(L)] = bank
    return result


def assemble(policy, banks, error_banks, metrics, done):
    q0 = policy["h"] ** (-policy["alpha"]) / math.gamma(2.0 - policy["alpha"])
    q = q0 / (q0 + policy["leak"])
    c = policy["bytes"]
    caps = required_caps(policy)
    selection = {}
    for cap in caps:
        eligible = [k for k, b in banks.items() if b["active_modes"] <= cap]
        if not eligible:
            continue
        winner = min(eligible, key=lambda k: (banks[k]["epsilon"], banks[k]["active_modes"], k))
        selection[str(cap)] = dict(
            bank_id=winner,
            epsilon=banks[winner]["epsilon"],
            active_modes=banks[winner]["active_modes"],
            eligible_bank_ids=sorted(eligible),
        )

    def full_config(B, L, method, bank_id=None):
        extra = c["balance_extra"] if method == "balance" else 0
        cap = (B - c["fullfine_fixed"] - c["fullfine_per_L"] * L - extra) // c["fullfine_per_K"]
        bid = bank_id if bank_id is not None else selection[str(cap)]["bank_id"]
        bank = banks[bid]
        error = error_banks[str(L)]
        K = bank["active_modes"]
        base = c["fullfine_fixed"] + c["fullfine_per_K"] * K + c["fullfine_per_L"] * L
        eps = bank["epsilon"]
        ee = error["epsilon"]
        if not (0 <= eps < 1 and 0 <= ee < 1 - q):
            raise ValueError("Invalid contractive surrogate bank")
        surrogate = eps / (1 - eps) / (1 - q / (1 - ee))
        eligible = []
        if base <= B:
            eligible.append("baseline")
        if base + c["balance_extra"] <= B:
            eligible.append("balance")
        if method == "anchor":
            eligible.append("anchor")
        return dict(
            id=f"b{B}_{method}_e{L}_cap{cap}__{bid}",
            run_id=f"fullfine__{bid}__e{L}__g32",
            budget_bytes=B,
            method="full_fine" if method in ("baseline", "anchor") else "balance",
            nominal_bank_id=bid,
            error_bank_id=str(L),
            groups=32,
            Kcap=cap,
            K=K,
            L=L,
            base_numeric_bytes=base,
            numeric_bytes=base + extra,
            epsilon=eps,
            error_epsilon=ee,
            surrogate=float(surrogate),
            eligible_arms=eligible,
        )

    result = {}
    for B in policy["budgets"]:
        if not all(
            str((B - c["fullfine_fixed"] - c["fullfine_per_L"] * L - e) // c["fullfine_per_K"]) in selection
            for L in policy["error_modes"]
            for e in (0, c["balance_extra"])
        ):
            continue
        left = [full_config(B, L, "baseline") for L in policy["error_modes"]]
        right = [full_config(B, L, "balance") for L in policy["error_modes"]]
        order = lambda a: (a["surrogate"], a["numeric_bytes"], a["L"], a["nominal_bank_id"])
        row = dict(
            baseline=min(left, key=order),
            balance=min(right, key=order),
            baseline_sensitivity=left,
            balance_sensitivity=right,
        )
        for G in (32, 64):
            cap = (B - c[f"uniform_g{G}_fixed"]) // c[f"uniform_g{G}_per_K"]
            if str(cap) not in selection:
                continue
            bid = selection[str(cap)]["bank_id"]
            bank = banks[bid]
            K = bank["active_modes"]
            row[f"uniform_g{G}"] = dict(
                id=f"b{B}_uniform_g{G}_cap{cap}__{bid}",
                run_id=f"uniform__{bid}__g{G}",
                budget_bytes=B,
                method="uniform",
                nominal_bank_id=bid,
                error_bank_id=None,
                groups=G,
                Kcap=cap,
                K=K,
                L=0,
                numeric_bytes=c[f"uniform_g{G}_fixed"] + c[f"uniform_g{G}_per_K"] * K,
                epsilon=bank["epsilon"],
                error_epsilon=None,
                surrogate=None,
                eligible_arms=[f"uniform_g{G}"],
            )
        row["anchor"] = full_config(B, 14, "anchor", "legacy_positive_refit") if B == 65536 else None
        result[str(B)] = row
    expected = {f'{cap}:{r["id"]}' for cap in caps for r in policy["pole_rules"]}
    return dict(
        schema="reset_balance_budget_banks_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        complete=(
            expected <= set(done)
            and all(str(k) in selection for k in caps)
            and len(result) == len(policy["budgets"])
        ),
        policy=policy,
        q=float(q),
        required_Kcaps=caps,
        completed_fit_pairs=sorted(done),
        nominal_banks=banks,
        error_banks=error_banks,
        cap_selection=selection,
        budgets=result,
        candidate_metrics=metrics,
        scope="Kernel-only finite-integer-horizon fitting and numerical audits. No ECG-driven selection; not a formal interval certificate.",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--policy", type=Path, default=POLICY_PATH)
    ap.add_argument(
        "--caps",
        type=int,
        nargs="+",
        help="Subset for smoke/chunk runs; complete remains false until all caps/rules exist.",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        help="Resume banks/fit-pairs from this output or checkpoint; policy must match exactly.",
    )
    args = ap.parse_args()
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    allowed = required_caps(policy)
    caps = allowed if args.caps is None else sorted(set(args.caps))
    if any(k not in allowed for k in caps):
        raise ValueError(f"Caps must be among {allowed}")
    manifest = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text(encoding="utf-8"))
    legacy = json.loads((ROOT / "protocol/signed_defect_bank_v1.json").read_text(encoding="utf-8"))
    error_banks = load_error_banks(manifest, policy)
    banks = {}
    metrics = []
    done = []
    if args.resume:
        saved = json.loads(args.resume.read_text(encoding="utf-8"))
        if saved["policy"] != policy:
            raise ValueError("Resume policy differs")
        banks = saved["nominal_banks"]
        metrics = saved["candidate_metrics"]
        done = saved["completed_fit_pairs"]
    else:
        for label, source in manifest["banks"].items():
            bid = f"frozen_r{label}"
            start = time.perf_counter()
            banks[bid] = audit_positive(
                source["weights"],
                source["rho"],
                policy,
                bid,
                source_epsilon=source["epsilon"],
                source=f"frozen_adaptive_v4/banks/{label}",
            )
            metrics.append(
                dict(
                    bank_id=bid,
                    status="accepted",
                    kind="fallback",
                    epsilon=banks[bid]["epsilon"],
                    active_modes=banks[bid]["active_modes"],
                    elapsed_seconds=time.perf_counter() - start,
                )
            )
        source = legacy["positive_refitted_fit"]
        bid = "legacy_positive_refit"
        start = time.perf_counter()
        banks[bid] = audit_positive(
            source["weights"],
            source["rho"],
            policy,
            bid,
            source_epsilon=source["epsilon"],
            source="signed_defect_bank_v1/positive_refitted_fit",
        )
        metrics.append(
            dict(
                bank_id=bid,
                status="accepted",
                kind="fallback",
                epsilon=banks[bid]["epsilon"],
                active_modes=banks[bid]["active_modes"],
                elapsed_seconds=time.perf_counter() - start,
            )
        )
    for cap in caps:
        for rule in policy["pole_rules"]:
            pair = f'{cap}:{rule["id"]}'
            if pair in done:
                continue
            started = time.perf_counter()
            try:
                for kind, w, rho, info in fit_nominal(cap, rule, policy):
                    bid = f'fit_k{cap}_{rule["id"]}_{kind}'
                    audit_start = time.perf_counter()
                    try:
                        bank = audit_positive(
                            w, rho, policy, bid, source="new_kernel_only_fit", fit_info=info
                        )
                        banks[bid] = bank
                        metrics.append(
                            dict(
                                bank_id=bid,
                                status="accepted",
                                kind=kind,
                                Kcap=cap,
                                rule=rule["id"],
                                active_modes=bank["active_modes"],
                                epsilon=bank["epsilon"],
                                scan_epsilon=bank["validation"]["scan_epsilon"],
                                audit_seconds=time.perf_counter() - audit_start,
                                fit_info=info,
                            )
                        )
                        print(
                            json.dumps(
                                dict(
                                    Kcap=cap,
                                    rule=rule["id"],
                                    kind=kind,
                                    active_modes=bank["active_modes"],
                                    epsilon=bank["epsilon"],
                                )
                            ),
                            flush=True,
                        )
                    except Exception as exc:
                        metrics.append(
                            dict(
                                bank_id=bid,
                                status="failed_audit",
                                kind=kind,
                                Kcap=cap,
                                rule=rule["id"],
                                error=f"{type(exc).__name__}: {exc}",
                                fit_info=info,
                            )
                        )
            except Exception as exc:
                metrics.append(
                    dict(status="failed_fit", Kcap=cap, rule=rule["id"], error=f"{type(exc).__name__}: {exc}")
                )
                print(
                    json.dumps(dict(Kcap=cap, rule=rule["id"], status="failed_fit", error=str(exc))),
                    flush=True,
                )
            done.append(pair)
            elapsed = time.perf_counter() - started
            metrics.append(
                dict(status="fit_pair_complete", Kcap=cap, rule=rule["id"], elapsed_seconds=elapsed)
            )
            output = assemble(policy, banks, error_banks, metrics, done)
            checkpoint = (
                ROOT
                / "results/reset_balance_budget_builder_checkpoints"
                / f'cap{cap}_{rule["id"]}_{time.time_ns()}.json'
            )
            write_json(checkpoint, output)
            print(
                json.dumps(dict(completed_pair=pair, seconds=elapsed, complete=output["complete"])),
                flush=True,
            )
    output = assemble(policy, banks, error_banks, metrics, done)
    write_json(args.out, output)
    print(
        json.dumps(
            dict(output=str(args.out), complete=output["complete"], banks=len(banks), fit_pairs=len(done))
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
