"""Audit helpers for saved certificate outputs under a memory cap; used by the other check_* scripts."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import json
import math
import multiprocessing
import os
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
from check_reset_balance_results import audit_constant_table, balance_radius, mean3, _load, _unpack, _longest

TOL = 5e-11
ROLES = {
    "baseline": "full_fine_refit",
    "balance": "reset_balance",
    "uniform_g32": "uniform_g32",
    "uniform_g64": "uniform_g64",
    "anchor": "anchor_refit64",
}


def scalar(data, key, default=None):
    return np.asarray(data[key]).item() if key in data else default


class Audit:
    def __init__(self):
        self.checks = []
        self.limits = []

    def require(self, condition, message):
        if not bool(condition):
            raise AssertionError(message)
        self.checks.append(message)

    def close(self, actual, expected, message, atol=TOL, rtol=0.0):
        a, b = np.asarray(actual), np.asarray(expected)
        self.require(a.shape == b.shape, message + ": shape")
        self.require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), message + ": finite")
        gap = float(np.max(abs(a - b), initial=0.0))
        bound = atol + rtol * float(np.max(abs(b), initial=0.0))
        self.require(gap <= bound, message + f": max error {gap:.5g}")
        return gap


@lru_cache(maxsize=8)
def l1_weights(alpha, horizon):
    """L1 weights from a positive series, stable at every lag including 1.

    The 64-term even-binomial expansion has positive terms; truncation at lag >= 2 is below 1e-40 relative.
    """
    beta = 1 - float(alpha)
    ell = np.arange(1, horizon + 1, dtype=float)
    result = np.zeros(horizon)
    if not horizon:
        return result
    result[0] = -2 * np.expm1(-alpha * np.log(2.0))
    if horizon > 1:
        x = ell[1:]
        power = 1 / x**2
        coefficient = beta * (beta - 1) / 2
        total = np.zeros_like(x)
        for r in range(1, 65):
            total += (-2 * coefficient) * power
            coefficient *= ((beta - 2 * r) * (beta - 2 * r - 1)) / ((2 * r + 1) * (2 * r + 2))
            power /= x**2
        result[1:] = x**beta * total
    result.setflags(write=False)
    return result


def check_bank(bank, *, recent, alpha):
    b = np.asarray(bank["weights"], float)
    rho = np.asarray(bank["rho"], float)
    eps = float(bank["epsilon"])
    h = int(bank["horizon"])
    if (
        b.ndim != 1
        or len(b) == 0
        or b.shape != rho.shape
        or not np.all(np.isfinite(b))
        or not np.all(np.isfinite(rho))
        or np.any(b <= 0)
        or np.any((rho < 0) | (rho > 1))
        or not 0 <= eps < 1
        or int(bank["recent"]) != recent
        or h < recent + 1
    ):
        raise AssertionError("Invalid positive bank contract")
    if "alpha" in bank and float(bank["alpha"]) != alpha:
        raise AssertionError("Bank alpha mismatch")
    if "active_modes" in bank and int(bank["active_modes"]) != len(b):
        raise AssertionError("Wrong active-mode label")
    true = l1_weights(alpha, h)[recent:]
    age = np.arange(len(true), dtype=float)
    approx = np.zeros_like(true)
    for weight, pole in zip(b, rho):
        approx += weight * np.power(pole, age)
    relative = abs(approx / true - 1)
    at = int(np.argmax(relative))
    observed = float(relative[at])
    slack = 2e-14
    if observed > eps + slack:
        raise AssertionError(
            f"Bank residual exceeds runtime epsilon at lag {recent+at+1}: {observed} > {eps}"
        )
    return dict(
        active_modes=len(b),
        recent=recent,
        horizon=h,
        epsilon=eps,
        scanned_integer_lags=len(true),
        max_relative_residual=observed,
        worst_lag=recent + at + 1,
        numerical_scan_slack=slack,
        scope="Independent float64 positive-series scan, not a formal rounding certificate",
    )


def soe_sum(values, bank, delay):
    values = np.asarray(values, float)
    delayed = np.zeros_like(values)
    if len(values) > delay:
        delayed[delay:] = values[:-delay]
    result = np.zeros_like(values)
    for weight, pole in zip(bank["weights"], bank["rho"]):
        result += lfilter([float(weight)], [1.0, -float(pole)], delayed, axis=0)
    return result


def storage(family, nominal, error, d, m, groups, augmented=False):
    k = len(nominal["weights"])
    w = int(nominal["recent"])
    l = 0 if error is None else len(error["weights"])
    if family == "full_fine":
        state = 8 * (2 * k * d + l * d + w * d + d + 3 * m)
        kernel = 8 * (w + 2 * k + 2 * l + m)
        if augmented:
            state += 8 * groups
            kernel += 16 * m
    elif family == "uniform":
        state = 8 * ((k + w) * d + 2 * d + 3 * m + k * groups + 2 * groups + d)
        kernel = 8 * (w + 2 * k + m)
        if augmented:
            raise AssertionError("Uniform B2 was not specified")
    else:
        raise AssertionError("Unknown method family")
    return dict(
        state_bytes=state,
        kernel_bytes=kernel,
        numeric_bytes=state + kernel + 96,
        extra_bytes=8 * (groups + 2 * m) if augmented else 0,
    )


def context(model, features, reference):
    alpha, h, leak, theta, threshold = (
        float(model[k]) for k in ("alpha", "h", "leak", "threshold", "probability_threshold")
    )
    gh = h ** (-alpha) / math.gamma(2 - alpha)
    q = gh / (gh + leak)
    standard = np.clip((features["X"] - model["mean"]) / model["scale"], -5.0, 5.0)
    immediate = 0.40 + 0.65 * np.tanh(standard @ model["W"] + model["projection_bias"])
    common = standard @ model["common_weights"]
    decay = np.exp(-h / np.asarray(model["taus"], float))
    m = len(decay)
    d = immediate.shape[1]
    mask = np.asarray(features["mask"], bool) & np.isin(features["y"], [0, 1])
    return dict(
        model=model,
        features=features,
        reference=reference,
        alpha=alpha,
        h=h,
        q=q,
        theta=theta,
        threshold=threshold,
        decay=decay,
        head=np.asarray(model["head"]).reshape(d, m),
        d=d,
        m=m,
        immediate=immediate,
        common=common,
        mask=mask,
    )


def internal_mask(data, n, d):
    if "certified" in data:
        return np.asarray(data["certified"], bool)
    if "internal_certified_packed" not in data:
        raise AssertionError("Missing full internal mask")
    return (
        np.unpackbits(data["internal_certified_packed"], bitorder="little")[: n * d]
        .reshape(n, d)
        .astype(bool)
    )


def replay_voltage_from_spikes(spikes, nominal, c):
    """Linear voltage replay given the saved spikes."""
    n, d = spikes.shape
    k = len(nominal["weights"])
    w = int(nominal["recent"])
    b = np.asarray(nominal["weights"])
    rho = np.asarray(nominal["rho"])
    weights = l1_weights(c["alpha"], w)
    state = np.zeros((k, d))
    ring = np.zeros((w, d))
    v = np.zeros((n, d))
    for t in range(n):
        near = np.zeros(d)
        for lag in range(1, min(t, w) + 1):
            near += weights[lag - 1] * ring[(t - lag) % w]
        v[t] = c["q"] * (near + b @ state) + c["immediate"][t]
        post = v[t] - c["theta"] * spikes[t]
        old = ring[t % w].copy() if t >= w else np.zeros(d)
        state *= rho[:, None]
        state += old[None, :]
        ring[t % w] = post
    return v


def readout(spikes, known, c):
    lower = np.where(known, spikes, 0.0)
    upper = np.where(known, spikes, 1.0)
    z = np.full(len(spikes), float(c["model"]["bias"])) + c["common"]
    lo = z.copy()
    hi = z.copy()
    for m, rho in enumerate(c["decay"]):
        head = c["head"][:, m]
        positive = np.maximum(head, 0)
        negative = np.minimum(head, 0)
        z += lfilter([1 - rho], [1.0, -rho], spikes @ head)
        lo += lfilter([1 - rho], [1.0, -rho], lower @ positive + upper @ negative)
        hi += lfilter([1 - rho], [1.0, -rho], upper @ positive + lower @ negative)
    return z, lo, hi


def reset_radius(voltage, bound, theta, known):
    post = voltage - theta * (voltage >= theta)
    lo = np.minimum(voltage - bound, 0.0)
    hi = np.maximum(theta, voltage + bound - theta)
    radius = np.maximum(abs(lo - post), abs(hi - post))
    padding = 8 * np.finfo(float).eps * (1 + abs(voltage) + bound + theta + abs(post))
    return np.where(known, bound, np.minimum(bound + theta, radius + padding))


def output_metrics(cert, zlo, zhi, slo, shi, c, alarm, oldcert, after, unknown_count, first):
    mask = c["mask"]
    n = len(mask)
    ref = c["reference"]
    refz = np.asarray(ref["logit"])
    refs = mean3(expit(refz))
    refalarm = np.asarray(ref.get("alarm", refs >= c["threshold"]), bool)
    excessz = float(max(0.0, np.max(zlo - refz), np.max(refz - zhi)))
    excesss = float(max(0.0, np.max(slo - refs), np.max(refs - shi)))
    violations = int(
        np.sum((zlo > refz + TOL) | (zhi < refz - TOL) | (slo > refs + TOL) | (shi < refs - TOL))
    )
    return dict(
        frames=n,
        scored_frames=int(mask.sum()),
        certified_scored=int(np.sum(cert & mask)),
        coverage=float(np.mean(cert[mask])),
        all_frame_coverage=float(np.mean(cert)),
        uncertain_events=unknown_count,
        first_unknown=first,
        after_unknown_scored_frames=int(np.sum(after & mask)),
        certified_after_unknown_scored=int(np.sum(cert & after & mask)),
        newly_recovered=int(np.sum(~oldcert & cert & after & mask)),
        gained_certifications=int(np.sum(~oldcert & cert & mask)),
        lost_certifications=int(np.sum(oldcert & ~cert)),
        longest_unknown_seconds=_longest(cert, mask, c["h"]),
        wrong_certified=int(np.sum(cert & (alarm != refalarm))),
        max_logit_excess=excessz,
        max_score_excess=excesss,
        violations_beyond_slack=violations,
        max_logit_width=float(np.max(zhi - zlo)),
        max_score_width=float(np.max(shi - slo)),
    )


def audit_artifact(path, run, nominal, error, c):
    a = Audit()
    r = _load(path)
    spikes = _unpack(r)
    a.require(spikes is not None, "Packed candidate spikes present")
    n, d = spikes.shape
    m = c["m"]
    family = run["method_family"]
    paired = family == "full_fine"
    a.require(d == c["d"] and n == len(c["mask"]), "Candidate dimensions match features/model")
    a.require(n - 1 <= int(nominal["horizon"]), "Nominal bank finite horizon")
    a.require(float(nominal["alpha"]) == c["alpha"], "Nominal bank alpha for this case")
    a.require(int(scalar(r, "H", -1)) == int(nominal["horizon"]), "NPZ declared bank horizon")
    if paired:
        a.require(n - 1 <= int(error["horizon"]), "Error bank finite horizon")
    for field, value in [
        ("run_id", run["run_id"]),
        ("method_family", family),
        ("nominal_bank_id", run["nominal_bank_id"]),
        ("error_bank_id", str(run["error_bank_id"]) if run["error_bank_id"] is not None else ""),
    ]:
        a.require(str(scalar(r, field)) == str(value), "NPZ " + field + " matches protocol")
    for field, value in [
        ("active_modes", len(nominal["weights"])),
        ("error_active_modes", len(error["weights"]) if error else 0),
        ("groups", int(run["groups"])),
        ("W", int(nominal["recent"])),
    ]:
        a.require(int(scalar(r, field, -1)) == value, "NPZ " + field + " count")
    a.close(scalar(r, "nominal_epsilon"), float(nominal["epsilon"]), "Runtime nominal epsilon", atol=0.0)
    if paired:
        a.close(scalar(r, "error_epsilon"), float(error["epsilon"]), "Runtime error epsilon", atol=0.0)
    a.require(np.array_equal(r["scored_mask"], c["mask"]), "Scored mask from original features")
    a.close(r["time_seconds"], c["features"]["t"], "Timestamp identity", atol=0.0)
    known = internal_mask(r, n, d)
    a.require(known.shape == (n, d), "Internal-mask shape")
    bpre = np.asarray(r["error_pre"])
    epost = np.asarray(r["error_post"])
    a.require(bpre.shape == epost.shape == (n, d), "Full error traces present")
    a.require(np.all(bpre >= 0) and np.all(epost >= 0), "Error traces nonnegative")
    if paired:
        a.require("voltage" in r, "Full-fine saved voltage present")
        v = np.asarray(r["voltage"])
        a.require(v.shape == (n, d), "Saved voltage shape")
        a.require(np.array_equal(v >= c["theta"], spikes), "Saved candidate threshold comparator")
    else:
        v = replay_voltage_from_spikes(spikes, nominal, c)
        predicted = v >= c["theta"]
        different = predicted != spikes
        near = abs(v - c["theta"]) <= TOL
        a.require(not np.any(different & ~near), "Uniform selector replay away from numerical threshold ties")
        a.limits.append(
            dict(
                uniform_voltage="Reconstructed conditional on saved spikes, not an independent spike simulation",
                near_threshold_entries=int(near.sum()),
                near_threshold_selector_disagreements=int(np.sum(different)),
            )
        )
    post = v - c["theta"] * spikes
    w = int(nominal["recent"])
    q = c["q"]
    eps = float(nominal["epsilon"])
    # Linear convolution of the saved trajectory.
    tail = soe_sum(post, nominal, w + 1)
    near = np.zeros_like(post)
    for lag, weight in enumerate(l1_weights(c["alpha"], w), 1):
        if n > lag:
            near[lag:] += weight * post[:-lag]
    a.close(v, c["immediate"] + q * (near + tail), "Nominal convolution equation", atol=TOL, rtol=2e-12)
    predicate = (v + bpre < c["theta"]) | (v - bpre >= c["theta"])
    if paired:
        a.require(np.array_equal(known, predicate), "Full-fine endpoint predicate")
    else:
        boundary = np.minimum(abs(v + bpre - c["theta"]), abs(v - bpre - c["theta"])) <= TOL
        a.require(
            not np.any((known != predicate) & ~boundary),
            "Uniform endpoint predicate away from reconstruction ties",
        )
        a.limits.append(
            dict(
                uniform_guard_near_boundary_entries=int(boundary.sum()),
                uniform_guard_near_boundary_disagreements=int(np.sum((known != predicate) & boundary)),
            )
        )
    a.close(
        epost, reset_radius(v, bpre, c["theta"], known), "Tight reset image radius", atol=2e-10, rtol=2e-12
    )
    emax = np.maximum.accumulate(epost, axis=0)
    previous_emax = np.vstack((np.zeros((1, d)), emax[:-1]))
    t = np.arange(n, dtype=float)
    beta = 1 - c["alpha"]
    an = (t + 1) ** beta - t**beta
    mass = 1 - an
    cushion = 2e-12 * (1 + abs(v))
    if paired:
        absolute = soe_sum(abs(post), nominal, w + 1)
        forcing = q * eps * absolute / (1 - eps) + cushion
        a.close(
            r["forcing_allowance"], forcing, "Independent nominal forcing allowance", atol=1e-18, rtol=2e-12
        )
        error_tail = soe_sum(epost, error, 1)
        fine = q * error_tail / (1 - float(error["epsilon"])) + forcing
        coarse = q * mass[:, None] * previous_emax + forcing
        a.close(bpre, np.minimum(coarse, fine), "Independent full-fine error provider", atol=TOL, rtol=2e-12)
        a.close(r["error_max"], emax, "Current-frame Emax", atol=0.0)
        groups = int(run["groups"])
        mapping = np.arange(d) * groups // d
        group_force = np.column_stack(
            [np.max(r["forcing_allowance"][:, mapping == g], axis=1) for g in range(groups)]
        )
        fmax = np.maximum.accumulate(group_force, axis=0)
        a.close(r["forcing_group_max"], fmax, "Current-frame grouped Fmax", atol=0.0)
    else:
        groups = int(run["groups"])
        mapping = np.arange(d) * groups // d
        group_abs = np.column_stack([np.max(abs(post[:, mapping == g]), axis=1) for g in range(groups)])
        grouped_tail = soe_sum(group_abs, nominal, w + 1)
        umax = np.maximum.accumulate(abs(post), axis=0)
        previous_umax = np.vstack((np.zeros((1, d)), umax[:-1]))
        aw = (w + 1) ** beta - w**beta
        tailmass = np.where(t > w, np.maximum(0.0, aw - an), 0.0)
        allowance = np.minimum(tailmass[:, None] * previous_umax, grouped_tail[:, mapping] / (1 - eps))
        provider = q * (mass[:, None] * previous_emax + eps * allowance) + cushion
        a.close(bpre, provider, "Independent uniform G provider", atol=2e-10, rtol=2e-12)
    rz, rlo, rhi = readout(spikes, known, c)
    a.close(r["logit"], rz, "Candidate readout including common input", atol=TOL, rtol=2e-13)
    base_lo = np.asarray(r["baseline_logit_lower"] if paired else r["logit_lower"])
    base_hi = np.asarray(r["baseline_logit_upper"] if paired else r["logit_upper"])
    a.close(base_lo, rlo, "Baseline logit lower from shared internal mask", atol=TOL, rtol=2e-13)
    a.close(base_hi, rhi, "Baseline logit upper from shared internal mask", atol=TOL, rtol=2e-13)
    z = np.asarray(r["logit"])
    score = mean3(expit(z))
    alarm = np.asarray(r["alarm"], bool)
    a.close(r["probability"], expit(z), "Saved candidate probability")
    a.close(r["score"], score, "Saved candidate three-frame score")
    a.require(np.array_equal(alarm, score >= c["threshold"]), "Candidate alarm >= comparator")
    unknown = np.argwhere(~known)
    first = unknown[0].tolist() if len(unknown) else None
    a.require(
        np.asarray(r["first_unknown"]).tolist() == (first if first is not None else [-1, -1]),
        "First unknown reconstructed from full mask",
    )
    after = np.arange(n) >= (first[0] if first is not None else n)
    base_sl, base_su = mean3(expit(base_lo)), mean3(expit(base_hi))
    basecert = (alarm & (base_sl >= c["threshold"])) | (~alarm & (base_su < c["threshold"]))
    variants = {"baseline": (base_lo, base_hi, base_sl, base_su, basecert)}
    constants = None
    if paired:
        p = np.asarray(r["balance_P"])
        k = np.asarray(r["balance_K"])
        constants = audit_constant_table(c["alpha"], q, c["decay"], p, k)
        a.close(r["balance_rho"], c["decay"], "Balance filter decays", atol=2e-15)
        a.close(scalar(r, "balance_q"), q, "Balance q", atol=2e-15)
        a.close(scalar(r, "balance_alpha"), c["alpha"], "Balance alpha", atol=0.0)
        a.require(
            1 <= int(scalar(r, "balance_J")) <= int(scalar(r, "balance_H")), "Finite positive sum J within H"
        )
        a.require(n - 1 <= int(scalar(r, "balance_H")), "Balance finite-horizon metadata covers stream")
        raw = balance_radius(c["head"], c["theta"], p, k, emax, fmax)
        radius = raw + 2e-12 * (1 + abs(z) + raw)
        a.close(
            r["balance_radius"],
            radius,
            "Independent reset-balance radius and output cushion",
            atol=TOL,
            rtol=2e-12,
        )
        pure_lo, pure_hi = z - radius, z + radius
        final_lo, final_hi = np.maximum(base_lo, pure_lo), np.minimum(base_hi, pure_hi)
        for name, zlo, zhi in [("balance", pure_lo, pure_hi), ("intersection", final_lo, final_hi)]:
            sl, su = mean3(expit(zlo)), mean3(expit(zhi))
            cert = (alarm & (sl >= c["threshold"])) | (~alarm & (su < c["threshold"]))
            variants[name] = (zlo, zhi, sl, su, cert)
        a.require(np.all(final_lo <= final_hi + TOL), "Intersection nonempty")
        a.require(not np.any(basecert & ~variants["intersection"][4]), "No same-bank certifications lost")
    metrics = {}
    for name, (zlo, zhi, sl, su, cert) in variants.items():
        prefix = "" if name == "intersection" or not paired else name + "_"
        if name == "baseline" and not paired:
            prefix = ""
        for suffix, value in [
            ("logit_lower", zlo),
            ("logit_upper", zhi),
            ("alarm_score_lower", sl),
            ("alarm_score_upper", su),
        ]:
            a.close(r[prefix + suffix], value, name + " " + suffix)
        a.require(
            np.array_equal(np.asarray(r[prefix + "alarm_certified"], bool), cert),
            name + " explicit candidate alarm matching",
        )
        value = output_metrics(cert, zlo, zhi, sl, su, c, alarm, basecert, after, int((~known).sum()), first)
        ref_spikes = _unpack(c["reference"])
        ref_alarm = np.asarray(c["reference"]["alarm"], bool)
        changed = np.any(spikes != ref_spikes, axis=1)
        ever = np.maximum.accumulate(changed)
        recovered = ~basecert & cert & after & c["mask"]
        value.update(
            recovered_current_unknown=int(np.sum(recovered & np.any(~known, axis=1))),
            recovered_after_actual_spike_difference=int(np.sum(recovered & ever)),
            recovered_current_actual_spike_difference=int(np.sum(recovered & changed)),
            wrong_certified_scored=int(np.sum(cert & c["mask"] & (alarm != ref_alarm))),
            candidate_reference_spike_differences=int(np.sum(spikes != ref_spikes)),
            candidate_reference_alarm_differences=int(np.sum(alarm != ref_alarm)),
            candidate_reference_alarm_differences_scored=int(np.sum(c["mask"] & (alarm != ref_alarm))),
            candidate_original_spike_differences=0 if paired else None,
            candidate_original_alarm_differences=0 if paired else None,
        )
        a.require(value["wrong_certified"] == 0, name + " no wrong certificates")
        a.require(value["violations_beyond_slack"] == 0, name + " reference containment")
        metrics[name] = value
    base_ledger = storage(family, nominal, error, d, m, groups, False)
    saved_ledger = storage(family, nominal, error, d, m, groups, paired)
    for key in ("state_bytes", "kernel_bytes", "numeric_bytes"):
        a.require(int(scalar(r, key, -1)) == saved_ledger[key], "NPZ exact " + key + " ledger")
    a.require(
        int(scalar(r, "base_numeric_bytes", -1)) == base_ledger["numeric_bytes"],
        "NPZ same-bank baseline ledger",
    )
    a.require(int(scalar(r, "stream_queue_bytes", -1)) == 96, "Existing streaming queue included")
    if paired:
        a.require(
            int(scalar(r, "balance_extra_bytes", -1)) == 8 * (groups + 2 * m),
            "B2 extra-state/parameter ledger",
        )
    return dict(
        passed=True,
        run_id=run["run_id"],
        method_family=family,
        checks=a.checks,
        limits=a.limits,
        metrics=metrics,
        base_ledger=base_ledger,
        saved_ledger=saved_ledger,
        constants=constants,
        same_bank_identity_scope=(
            "One shared saved trajectory plus independent equations; fresh solver bitwise comparison is runner evidence only"
            if paired
            else None
        ),
    )


def compare_value(actual, expected, location):
    if expected is None:
        if actual is not None:
            raise AssertionError(location + ": expected null")
    elif isinstance(expected, (list, tuple)):
        if actual != expected:
            raise AssertionError(location + ": list mismatch")
    elif isinstance(expected, (bool, int)):
        if actual != expected:
            raise AssertionError(location + ": integer mismatch")
    elif isinstance(expected, float):
        if not np.isfinite(actual) or abs(float(actual) - expected) > max(2e-11, 2e-12 * abs(expected)):
            raise AssertionError(location + f": mismatch {actual} != {expected}")
    elif actual != expected:
        raise AssertionError(location + ": mismatch")


def validate_protocol(banks, c):
    a = Audit()
    a.require(banks.get("complete") is True, "Kernel-bank build complete")
    nominal = banks["nominal_banks"]
    errors = banks["error_banks"]
    q = c["q"]
    d = c["d"]
    m = c["m"]
    a.close(banks["q"], q, "Protocol q matches frozen model", atol=2e-15)
    a.require(
        set(map(int, banks["budgets"])) == {24576, 32768, 49152, 65536}, "Four declared budget ceilings"
    )
    scans = {}
    for bid, bank in nominal.items():
        scans["nominal/" + bid] = check_bank(bank, recent=8, alpha=c["alpha"])
    for bid, bank in errors.items():
        scans["error/" + bid] = check_bank(bank, recent=0, alpha=c["alpha"])
        a.require(float(bank["epsilon"]) < 1 - q, "Contractive error-bank surrogate " + bid)
    for cap_text, selection in banks["cap_selection"].items():
        cap = int(cap_text)
        eligible = sorted(k for k, v in nominal.items() if len(v["weights"]) <= cap)
        a.require(bool(eligible), "Nonempty bank cap " + cap_text)
        winner = min(eligible, key=lambda k: (float(nominal[k]["epsilon"]), len(nominal[k]["weights"]), k))
        a.require(selection["bank_id"] == winner, "Kernel-only minimum epsilon winner cap " + cap_text)
        a.require(
            selection["eligible_bank_ids"] == eligible, "Complete active-mode bank pool cap " + cap_text
        )
        compare_value(selection["active_modes"], len(nominal[winner]["weights"]), "Cap active count")
        compare_value(selection["epsilon"], float(nominal[winner]["epsilon"]), "Cap residual")
    index = {}

    def check_config(cfg, budget, anchor=False):
        bid = cfg["nominal_bank_id"]
        bank = nominal[bid]
        family = "uniform" if cfg["method"] == "uniform" else "full_fine"
        error = errors[str(cfg["error_bank_id"])] if family == "full_fine" else None
        groups = int(cfg["groups"])
        augmented = cfg["method"] == "balance"
        cost = storage(family, bank, error, d, m, groups, augmented)
        a.require(int(cfg["budget_bytes"]) == budget, "Config budget identity")
        a.require(cfg["K"] == len(bank["weights"]), "Config actual K")
        a.require(cfg["L"] == (len(error["weights"]) if error else 0), "Config actual L")
        a.require(int(cfg["K"]) <= int(cfg["Kcap"]), "Config exact-zero-pruned K within cap")
        w = int(bank["recent"])
        if family == "full_fine":
            fixed = (
                8 * (w * d + d + 3 * m + w + 2 * len(error["weights"]) + m + len(error["weights"]) * d) + 96
            )
            expected_cap = (budget - fixed - (8 * (groups + 2 * m) if augmented else 0)) // (8 * (2 * d + 2))
        else:
            fixed = 8 * (w * d + 3 * d + 2 * groups + 3 * m + w + m) + 96
            expected_cap = (budget - fixed) // (8 * (d + groups + 2))
        a.require(int(cfg["Kcap"]) == expected_cap, "Config maximum feasible K cap")
        a.require(cost["numeric_bytes"] == int(cfg["numeric_bytes"]), "Config cost recomputed " + cfg["id"])
        a.require(cost["numeric_bytes"] <= budget, "Config fits declared budget " + cfg["id"])
        compare_value(cfg["epsilon"], float(bank["epsilon"]), "Config nominal epsilon")
        if error is not None:
            compare_value(cfg["error_epsilon"], float(error["epsilon"]), "Config error epsilon")
            surrogate = (
                float(bank["epsilon"])
                / (1 - float(bank["epsilon"]))
                / (1 - q / (1 - float(error["epsilon"])))
            )
            compare_value(cfg["surrogate"], surrogate, "Config kernel-only surrogate")
            basecost = storage(family, bank, error, d, m, groups, False)["numeric_bytes"]
            eligible = (["baseline"] if basecost <= budget else []) + (
                ["balance"] if basecost + 304 <= budget else []
            )
            if anchor:
                eligible.append("anchor")
        else:
            eligible = ["uniform_g" + str(groups)]
        a.require(cfg["eligible_arms"] == eligible, "Config eligible deployment arms " + cfg["id"])
        if not anchor:
            a.require(
                banks["cap_selection"][str(cfg["Kcap"])]["bank_id"] == bid,
                "Config uses predeclared cap winner",
            )
        if cfg["id"] in index:
            a.require(index[cfg["id"]] == cfg, "Config ID collision")
        index[cfg["id"]] = cfg

    for budget_text, entry in banks["budgets"].items():
        budget = int(budget_text)
        for label in ("baseline_sensitivity", "balance_sensitivity"):
            configs = entry[label]
            a.require(
                sorted(int(x["L"]) for x in configs) == sorted(len(x["weights"]) for x in errors.values()),
                "One config per error bank " + label,
            )
            for cfg in configs:
                check_config(cfg, budget)
        order = lambda cfg: (cfg["surrogate"], cfg["numeric_bytes"], cfg["L"], cfg["nominal_bank_id"])
        a.require(
            entry["baseline"] == min(entry["baseline_sensitivity"], key=order),
            "Full-fine surrogate winner " + budget_text,
        )
        a.require(
            entry["balance"] == min(entry["balance_sensitivity"], key=order),
            "B2 surrogate winner " + budget_text,
        )
        for label in ("baseline", "balance", "uniform_g32", "uniform_g64"):
            check_config(entry[label], budget)
        if entry.get("anchor"):
            check_config(entry["anchor"], budget, anchor=True)
    return dict(passed=True, checks=a.checks, bank_scans=scans), index


def expected_runs(banks, stage, budget_set):
    result = {}
    for text, entry in banks["budgets"].items():
        budget = int(text)
        if budget not in budget_set:
            continue
        if stage == "primary":
            candidates = [
                (ROLES[k], entry[k], k == "balance")
                for k in ("baseline", "balance", "uniform_g32", "uniform_g64")
            ]
            candidates.append(("balance_same_bank", entry["balance"], False))
            if entry.get("anchor"):
                candidates.append(("anchor_refit64", entry["anchor"], False))
        elif stage == "sensitivity":
            candidates = [
                (f'full_fine_sensitivity_L{x["L"]}', x, False) for x in entry["baseline_sensitivity"]
            ]
            for cfg in entry["balance_sensitivity"]:
                candidates.extend(
                    [
                        (f'balance_sensitivity_L{cfg["L"]}', cfg, True),
                        (f'balance_ablation_L{cfg["L"]}', cfg, False),
                    ]
                )
        else:
            raise AssertionError("Unknown declared stage")
        for role, cfg, augmented in candidates:
            family = "uniform" if cfg["method"] == "uniform" else "full_fine"
            bank = banks["nominal_banks"][cfg["nominal_bank_id"]]
            error = banks["error_banks"][str(cfg["error_bank_id"])] if family == "full_fine" else None
            cost = storage(family, bank, error, 64, 3, int(cfg["groups"]), augmented)["numeric_bytes"]
            item = dict(
                budget_bytes=budget,
                role=role,
                config_id=cfg["id"],
                run_id=cfg["run_id"],
                augmented=augmented,
                numeric_bytes=cost,
                certificate=(
                    "uniform" if family == "uniform" else ("intersection" if augmented else "baseline")
                ),
            )
            run = dict(
                run_id=cfg["run_id"],
                method_family=family,
                nominal_bank_id=cfg["nominal_bank_id"],
                error_bank_id=cfg["error_bank_id"],
                groups=int(cfg["groups"]),
                K=len(bank["weights"]),
                L=len(error["weights"]) if error else 0,
                base_numeric_bytes=storage(family, bank, error, 64, 3, int(cfg["groups"]), False)[
                    "numeric_bytes"
                ],
                memberships=[],
            )
            rid = cfg["run_id"]
            if rid not in result:
                result[rid] = run
            else:
                for field in (
                    "method_family",
                    "nominal_bank_id",
                    "error_bank_id",
                    "groups",
                    "K",
                    "L",
                    "base_numeric_bytes",
                ):
                    if result[rid][field] != run[field]:
                        raise AssertionError("Protocol run ID collision")
            result[rid]["memberships"].append(item)
    return result


def case_key(case):
    return (str(case["dataset"]), str(case["record"]), int(case["seed"]))


def membership_key(member):
    return (int(member["budget_bytes"]), member["role"], member["config_id"], bool(member["augmented"]))


def validate_manifest_runs(manifest, budget_set):
    """Check the declared runs and memberships."""
    expected = expected_runs(manifest["banks"], manifest["stage"], budget_set)
    actual = {x["run_id"]: x for x in manifest["runs"]}
    if len(actual) != len(manifest["runs"]) or set(actual) != set(expected):
        raise AssertionError("Physical runs differ from protocol selections")
    for rid, run in actual.items():
        for field in (
            "method_family",
            "nominal_bank_id",
            "error_bank_id",
            "groups",
            "K",
            "L",
            "base_numeric_bytes",
        ):
            if run[field] != expected[rid][field]:
                raise AssertionError("Run declaration mismatch " + rid + "/" + field)
        got = {membership_key(x): x for x in run["memberships"]}
        wanted = {membership_key(x): x for x in expected[rid]["memberships"]}
        if len(got) != len(run["memberships"]) or got != wanted:
            raise AssertionError("Membership mismatch " + rid)
    return actual


def declared_scope(manifest, summary):
    """Validate stage, case and budget identities."""
    stage = manifest["stage"]
    if stage not in ("primary", "sensitivity") or summary.get("stage") != stage:
        raise AssertionError("Unknown or inconsistent manifest/summary stage")
    budgets = list(map(int, manifest["plan"]["budgets_bytes"]))
    if budgets != [24576, 32768, 49152, 65536] or set(map(int, manifest["banks"]["budgets"])) != set(budgets):
        raise AssertionError("Budget universe differs from the frozen four-budget protocol")
    planned = manifest["cases"]
    cases = summary["cases"]
    plan_cases = manifest["plan"]["cases"]["development"] + manifest["plan"]["cases"]["validation"]
    if planned != plan_cases or len(planned) != 27 or len(set(map(case_key, planned))) != 27:
        raise AssertionError("Manifest must contain the 27 unique frozen cases")
    if not cases or [case_key(x) for x in cases] != [case_key(x) for x in planned[: len(cases)]]:
        raise AssertionError("Saved cases must be a nonempty prefix of the frozen manifest")
    if len(set(map(case_key, cases))) != len(cases):
        raise AssertionError("Duplicate cases")
    if any(x.get("complete") is not True for x in cases):
        raise AssertionError("Incomplete saved case")
    selected = {int(x["budget_bytes"]) for run in manifest["runs"] for x in run["memberships"]}
    if not selected or not selected <= set(budgets):
        raise AssertionError("Empty or unknown selected budgets")
    if stage == "primary" and selected != set(budgets):
        raise AssertionError("Primary manifest requires all four frozen budgets, including pilots")
    return budgets, selected, bool(summary.get("complete") is True and len(cases) == 27)


def sensitivity_budget_evidence(manifest, primary_manifest, primary_summary, *, selected_budgets=None):
    """Recompute the triggered-neighbour union from saved primary counts."""
    if manifest["stage"] != "sensitivity":
        raise AssertionError("Trigger/subset verification is only for sensitivity")
    if primary_manifest["stage"] != "primary":
        raise AssertionError("--primary-out must name a primary stage")
    for field in ("plan", "banks", "cases"):
        if primary_manifest[field] != manifest[field]:
            raise AssertionError("Sensitivity/primary frozen " + field + " mismatch")
    budgets, selected, complete = declared_scope(primary_manifest, primary_summary)
    if not complete:
        raise AssertionError("Sensitivity trigger requires a complete primary summary with all 27 cases")
    runs = validate_manifest_runs(primary_manifest, selected)
    wanted = {(rid,) + membership_key(m): m for rid, run in runs.items() for m in run["memberships"]}
    totals = {b: {} for b in budgets}
    for case in primary_summary["cases"]:
        rows = {(row["run_id"],) + membership_key(row): row for row in case["rows"]}
        if len(rows) != len(case["rows"]) or set(rows) != set(wanted):
            raise AssertionError("Primary trigger source has incomplete/duplicate case memberships")
        denominators = set()
        for key, row in rows.items():
            member = wanted[key]
            if case_key(row) != case_key(case):
                raise AssertionError("Primary trigger row case identity mismatch")
            for field, value in member.items():
                if row.get(field) != value:
                    raise AssertionError("Primary trigger membership metadata mismatch " + field)
            n = row["scored_frames"]
            c = row["certified_scored"]
            if (
                isinstance(n, bool)
                or isinstance(c, bool)
                or not isinstance(n, int)
                or not isinstance(c, int)
                or not 0 <= c <= n
                or n <= 0
            ):
                raise AssertionError(
                    "Primary trigger needs positive integer scored counts and valid certified counts"
                )
            if row["numeric_bytes"] > row["budget_bytes"]:
                raise AssertionError("Primary trigger row exceeds its budget")
            compare_value(row["coverage"], c / n, "Primary trigger row coverage/count agreement")
            denominators.add(n)
            total = totals[row["budget_bytes"]].setdefault(row["role"], [0, 0])
            total[0] += c
            total[1] += n
        if len(denominators) != 1:
            raise AssertionError("Primary methods have inconsistent scored-frame denominators")
    sensitivity = manifest["plan"]["sensitivity"]
    epsilon = float(sensitivity["trigger_epsilon_coverage"])
    if epsilon != 1e-12:
        raise AssertionError("Sensitivity trigger epsilon differs from frozen rule")
    expected_edges = [list(pair) for pair in zip(budgets, budgets[1:])]
    if sensitivity["adjacent_budget_pairs"] != expected_edges:
        raise AssertionError("Sensitivity adjacency differs from frozen ordering")
    controls = ("full_fine_refit", "balance_same_bank", "uniform_g32", "uniform_g64")
    expected_controls = list(controls) + ["anchor_refit64 when budget=65536"]
    if sensitivity["simple_controls"] != expected_controls:
        raise AssertionError("Sensitivity simple controls differ from frozen rule")
    triggered = []
    coverage = {}
    for budget in budgets:
        roles = controls + (("anchor_refit64",) if budget == 65536 else ())
        values = totals[budget]
        if set(values) != {"reset_balance", *roles}:
            raise AssertionError("Missing frozen primary trigger control")
        coverage[str(budget)] = {role: c / n for role, (c, n) in values.items()}
        if (
            coverage[str(budget)]["reset_balance"]
            > max(coverage[str(budget)][role] for role in roles) + epsilon
        ):
            triggered.append(budget)
    required = set()
    for budget in triggered:
        index = budgets.index(budget)
        required.update(budgets[max(0, index - 1) : min(len(budgets), index + 2)])
    if not required:
        raise AssertionError(
            "No frozen sensitivity trigger: sensitivity execution is not authorized by the plan"
        )
    if selected_budgets is not None and set(selected_budgets) != required:
        raise AssertionError("Sensitivity budgets differ from the exact frozen trigger-and-neighbour union")
    return dict(
        trigger_budgets=triggered,
        required_budgets=sorted(required),
        primary_cases=27,
        trigger_epsilon_coverage=epsilon,
        primary_frame_weighted_coverage=coverage,
        evidence_scope="Saved primary integer counts and frozen memberships; primary NPZ audit remains separate",
    )


def audit_case(case, out, root, banks, actual, validate_banks=False):
    """Audit one case: artifacts, summary rows and timings."""
    reports = []
    protocol_report = None
    row_count = 0
    ds, rec, seed = case_key(case)
    folder = out / ds / str(seed) / rec
    local = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    if local != case or case.get("complete") is not True:
        raise AssertionError("Per-case/aggregate summary mismatch")
    model = _load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz")
    features = _load(root / f"data/features/{ds}/{rec}.npz")
    reference = _load(root / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz")
    c = context(model, features, reference)
    if c["d"] != 64 or c["m"] != 3:
        raise AssertionError("This frozen budget study specifies D64/M3")
    if validate_banks:
        protocol_report, _ = validate_protocol(banks, c)
    compare_value(c["q"], float(banks["q"]), "Case q matches bank protocol")
    for parameter in ("alpha", "h"):
        compare_value(
            c[parameter], float(banks["policy"][parameter]), "Case " + parameter + " matches bank policy"
        )
    wanted_rows = {(rid,) + membership_key(m) for rid, run in actual.items() for m in run["memberships"]}
    got_rows = {(x["run_id"],) + membership_key(x) for x in case["rows"]}
    if len(got_rows) != len(case["rows"]) or got_rows != wanted_rows:
        raise AssertionError("Case deployment rows do not match frozen memberships")
    physical = {x["run_id"]: x for x in case["physical_runs"]}
    if len(physical) != len(case["physical_runs"]) or set(physical) != set(actual):
        raise AssertionError("Physical-run summary completeness")
    for rid, run in actual.items():
        nominal = banks["nominal_banks"][run["nominal_bank_id"]]
        error = (
            banks["error_banks"][str(run["error_bank_id"])] if run["method_family"] == "full_fine" else None
        )
        report = audit_artifact(folder / (rid + ".npz"), run, nominal, error, c)
        report.update(dataset=ds, record=rec, seed=seed)
        aliases = (
            {"baseline": "baseline_", "intersection": "", "balance": "balance_"}
            if error
            else {"baseline": ""}
        )
        for name, values in report["metrics"].items():
            saved = physical[rid]["metrics"][aliases[name]]
            for field, value in values.items():
                if field not in saved:
                    raise AssertionError("Physical metric missing " + field)
                compare_value(saved[field], value, rid + "/physical/" + name + "/" + field)
        if error is not None and physical[rid].get("same_bank_identity") is not True:
            raise AssertionError("Missing runner same-bank identity-evidence flag")
        report["runner_same_bank_bitwise_claim"] = (
            bool(physical[rid].get("same_bank_identity")) if error is not None else None
        )
        timing = {}
        for member in run["memberships"]:
            row = next(
                x for x in case["rows"] if x["run_id"] == rid and membership_key(x) == membership_key(member)
            )
            for field, value in member.items():
                compare_value(row[field], value, rid + "/membership/" + field)
            if case_key(row) != case_key(case):
                raise AssertionError("Row case identity mismatch")
            for field in ("method_family", "nominal_bank_id", "error_bank_id", "groups"):
                compare_value(row[field], run[field], rid + "/row/" + field)
            compare_value(row["active_modes"], len(nominal["weights"]), rid + "/row/K")
            compare_value(row["error_active_modes"], len(error["weights"]) if error else 0, rid + "/row/L")
            if row["numeric_bytes"] > row["budget_bytes"]:
                raise AssertionError("Primary/ablation row exceeds its own budget")
            name = "intersection" if member["augmented"] else "baseline"
            values = report["metrics"][name]
            for field, value in values.items():
                compare_value(row[field], value, rid + "/summary/" + field)
            expected_path = (folder / (rid + ".npz")).relative_to(out).as_posix()
            if row["npz_relpath"].replace("\\", "/") != expected_path:
                raise AssertionError("Row artifact path mismatch")
            repeats = np.asarray(row["warm_seconds_3"], float)
            if repeats.shape != (3,) or not np.all(np.isfinite(repeats)) or np.any(repeats <= 0):
                raise AssertionError("Invalid warm-repeat timing list")
            compare_value(row["warm_median"], float(np.median(repeats)), rid + "/warm median")
            aug = bool(member["augmented"])
            if aug in timing and not np.array_equal(timing[aug], repeats):
                raise AssertionError("Reused physical path has inconsistent repeated timings")
            timing[aug] = repeats
            row_count += 1
        reports.append(report)
        print(f"AUDITED {ds}/{rec}/{seed}/{rid}", flush=True)
    return dict(protocol=protocol_report, reports=reports, deployment_rows=row_count)


def _audit_case_job(job):
    return audit_case(*job)


@contextmanager
def _single_thread_worker_environment():
    """Environment for spawned workers with one BLAS thread each."""
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _map_case_jobs(worker, jobs, workers):
    """Return ordered results; propagate any worker error before producing PASS."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers == 1:
        return [worker(job) for job in jobs]
    # Spawn rather than fork, so initialized BLAS runtimes are not forked.
    with _single_thread_worker_environment():
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            return list(executor.map(worker, jobs, chunksize=1))


def audit_directory(out, *, ecg_root=None, banks_path=None, allow_partial=False, primary_out=None, workers=1):
    out = Path(out)
    root = Path(ecg_root) if ecg_root else Path(__file__).resolve().parents[1]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8-sig"))
    summary_path = out / "summary.json"
    if not summary_path.exists():
        if not allow_partial:
            raise AssertionError("No complete summary; use --allow-partial for a pilot")
        summary_path = out / "pilot_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    banks = manifest["banks"]
    if banks_path is not None:
        external = json.loads(Path(banks_path).read_text(encoding="utf-8-sig"))
        if external != banks:
            raise AssertionError("Requested bank protocol differs from embedded frozen banks")
    cases = summary["cases"]
    planned = manifest["cases"]
    _, selected_budgets, complete = declared_scope(manifest, summary)
    trigger_report = None
    if manifest["stage"] == "sensitivity":
        if primary_out is None:
            raise AssertionError(
                "Sensitivity audit requires --primary-out to verify the unique triggered-budget subset"
            )
        primary_out = Path(primary_out)
        primary_manifest = json.loads((primary_out / "run_manifest.json").read_text(encoding="utf-8-sig"))
        primary_summary = json.loads((primary_out / "summary.json").read_text(encoding="utf-8-sig"))
        trigger_report = sensitivity_budget_evidence(
            manifest, primary_manifest, primary_summary, selected_budgets=selected_budgets
        )
    elif primary_out is not None:
        raise AssertionError("--primary-out applies only to a sensitivity stage")
    if not complete and not allow_partial:
        raise AssertionError(
            "Formal audit requires complete=true and all 27 cases for the validated stage budgets"
        )
    actual = validate_manifest_runs(manifest, selected_budgets)
    if int(manifest["timing_repeats"]) != 3:
        raise AssertionError("Expected three paired warm repeats")
    jobs = [(case, out, root, banks, actual, index == 0) for index, case in enumerate(cases)]
    results = _map_case_jobs(_audit_case_job, jobs, workers)
    protocol_report = results[0]["protocol"]
    if protocol_report is None:
        raise AssertionError("Missing complete bank protocol audit")
    reports = [report for result in results for report in result["reports"]]
    row_count = sum(result["deployment_rows"] for result in results)
    return dict(
        passed=True,
        complete=complete,
        scope=(
            "complete frozen 27-case budget audit"
            if complete
            else "PARTIAL PILOT ONLY; not a complete experiment audit"
        ),
        stage=manifest["stage"],
        cases=len(cases),
        planned_cases=len(planned),
        budgets=sorted(selected_budgets),
        sensitivity_trigger=trigger_report,
        physical_npz=len(reports),
        deployment_rows=row_count,
        protocol=protocol_report,
        reports=reports,
        numerical_scope="Analytic identities with independent float64/high-precision numerical checks; not outward-rounded machine certification",
    )


def self_test(workers=1):
    """Arithmetic and interface checks without ECG files."""
    for cap in (24576, 32768, 49152, 65536):
        for k in (3, 11, 25, 50):
            for l in (11, 14, 16):
                nominal = {"weights": [1.0] * k, "recent": 8}
                error = {"weights": [1.0] * l}
                base = storage("full_fine", nominal, error, 64, 3, 32, False)["numeric_bytes"]
                augmented = storage("full_fine", nominal, error, 64, 3, 32, True)["numeric_bytes"]
                assert base == 4864 + 1040 * k + 528 * l and augmented == base + 304
                # An ineligible diagnostic B2 must not invalidate an eligible baseline;
                # caps are checked per row.
                assert augmented - base == 304
        for groups, fixed, per in ((32, 6400, 784), (64, 6912, 1040)):
            for k in (4, 17, 50):
                bank = {"weights": [1.0] * k, "recent": 8}
                assert storage("uniform", bank, None, 64, 3, groups)["numeric_bytes"] == fixed + per * k
    # All-lag error replay: previous maxima for the voltage, current maxima for the output.
    fit = {"weights": [0.5, 0.2], "rho": [0.4, 0.8], "recent": 0}
    e = np.array([[1.0, 0.0], [0.2, 0.3], [0.0, 0.1], [0.7, 0.2]])
    convolved = soe_sum(e, fit, 1)
    direct = np.zeros_like(e)
    for n in range(len(e)):
        for lag in range(1, n + 1):
            direct[n] += sum(w * r ** (lag - 1) for w, r in zip(fit["weights"], fit["rho"])) * e[n - lag]
    np.testing.assert_allclose(convolved, direct, atol=1e-16)
    assert not np.array_equal(
        np.maximum.accumulate(e, axis=0), np.vstack((np.zeros((1, 2)), np.maximum.accumulate(e, axis=0)[:-1]))
    )
    # Rebuild the candidate from saved selectors and compare with a direct convolution.
    bank = {"weights": [0.05, 0.01], "rho": [0.4, 0.8], "recent": 2}
    alpha = 0.6
    q = 0.7
    theta = 1.0
    n = 13
    d = 2
    immediate = np.column_stack((0.52 + 0.1 * np.sin(np.arange(n)), 0.6 + 0.1 * np.cos(np.arange(n))))
    post = np.zeros((n, d))
    voltage = np.zeros((n, d))
    spikes = np.zeros((n, d), bool)
    weights = np.r_[
        l1_weights(alpha, 2),
        [sum(b * r**i for b, r in zip(bank["weights"], bank["rho"])) for i in range(n - 2)],
    ]
    for t in range(n):
        voltage[t] = immediate[t]
        for lag in range(1, t + 1):
            voltage[t] += q * weights[lag - 1] * post[t - lag]
        spikes[t] = voltage[t] >= theta
        post[t] = voltage[t] - theta * spikes[t]
    replay = replay_voltage_from_spikes(
        spikes, bank, dict(alpha=alpha, q=q, theta=theta, immediate=immediate)
    )
    np.testing.assert_allclose(replay, voltage, atol=5e-16)
    nominal = {"weights": [1.0] * 37, "recent": 8}
    error = {"weights": [1.0] * 11}
    base = storage("full_fine", nominal, error, 64, 3, 32, False)["numeric_bytes"]
    aug = storage("full_fine", nominal, error, 64, 3, 32, True)["numeric_bytes"]
    assert base == 49152 and aug == 49456  # baseline eligible, paired diagnostic B2 ineligible at 48KiB.
    scope_checks = self_test_stage_scope()
    parallel_checks = self_test_parallel_dispatch(workers)
    return dict(
        passed=True,
        scope="small arithmetic/storage/selector-replay, frozen-stage and dispatcher checks only",
        stage_scope_checks=scope_checks,
        parallel_dispatch=parallel_checks,
    )


def _self_test_parallel_job(index):
    """Use the production dispatcher with tiny ordered arithmetic reports."""
    if index < 0:
        raise AssertionError("Expected worker-side audit failure")
    fit = {"weights": [0.5, 0.2], "rho": [0.4, 0.8], "recent": 0}
    values = np.array([[1.0, 0.0], [0.2, 0.3], [0.0, 0.1], [0.7, 0.2]]) * (index + 1)
    result = soe_sum(values, fit, 1)
    direct = np.zeros_like(values)
    for n in range(len(values)):
        for lag in range(1, n + 1):
            direct[n] += sum(w * r ** (lag - 1) for w, r in zip(fit["weights"], fit["rho"])) * values[n - lag]
    np.testing.assert_allclose(result, direct, rtol=0, atol=1e-14)
    return dict(
        index=index,
        reports=[dict(run_id="synthetic_" + str(index), values=result.tolist())],
        deployment_rows=index + 1,
    )


def self_test_parallel_dispatch(workers):
    """Check ordered aggregation, failure propagation and env restoration."""
    serial = _map_case_jobs(_self_test_parallel_job, list(range(7)), 1)
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    previous = {name: os.environ.get(name) for name in names}
    parallel = _map_case_jobs(_self_test_parallel_job, list(range(7)), workers)
    assert serial == parallel and {name: os.environ.get(name) for name in names} == previous
    assert [x["index"] for x in parallel] == list(range(7))
    assert sum(x["deployment_rows"] for x in serial) == sum(x["deployment_rows"] for x in parallel) == 28
    try:
        _map_case_jobs(_self_test_parallel_job, [-1], workers)
    except AssertionError as error:
        assert str(error) == "Expected worker-side audit failure"
    else:
        raise AssertionError("Worker failure did not propagate")
    for invalid in (0, -1, True, 1.5):
        try:
            _map_case_jobs(_self_test_parallel_job, [0], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid worker count accepted")
    assert {name: os.environ.get(name) for name in names} == previous
    return dict(
        passed=True,
        workers=workers,
        jobs=7,
        ordered_reports_equal=True,
        aggregate_rows_equal=True,
        worker_failure_propagated=True,
        parent_thread_environment_restored=True,
        scope="Tiny arithmetic jobs through the production dispatcher; no ECG/NPZ audit rerun",
    )


def self_test_stage_scope():
    """Stage-scope checks on synthetic declarations."""
    from copy import deepcopy

    budgets = [24576, 32768, 49152, 65536]
    cases = [dict(dataset="synthetic", record=str(i), seed=321) for i in range(27)]
    plan = dict(
        budgets_bytes=budgets,
        cases=dict(development=cases[:3], validation=cases[3:]),
        sensitivity=dict(
            trigger_epsilon_coverage=1e-12,
            adjacent_budget_pairs=[list(x) for x in zip(budgets, budgets[1:])],
            simple_controls=[
                "full_fine_refit",
                "balance_same_bank",
                "uniform_g32",
                "uniform_g64",
                "anchor_refit64 when budget=65536",
            ],
        ),
    )
    nominal = dict(weights=[1.0] * 3, recent=8)
    error = dict(weights=[1.0] * 11)
    banks = dict(nominal_banks={"n": nominal}, error_banks={"11": error}, budgets={})
    for budget in budgets:

        def cfg(method, groups=32, suffix=""):
            family = "uniform" if method == "uniform" else "full_fine"
            return dict(
                id=f"{budget}_{method}_{groups}_{suffix}",
                run_id=f"{family}_{groups}",
                method=method,
                nominal_bank_id="n",
                error_bank_id=None if family == "uniform" else "11",
                groups=groups,
                L=0 if family == "uniform" else 11,
            )

        base = cfg("full_fine")
        balance = cfg("balance")
        banks["budgets"][str(budget)] = dict(
            baseline=base,
            balance=balance,
            uniform_g32=cfg("uniform"),
            uniform_g64=cfg("uniform", 64),
            anchor=cfg("full_fine", suffix="anchor") if budget == 65536 else None,
            baseline_sensitivity=[base],
            balance_sensitivity=[balance],
        )
    primary = dict(stage="primary", plan=plan, banks=banks, cases=cases)
    primary["runs"] = list(expected_runs(banks, "primary", set(budgets)).values())

    def summary_for(triggers):
        saved = []
        for case in cases:
            rows = []
            for run in primary["runs"]:
                for member in run["memberships"]:
                    count = (
                        91 if member["role"] == "reset_balance" and member["budget_bytes"] in triggers else 90
                    )
                    rows.append(
                        dict(
                            **case, **member, scored_frames=100, certified_scored=count, coverage=count / 100
                        )
                    )
            saved.append(dict(**case, complete=True, rows=rows))
        return dict(stage="primary", complete=True, cases=saved)

    checks = []

    def rejects(call, label):
        try:
            call()
        except AssertionError:
            checks.append(label)
            return
        raise AssertionError("Negative self-test unexpectedly passed: " + label)

    _, selected, complete = declared_scope(primary, summary_for([]))
    assert complete and selected == set(budgets)
    checks.append("primary requires four budgets and 27 cases")
    short = deepcopy(primary)
    short["runs"] = list(expected_runs(banks, "primary", {24576}).values())
    rejects(lambda: declared_scope(short, summary_for([])), "primary subset rejected")
    sensitivity = deepcopy(primary)
    sensitivity["stage"] = "sensitivity"
    for triggers, required in (
        ({24576}, {24576, 32768}),
        ({32768}, {24576, 32768, 49152}),
        ({65536}, {49152, 65536}),
        ({24576, 65536}, set(budgets)),
    ):
        report = sensitivity_budget_evidence(sensitivity, primary, summary_for(triggers))
        assert set(report["required_budgets"]) == required
        sensitivity["runs"] = list(expected_runs(banks, "sensitivity", required).values())
        saved = dict(
            stage="sensitivity", complete=True, cases=[dict(**case, complete=True) for case in cases]
        )
        assert declared_scope(sensitivity, saved)[2]
        validate_manifest_runs(sensitivity, required)
        checks.append("exact neighbour union " + str(sorted(triggers)))
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, summary_for(set())),
        "no-trigger sensitivity rejected",
    )
    rejects(
        lambda: sensitivity_budget_evidence(
            sensitivity, primary, summary_for({24576}), selected_budgets={24576}
        ),
        "missing required neighbour budget rejected",
    )
    rejects(
        lambda: sensitivity_budget_evidence(
            sensitivity, primary, summary_for({24576}), selected_budgets=set(budgets)
        ),
        "extra untriggered budget rejected",
    )
    bad_run = deepcopy(sensitivity)
    bad_run["runs"][0]["memberships"].pop()
    rejects(lambda: validate_manifest_runs(bad_run, set(budgets)), "missing sensitivity membership rejected")
    missing = summary_for({24576})
    missing["cases"][0]["rows"].pop()
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, missing),
        "missing primary membership rejected",
    )
    duplicate = summary_for({24576})
    duplicate["cases"][0]["rows"].append(duplicate["cases"][0]["rows"][0])
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, duplicate),
        "duplicate primary membership rejected",
    )
    incomplete = summary_for({24576})
    incomplete["cases"] = incomplete["cases"][:-1]
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, incomplete),
        "26-case trigger evidence rejected",
    )
    mismatch = summary_for({24576})
    mismatch["stage"] = "sensitivity"
    rejects(lambda: declared_scope(primary, mismatch), "manifest/summary stage mismatch rejected")
    mismatch = deepcopy(sensitivity)
    mismatch["plan"]["sensitivity"]["adjacent_budget_pairs"] = []
    rejects(
        lambda: sensitivity_budget_evidence(mismatch, primary, summary_for({24576})),
        "different frozen primary/plan rejected",
    )
    duplicate_cases = deepcopy(primary)
    duplicate_cases["cases"][-1] = duplicate_cases["cases"][0]
    rejects(lambda: declared_scope(duplicate_cases, summary_for({24576})), "duplicate planned case rejected")
    pilot = summary_for({24576})
    pilot["complete"] = False
    pilot["cases"] = pilot["cases"][:1]
    assert declared_scope(primary, pilot)[2] is False
    checks.append("one-case pilot remains partial")
    # A short high-coverage pair must not outweigh 26 long pairs:
    # the mean of pair coverages would trigger here, pooled counts must not.
    weighted = summary_for(set())
    for i, case in enumerate(weighted["cases"]):
        for row in case["rows"]:
            n = 1 if i == 0 else 1000
            c = 0 if i == 0 else 900
            if row["role"] == "reset_balance":
                c = 1 if i == 0 else 899
            row.update(scored_frames=n, certified_scored=c, coverage=c / n)
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, weighted),
        "trigger uses frame weighting rather than pair mean",
    )
    # A coverage gain below epsilon does not trigger.
    tiny = summary_for(set())
    for case in tiny["cases"]:
        for row in case["rows"]:
            n = 10**13
            c = 9 * 10**12 + (1 if row["role"] == "reset_balance" else 0)
            row.update(scored_frames=n, certified_scored=c, coverage=c / n)
    rejects(
        lambda: sensitivity_budget_evidence(sensitivity, primary, tiny),
        "sub-epsilon advantage is not a trigger",
    )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ecg-root", type=Path)
    parser.add_argument("--banks", type=Path)
    parser.add_argument(
        "--primary-out",
        type=Path,
        help="Complete matching primary directory; required for sensitivity trigger/subset validation",
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent case-audit processes (default 1); spawned workers use one BLAS thread each",
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if args.self_test:
        if args.out:
            parser.error("--self-test does not read experiment directories")
        result = self_test(workers=args.workers)
    else:
        if args.out is None:
            parser.error("--out is required")
        result = audit_directory(
            args.out,
            ecg_root=args.ecg_root,
            banks_path=args.banks,
            allow_partial=args.allow_partial,
            primary_out=args.primary_out,
            workers=args.workers,
        )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
