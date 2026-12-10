"""Array-level audit of saved certificate outputs against the full-history reference.

Single case:
  python check_reset_balance_results.py result.npz --model model.npz --reference full_reference.npz --features features.npz
"""

from __future__ import annotations
import argparse
from decimal import Decimal, localcontext
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.signal import lfilter

TOL = 5e-11


def mean3(values):
    values = np.asarray(values, float)
    out = values.copy()
    out[1:] += values[:-1]
    out[2:] += values[:-2]
    return out / np.minimum(np.arange(len(values)) + 1, 3)


def _load(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def _pick(data, *names, required=True):
    for name in names:
        if name in data:
            return np.asarray(data[name])
    if required:
        raise ValueError("Missing field: " + "/".join(names))
    return None


def _scalar(data, *names, default=None):
    got = _pick(data, *names, required=False)
    return default if got is None else np.asarray(got).item()


def _unpack(data):
    if "spikes" in data:
        return np.asarray(data["spikes"], bool)
    if "spikes_packed" not in data:
        return None
    shape = tuple(np.asarray(data["spike_shape"], int))
    order = str(_scalar(data, "spike_bitorder", default="little"))
    return (
        np.unpackbits(data["spikes_packed"], bitorder=order)[: math.prod(shape)].reshape(shape).astype(bool)
    )


@lru_cache(maxsize=12)
def reference_ema_constants(alpha, q, rho_tuple, precision=72):
    """High-precision bracket from direct L1 powers.

    Returns a finite W sum and the omitted-tail bound rho**(N+1)*a_N.
    """
    if not 0 < alpha < 1 or not 0 <= q < 1:
        raise ValueError("Invalid alpha/q")
    if any(not 0 < rho < 1 for rho in rho_tuple):
        raise ValueError("EMA decay must be strictly between zero and one")
    count = max(32, max(int(math.ceil(math.log(1e-28) / math.log(rho))) for rho in rho_tuple))
    if count > 100000:
        raise ValueError("Constant check horizon exceeds 100000; supply a tailored check")
    with localcontext() as ctx:
        ctx.prec = precision
        beta = Decimal(1) - Decimal.from_float(float(alpha))
        weights = []
        previous = Decimal(0)
        current = Decimal(1)
        for lag in range(1, count + 1):
            following = Decimal(lag + 1) ** beta
            weights.append(2 * current - previous - following)
            previous, current = current, following
        a_n = current - previous
        rows = []
        for decay in rho_tuple:
            rho = Decimal.from_float(float(decay))
            power = rho
            partial = Decimal(0)
            for weight in weights:
                partial += weight * power
                power *= rho
            omitted = power * a_n
            qd = Decimal.from_float(float(q))
            # W_true lies between partial and partial+omitted. The lower P
            # below is sufficient to reject an under-sized analytic constant.
            p_low = 1 - qd + 2 * qd * (1 - partial - omitted)
            p_high = 1 - qd + 2 * qd * (1 - partial)
            rows.append(
                dict(
                    W_partial=str(partial),
                    W_tail_upper=str(omitted),
                    analytic_P_lower=str(p_low),
                    analytic_P_upper=str(p_high),
                )
            )
    return dict(reference_terms=count, decimal_precision=precision, filters=rows)


def audit_constant_table(alpha, q, rho, p, k):
    rho, p, k = (np.asarray(x, float) for x in (rho, p, k))
    if p.shape != rho.shape or k.shape != rho.shape:
        raise AssertionError("P/K must have one entry per filter, not per neuron/group")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(k)) and np.all(p >= 0)):
        raise AssertionError("Invalid P/K constants")
    # Infinite EMA mass K=1.
    if np.any(k < 1.0):
        raise AssertionError("Declared infinite-mass EMA K is below one")
    ref = reference_ema_constants(float(alpha), float(q), tuple(map(float, rho)))
    # The 5e-11 containment tolerance must not excuse an undersized P.
    for index, row in enumerate(ref["filters"]):
        with localcontext() as ctx:
            ctx.prec = 80
            if Decimal.from_float(float(p[index])) < Decimal(row["analytic_P_lower"]) - Decimal("1e-25"):
                raise AssertionError(f"P[{index}] is below the analytic EMA bound")
    return ref


def balance_radius(head, theta, p, k, error_max, forcing_group_max):
    head = np.asarray(head, float)
    e = np.asarray(error_max, float)
    f = np.asarray(forcing_group_max, float)
    if e.ndim != 2 or f.ndim != 2 or len(e) != len(f):
        raise ValueError("Expected Emax[T,D] and Fmax[T,G]")
    t, d = e.shape
    m = len(p)
    if head.size != d * m or not 1 <= f.shape[1] <= d or theta <= 0:
        raise ValueError("Head, theta or group shape mismatch")
    mapping = np.arange(d) * f.shape[1] // d
    # Vectorized form; the solvers use scalar streaming loops.
    return (
        np.sum(
            np.abs(head.reshape(d, m))[None, :, :]
            * (
                e[:, :, None] * np.asarray(p)[None, None, :]
                + f[:, mapping, None] * np.asarray(k)[None, None, :]
            ),
            axis=(1, 2),
        )
        / theta
    )


def forcing_allowance_from_history(voltage, spikes, fit, q, theta):
    """Replay the nominal magnitude allowance with linear filters."""
    post = np.asarray(voltage, float) - theta * np.asarray(spikes, float)
    recent = int(fit["recent"])
    delayed = np.zeros_like(post)
    if len(post) > recent + 1:
        delayed[recent + 1 :] = np.abs(post[: -(recent + 1)])
    tail = np.zeros_like(post)
    for weight, pole in zip(fit["weights"], fit["rho"]):
        tail += lfilter([float(weight)], [1.0, -float(pole)], delayed, axis=0)
    epsilon = float(fit["epsilon"])
    return q * epsilon * tail / (1 - epsilon) + 2e-12 * (1 + np.abs(voltage))


def _longest(cert, mask, h):
    edges = np.diff(np.r_[False, ~cert, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return max(
        (float((end - start) * h) for start, end in zip(starts, ends) if np.any(mask[start:end])), default=0.0
    )


def audit_file(
    result_path,
    model_path,
    *,
    baseline_path=None,
    reference_path=None,
    features_path=None,
    metadata_path=None,
    tolerance=TOL,
    nominal_fit=None,
    original_path=None,
):
    r = _load(result_path)
    model = _load(model_path)
    external = _load(baseline_path) if baseline_path else None
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig")) if metadata_path else {}
    checks, skipped = [], []

    def require(condition, message):
        if not bool(condition):
            raise AssertionError(message)
        checks.append(message)

    def close(a, b, message, atol=tolerance):
        require(np.asarray(a).shape == np.asarray(b).shape, message + ": shape")
        require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), message + ": finite")
        gap = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)), initial=0.0))
        require(gap <= atol, message + f": max error {gap:.4g}")
        return gap

    z = _pick(r, "logit").astype(float)
    n = len(z)
    alpha = float(model["alpha"])
    h = float(model["h"])
    leak = float(model["leak"])
    theta = float(model["threshold"])
    threshold = float(model["probability_threshold"])
    gamma_h = h ** (-alpha) / math.gamma(2 - alpha)
    q = gamma_h / (gamma_h + leak)
    rho = np.exp(-h / np.asarray(model["taus"], float))
    head = np.asarray(model["head"], float)
    d = head.size // len(rho)
    p = _pick(r, "balance_P", "P", required=False)
    k = _pick(r, "balance_K", "K", required=False)
    constants = metadata.get("balance_constants", metadata.get("constants", {}))
    if p is None and "P" in constants:
        p = np.asarray(constants["P"], float)
    if k is None and "K" in constants:
        k = np.asarray(constants["K"], float)
    if p is None or k is None:
        raise ValueError("P/K constants are required as numeric NPZ arrays or JSON metadata")
    constant_reference = audit_constant_table(alpha, q, rho, p, k)
    checks.append("P/K pass independent high-precision analytic check")
    for field, expected in [("balance_q", q), ("balance_alpha", alpha), ("balance_rho", rho)]:
        if field in r:
            close(r[field], expected, field + " matches frozen model", atol=2e-15)
    horizon = _scalar(r, "balance_H", "balance_horizon", default=constants.get("horizon", constants.get("H")))
    if horizon is None:
        skipped.append("Finite bank horizon not embedded; check runner manifest")
    else:
        require(n <= int(horizon) + 1, "T-1 within declared bank horizon")
    j_terms = _scalar(r, "balance_J", default=constants.get("J", constants.get("terms")))
    if j_terms is not None and horizon is not None:
        require(1 <= int(j_terms) <= int(horizon), "Positive finite sum J within horizon")

    oldlo = _pick(r, "baseline_logit_lower", "old_logit_lower", required=False)
    oldhi = _pick(r, "baseline_logit_upper", "old_logit_upper", required=False)
    if oldlo is None or oldhi is None:
        if external is None:
            raise ValueError("Need baseline logit bounds or --baseline")
        oldlo, oldhi = external["logit_lower"], external["logit_upper"]
    radius = _pick(r, "balance_radius", "reset_balance_radius", "r_link").astype(float)
    require(
        radius.shape == z.shape and np.all(np.isfinite(radius)) and np.all(radius >= 0),
        "Balance radius shape/positivity",
    )
    purelo, purehi = z - radius, z + radius
    lo, hi = _pick(r, "logit_lower"), _pick(r, "logit_upper")
    require(np.all(lo <= hi + tolerance), "Final logit intervals nonempty")
    close(lo, np.maximum(oldlo, purelo), "Final lower is max of two lower endpoints")
    close(hi, np.minimum(oldhi, purehi), "Final upper is min of two upper endpoints")
    require(
        np.all(lo >= oldlo - tolerance) and np.all(hi <= oldhi + tolerance),
        "Final interval is nested in baseline",
    )
    for name, value in [("balance_logit_lower", purelo), ("balance_logit_upper", purehi)]:
        if name in r:
            close(r[name], value, name + " is pure balance endpoint")

    emax = _pick(r, "error_max", "balance_error_max", required=False)
    fmax = _pick(r, "forcing_group_max", "forcing_max_group", required=False)
    if emax is None or fmax is None or np.asarray(emax).size == 0 or np.asarray(fmax).size == 0:
        skipped.append(
            "Full Emax/Fmax snapshots absent: radius and update order cannot be independently replayed"
        )
    else:
        require(emax.shape == (n, d), "Emax diagnostic dimensions")
        require(fmax.ndim == 2 and len(fmax) == n, "Fmax diagnostic dimensions")
        require(np.all(emax >= 0) and np.all(fmax >= 0), "Emax/Fmax nonnegative")
        require(
            np.all(np.diff(emax, axis=0) >= 0) and np.all(np.diff(fmax, axis=0) >= 0),
            "Max ledgers are nondecreasing",
        )
        computed_raw = balance_radius(head, theta, p, k, emax, fmax)
        computed = computed_raw + 2e-12 * (1.0 + np.abs(z) + computed_raw)
        close(
            radius,
            computed,
            "Balance radius independently reconstructed",
            atol=max(tolerance, 2e-12 * float(computed.max(initial=0.0))),
        )
        epost = _pick(r, "error_post", "radius_post", required=False)
        if epost is not None and epost.shape == (n, d):
            center = _pick(r, "center_post", required=False)
            # Center-on would require max(abs(center)+radius), never radius alone.
            postbound = (
                np.abs(center) + epost if center is not None and center.shape == epost.shape else epost
            )
            close(emax, np.maximum.accumulate(postbound, axis=0), "Emax includes current post-reset bound")
        else:
            skipped.append("Full post-reset bounds absent: Emax exact update not checked")
        allowance = _pick(r, "forcing_allowance", "forcing_bound", required=False)
        if nominal_fit is not None:
            voltage = _pick(r, "voltage")
            spikes = _unpack(r)
            require(
                spikes is not None and voltage.shape == (n, d),
                "Full candidate voltage/spikes available for forcing audit",
            )
            independently_forcing = forcing_allowance_from_history(voltage, spikes, nominal_fit, q, theta)
            close(
                allowance,
                independently_forcing,
                "Forcing allowance independently reconstructed from old history",
                atol=1e-18,
            )
        else:
            skipped.append("Nominal bank not supplied: absolute forcing formula not independently replayed")
        if allowance is not None and allowance.shape == (n, d):
            groups = fmax.shape[1]
            mapping = np.arange(d) * groups // d
            grouped = np.column_stack([np.max(allowance[:, mapping == g], axis=1) for g in range(groups)])
            close(fmax, np.maximum.accumulate(grouped, axis=0), "Fmax includes current forcing allowance")
        else:
            skipped.append("Full forcing allowance absent: Fmax exact update not checked")

    score = mean3(expit(z))
    alarm = _pick(r, "alarm").astype(bool)
    close(
        (
            _pick(r, "score", "alarm_score", required=False)
            if any(x in r for x in ("score", "alarm_score"))
            else score
        ),
        score,
        "Candidate trailing sigmoid mean",
    )
    require(np.array_equal(alarm, score >= threshold), "Candidate alarm uses >= threshold")
    scorelo, scorehi = mean3(expit(lo)), mean3(expit(hi))
    close(_pick(r, "lower", "alarm_score_lower"), scorelo, "Final score lower from three sigmoid endpoints")
    close(_pick(r, "upper", "alarm_score_upper"), scorehi, "Final score upper from three sigmoid endpoints")
    cert = _pick(r, "alarm_certified").astype(bool)
    expected = (alarm & (scorelo >= threshold)) | (~alarm & (scorehi < threshold))
    require(np.array_equal(cert, expected), "Final certification explicitly matches candidate alarm")
    oldsl, oldsu = mean3(expit(oldlo)), mean3(expit(oldhi))
    oldcert = (alarm & (oldsl >= threshold)) | (~alarm & (oldsu < threshold))
    require(not np.any(oldcert & ~cert), "No baseline certifications lost")
    for prefix, blo, bhi in [("baseline", oldlo, oldhi), ("balance", purelo, purehi)]:
        sl, su = mean3(expit(blo)), mean3(expit(bhi))
        for suffix, value in [("alarm_score_lower", sl), ("alarm_score_upper", su)]:
            if prefix + "_" + suffix in r:
                close(r[prefix + "_" + suffix], value, prefix + " " + suffix)
        key = prefix + "_alarm_certified"
        if key in r:
            pred = (alarm & (sl >= threshold)) | (~alarm & (su < threshold))
            require(np.array_equal(r[key].astype(bool), pred), prefix + " certification matching")

    if external is not None:
        for field in ("logit", "alarm"):
            require(np.array_equal(r[field], external[field]), "Candidate " + field + " unchanged bitwise")
        rs, bs = _unpack(r), _unpack(external)
        if rs is not None and bs is not None:
            require(np.array_equal(rs, bs), "Candidate spikes unchanged bitwise")
        close(oldlo, external["logit_lower"], "Embedded baseline lower matches separate baseline", atol=0.0)
        close(oldhi, external["logit_upper"], "Embedded baseline upper matches separate baseline", atol=0.0)
        if "internal_certified_packed" in r and "internal_certified_packed" in external:
            require(
                np.array_equal(r["internal_certified_packed"], external["internal_certified_packed"]),
                "Internal unknown mask unchanged",
            )
    else:
        skipped.append("Separate baseline absent: external bitwise candidate/internal-mask audit skipped")
    mask = np.ones(n, bool)
    if features_path:
        features = _load(features_path)
        mask = np.asarray(features["mask"], bool) & np.isin(features["y"], [0, 1])
        require(mask.shape == (n,), "Frozen feature scoring mask length")
        if "scored_mask" in r:
            require(np.array_equal(r["scored_mask"], mask), "Saved scoring mask equals features")
    elif "scored_mask" in r:
        mask = np.asarray(r["scored_mask"], bool)
        skipped.append("Scoring mask not independently checked against features")
    if reference_path:
        reference = _load(reference_path)
        rz = np.asarray(reference["logit"], float)
        require(rz.shape == z.shape, "Reference output length")
        require(
            np.all(rz >= lo - tolerance) and np.all(rz <= hi + tolerance),
            "Reference logits contained within diagnostic tolerance",
        )
        refscore = mean3(expit(rz))
        require(
            np.all(refscore >= scorelo - tolerance) and np.all(refscore <= scorehi + tolerance),
            "Reference scores contained within diagnostic tolerance",
        )
        refalarm = np.asarray(reference.get("alarm", refscore >= threshold), bool)
        require(not np.any(cert & (alarm != refalarm)), "Zero wrong certified alarms")
    else:
        skipped.append("Reference absent: no containment/wrong-cert audit")
    numeric = _scalar(r, "numeric_bytes", default=metadata.get("numeric_bytes"))
    if numeric is None and "state_bytes" in r and "kernel_bytes" in r:
        numeric = int(np.asarray(r["state_bytes"]).item()) + int(np.asarray(r["kernel_bytes"]).item()) + 96
    if numeric is not None:
        require(int(numeric) <= 65536, "Numeric-history budget <=64KiB")
    else:
        skipped.append("Storage ledger absent: budget checked separately from runner metadata")
    extra = _scalar(r, "balance_extra_bytes", default=metadata.get("balance_extra_bytes"))
    if extra is not None:
        groups = (
            fmax.shape[1]
            if fmax is not None and fmax.ndim == 2 and fmax.size
            else int(_scalar(r, "groups", default=32))
        )
        require(int(extra) == (groups + 2 * len(rho)) * 8, "G+2M added storage ledger")
    internal = _pick(r, "certified", required=False)
    if internal is None and "internal_certified_packed" in r:
        internal = (
            np.unpackbits(r["internal_certified_packed"], bitorder="little")[: n * d]
            .reshape(n, d)
            .astype(bool)
        )
    first = None
    if internal is not None and internal.shape == (n, d):
        internal = np.asarray(internal, bool)
        unknown = np.argwhere(~internal)
        first = unknown[0].tolist() if len(unknown) else None
        if "first_unknown" in r:
            declared = np.asarray(r["first_unknown"], int).tolist()
            require(
                declared == (first if first is not None else [-1, -1]), "First unknown equals internal mask"
            )
        if "voltage" in r and "error_pre" in r:
            v = np.asarray(r["voltage"])
            b = np.asarray(r["error_pre"])
            predicate = (v + b < theta) | (v - b >= theta)
            require(np.array_equal(internal, predicate), "Internal mask uses frozen endpoint predicate")
            if "error_post" in r:
                u = v - theta * (v >= theta)
                image_lo = np.minimum(v - b, 0.0)
                image_hi = np.maximum(theta, v + b - theta)
                image_radius = np.maximum(abs(image_lo - u), abs(image_hi - u))
                rounding = 8 * np.finfo(float).eps * (1 + abs(v) + b + theta + abs(u))
                expected_post = np.where(predicate, b, np.minimum(b + theta, image_radius + rounding))
                close(
                    r["error_post"],
                    expected_post,
                    "Post-reset radius independently reconstructed",
                    atol=1e-12,
                )
    else:
        skipped.append("Internal mask absent: first-unknown and post-unknown recovery not audited")
    after = np.arange(n) >= (first[0] if first is not None else n)
    reference = _load(reference_path) if reference_path else None
    refz = np.asarray(reference["logit"]) if reference is not None else None
    refs = mean3(expit(refz)) if reference is not None else None
    refa = np.asarray(reference.get("alarm", refs >= threshold), bool) if reference is not None else None

    def metrics(c, zl, zu, sl, su):
        wrong = int(np.sum(c & (alarm != refa))) if refa is not None else None
        lexcess = float(max(0.0, np.max(zl - refz), np.max(refz - zu))) if refz is not None else None
        sexcess = float(max(0.0, np.max(sl - refs), np.max(refs - su))) if refs is not None else None
        violations = (
            int(
                np.sum(
                    (zl > refz + tolerance)
                    | (zu < refz - tolerance)
                    | (sl > refs + tolerance)
                    | (su < refs - tolerance)
                )
            )
            if refz is not None
            else None
        )
        return dict(
            frames=n,
            scored_frames=int(mask.sum()),
            certified_scored=int(np.sum(c & mask)),
            coverage=float(np.mean(c[mask])) if np.any(mask) else None,
            all_frame_coverage=float(np.mean(c)),
            uncertain_events=int((~internal).sum()) if internal is not None else None,
            first_unknown=first,
            after_unknown_scored_frames=int(np.sum(after & mask)),
            certified_after_unknown_scored=int(np.sum(c & after & mask)),
            newly_recovered=int(np.sum(~oldcert & c & after & mask)),
            gained_certifications=int(np.sum(~oldcert & c & mask)),
            lost_certifications=int(np.sum(oldcert & ~c)),
            longest_unknown_seconds=_longest(c, mask, h),
            wrong_certified=wrong,
            max_logit_excess=lexcess,
            max_score_excess=sexcess,
            violations_beyond_slack=violations,
            max_logit_width=float(np.max(zu - zl, initial=0.0)),
            max_score_width=float(np.max(su - sl, initial=0.0)),
        )

    pure_sl, pure_su = mean3(expit(purelo)), mean3(expit(purehi))
    pure_cert = (alarm & (pure_sl >= threshold)) | (~alarm & (pure_su < threshold))
    baseline_metrics = metrics(oldcert, oldlo, oldhi, oldsl, oldsu)
    intersection_metrics = metrics(cert, lo, hi, scorelo, scorehi)
    pure_metrics = metrics(pure_cert, purelo, purehi, pure_sl, pure_su)
    unknown_scored = ~oldcert & after & mask
    oldwidth = oldhi - oldlo
    newwidth = hi - lo
    mechanism_metrics = dict(
        first_unknown=first,
        balance_only_coverage=pure_metrics["coverage"],
        balance_only_wrong=pure_metrics["wrong_certified"],
        balance_only_recovered=pure_metrics["newly_recovered"],
        narrower_logit_frames=int(np.sum((newwidth < oldwidth - tolerance) & after & mask)),
        old_unknown_after_frames=int(unknown_scored.sum()),
        median_old_unknown_logit_width=(
            float(np.median(oldwidth[unknown_scored])) if np.any(unknown_scored) else None
        ),
        median_new_unknown_logit_width=(
            float(np.median(newwidth[unknown_scored])) if np.any(unknown_scored) else None
        ),
    )
    original = _load(original_path) if original_path else None
    if original is not None:
        candidate_spikes = _unpack(r)
        original_spikes = _unpack(original)
        differences = dict(
            candidate_original_spike_differences=int(np.sum(candidate_spikes != original_spikes)),
            candidate_original_alarm_differences=int(np.sum(alarm != original["alarm"])),
        )
        if reference is not None:
            differences["candidate_reference_spike_differences"] = int(
                np.sum(candidate_spikes != _unpack(reference))
            )
        baseline_metrics.update(differences)
        intersection_metrics.update(differences)
    ledger = dict(
        numeric_bytes=int(numeric) if numeric is not None else None,
        state_bytes=int(_scalar(r, "state_bytes", default=0)),
        kernel_bytes=int(_scalar(r, "kernel_bytes", default=0)),
        extra_bytes=int(extra) if extra is not None else None,
    )
    return dict(
        passed=True,
        result=str(result_path),
        checks=checks,
        skipped=skipped,
        frames=n,
        scored_frames=int(mask.sum()),
        baseline_certified_scored=int(np.sum(oldcert & mask)),
        certified_scored=int(np.sum(cert & mask)),
        gained_scored=int(np.sum(cert & ~oldcert & mask)),
        lost_scored=int(np.sum(~cert & oldcert & mask)),
        coverage=float(np.mean(cert[mask])) if np.any(mask) else None,
        longest_unknown_seconds=_longest(cert, mask, h),
        max_score_radius=float(np.max(np.maximum(score - scorelo, scorehi - score), initial=0.0)),
        constant_reference=constant_reference,
        constants_used=dict(P=p.tolist(), K=k.tolist(), rho=rho.tolist()),
        baseline_metrics=baseline_metrics,
        intersection_metrics=intersection_metrics,
        mechanism_metrics=mechanism_metrics,
        ledger=ledger,
        scope="Independent saved-array audit; real-arithmetic analytic constants checked at high precision. Not directed-rounding certification.",
    )


def audit_directory(out, *, ecg_root=None, tolerance=TOL):
    """Audit every paired NPZ, summary row and baseline archive."""
    out = Path(out)
    root = Path(ecg_root) if ecg_root else Path(__file__).resolve().parents[1]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8-sig"))
    frozen = json.loads((root / "protocol/frozen_adaptive_v4.json").read_text(encoding="utf-8-sig"))
    defect = json.loads((root / "protocol/signed_defect_bank_v1.json").read_text(encoding="utf-8-sig"))
    if not summary.get("complete"):
        raise AssertionError("Suite summary is not complete")
    backends = ["old_fullfine64", "positive_refit_fullfine"]
    if manifest.get("backends") != backends:
        raise AssertionError("Unexpected backend plan")

    def key(case):
        return (str(case["dataset"]), str(case["record"]), int(case["seed"]))

    cases = summary["cases"]
    if [key(c) for c in cases] != [key(c) for c in manifest["cases"]]:
        raise AssertionError("Summary case sequence differs from frozen run manifest")
    if len(set(map(key, cases))) != len(cases):
        raise AssertionError("Duplicate cases")
    stage = manifest["stage"]
    protocol = manifest["protocol"]
    selected = (
        protocol["cases"]["development"]
        if stage == "mechanism"
        else (
            protocol["cases"]["validation"]
            if stage == "validation"
            else protocol["cases"]["development"] + protocol["cases"]["validation"]
        )
    )
    if [key(c) for c in cases] != [key(c) for c in selected]:
        raise AssertionError("Cases differ from frozen prototype selection")

    def compare(actual, expected, location):
        if expected is None:
            if actual is not None:
                raise AssertionError(location + ": expected null")
        elif isinstance(expected, (list, tuple)):
            if actual != expected:
                raise AssertionError(location + ": list mismatch")
        elif isinstance(expected, (int, bool)):
            if actual != expected:
                raise AssertionError(location + ": integer mismatch")
        elif isinstance(expected, float):
            if not np.isfinite(actual) or abs(float(actual) - expected) > max(2e-11, 2e-12 * abs(expected)):
                raise AssertionError(location + f": numeric mismatch {actual} vs {expected}")
        elif actual != expected:
            raise AssertionError(location + ": mismatch")

    reports = []
    for case in cases:
        ds, rec, seed = key(case)
        folder = out / ds / str(seed) / rec
        local = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
        if local != case:
            raise AssertionError("Aggregate and per-case summaries differ: " + str(folder))
        rows = case["rows"]
        required_arms = {backend + suffix for backend in backends for suffix in ("", "_balance")}
        if len(rows) != 4 or {row["arm"] for row in rows} != required_arms:
            raise AssertionError("Each case needs exactly four frozen arms")
        historical = (
            root
            / "results"
            / ("signed_defect_v1_mechanism" if seed == 321 else "signed_defect_simple_validation")
            / ds
            / str(seed)
            / rec
        )
        original = historical / "old_fullfine64.npz"
        previous = json.loads((historical / "summary.json").read_text(encoding="utf-8-sig"))
        for backend in backends:
            fit = (
                dict(frozen["banks"]["64"])
                if backend == "old_fullfine64"
                else dict(defect["positive_refitted_fit"])
            )
            if backend == "old_fullfine64":
                fit["epsilon"] += 1e-14
            report = audit_file(
                folder / (backend + ".npz"),
                root / f"results/task/models/fexternal_frac_a06_s{seed}.npz",
                baseline_path=historical / (backend + ".npz"),
                reference_path=root
                / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz",
                features_path=root / f"data/features/{ds}/{rec}.npz",
                tolerance=tolerance,
                nominal_fit=fit,
                original_path=original,
            )
            report.update(dataset=ds, record=rec, seed=seed, backend=backend)
            k_modes = len(fit["weights"])
            q_modes = len(frozen["error_banks"]["16"]["weights"])
            with np.load(
                root / f"results/task/models/fexternal_frac_a06_s{seed}.npz", allow_pickle=False
            ) as model:
                m = len(model["taus"])
                d = model["head"].size // m
            recent = int(fit["recent"])
            groups = 32
            base_state = 8 * (2 * k_modes * d + q_modes * d + recent * d + d + 3 * m)
            base_kernel = 8 * (recent + 2 * k_modes + 2 * q_modes + m)
            base_numeric = base_state + base_kernel + 96
            augmented_numeric = base_numeric + 8 * (groups + 2 * m)
            compare(report["ledger"]["numeric_bytes"], augmented_numeric, "NPZ numeric ledger")
            compare(report["ledger"]["state_bytes"], base_state + 8 * groups, "NPZ state ledger")
            compare(report["ledger"]["kernel_bytes"], base_kernel + 16 * m, "NPZ kernel ledger")
            compare(report["ledger"]["extra_bytes"], 8 * (groups + 2 * m), "NPZ extra ledger")
            for augmented in (False, True):
                arm = backend + ("_balance" if augmented else "")
                row = next(r for r in rows if r["arm"] == arm)
                if key(row) != key(case) or row["backend"] != backend or bool(row["augmented"]) != augmented:
                    raise AssertionError("Arm identity mismatch")
                metrics = report["intersection_metrics" if augmented else "baseline_metrics"]
                for field, value in metrics.items():
                    if field in row:
                        compare(row[field], value, arm + "/" + field)
                    else:
                        raise AssertionError("Summary metric missing: " + field)
                compare(
                    row["numeric_bytes"],
                    augmented_numeric if augmented else base_numeric,
                    arm + "/numeric_bytes",
                )
                compare(row["baseline_identity"], True, arm + "/baseline_identity")
                repeats = np.asarray(row["warm_seconds_3"], float)
                if repeats.shape != (3,) or not np.all(np.isfinite(repeats)) or np.any(repeats <= 0):
                    raise AssertionError("Warm timing needs three positive finite calls")
                compare(row["warm_median"], float(np.median(repeats)), arm + "/warm_median")
                if augmented:
                    if 8 * sum(row["state_items"].values()) != report["ledger"]["state_bytes"]:
                        raise AssertionError("Summary state-item sum disagrees with NPZ")
                    if 8 * sum(row["kernel_items"].values()) != report["ledger"]["kernel_bytes"]:
                        raise AssertionError("Summary kernel-item sum disagrees with NPZ")
            oldrow = next(row for row in previous["rows"] if row["arm"] == backend)
            for field in ("uncertain_events", "certified_scored", "coverage"):
                compare(report["baseline_metrics"][field], oldrow[field], "prior archive/" + field)
            mechanism = next(row for row in case["mechanisms"] if row["backend"] == backend)
            for field, value in report["mechanism_metrics"].items():
                compare(mechanism[field], value, backend + "/mechanism/" + field)
            for field in ("P", "K"):
                if not np.allclose(
                    mechanism["constants"][field], report["constants_used"][field], rtol=0, atol=0
                ):
                    raise AssertionError("Summary kernel constants differ from NPZ")
            reports.append(report)
            print(
                f'AUDITED {ds}/{rec}/{seed}/{backend}: gained={report["intersection_metrics"]["newly_recovered"]}',
                flush=True,
            )
    return dict(
        passed=True,
        complete=True,
        cases=len(cases),
        paired_npz=len(reports),
        primary_rows=4 * len(cases),
        newly_recovered=sum(r["intersection_metrics"]["newly_recovered"] for r in reports),
        reports=reports,
        scope="Independent saved-array, analytic-kernel and summary audit. No solver import or inference; no directed-rounding claim.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, help="Completed experiment directory to audit")
    parser.add_argument(
        "--ecg-root", type=Path, help="ECG artifact root; defaults to this code directory parent"
    )
    parser.add_argument("--model", type=Path)
    for name in ("baseline", "reference", "features", "metadata", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--tolerance", type=float, default=TOL)
    args = parser.parse_args()
    if args.out:
        if args.result or args.model:
            parser.error("--out is separate from single-result mode")
        report = audit_directory(args.out, ecg_root=args.ecg_root, tolerance=args.tolerance)
    else:
        if args.result is None or args.model is None:
            parser.error("Single-result mode needs result and --model")
        report = audit_file(
            args.result,
            args.model,
            baseline_path=args.baseline,
            reference_path=args.reference,
            features_path=args.features,
            metadata_path=args.metadata,
            tolerance=args.tolerance,
        )
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
