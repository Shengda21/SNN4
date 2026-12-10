"""Frame-level and AF-episode detection metrics."""

from collections import deque
import numpy as np


def causal_alarm(probability, prediction_valid=None, threshold=0.5, trailing_frames=3):
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1:
        raise ValueError("probability must be a one-dimensional stream")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0,1]")
    if int(trailing_frames) != trailing_frames or trailing_frames < 1:
        raise ValueError("trailing_frames must be a positive integer")
    pv = np.isfinite(p) if prediction_valid is None else np.asarray(prediction_valid, dtype=bool)
    if pv.shape != p.shape:
        raise ValueError("prediction_valid shape mismatch")
    if np.any(pv & (~np.isfinite(p) | (p < 0) | (p > 1))):
        raise ValueError("valid probabilities must be finite and in [0,1]")
    score = np.full(p.shape, np.nan)
    alarm = np.zeros(p.shape, dtype=bool)
    history = deque()
    running = 0.0
    for i, value in enumerate(p):
        if not pv[i]:
            history.clear()
            running = 0.0
            continue
        history.append(float(value))
        running += value
        if len(history) > trailing_frames:
            running -= history.popleft()
        score[i] = running / len(history)
        alarm[i] = score[i] >= threshold
    return score, alarm, pv.copy()


def _divide(a, b):
    return float(a / b) if b else None


def _frame(y, alarm, valid, dt):
    y = y.astype(bool)
    tp = int(np.count_nonzero(valid & y & alarm))
    fn = int(np.count_nonzero(valid & y & ~alarm))
    fp = int(np.count_nonzero(valid & ~y & alarm))
    tn = int(np.count_nonzero(valid & ~y & ~alarm))
    sensitivity = _divide(tp, tp + fn)
    specificity = _divide(tn, tn + fp)
    return dict(
        tp_seconds=tp * dt,
        fn_seconds=fn * dt,
        fp_seconds=fp * dt,
        tn_seconds=tn * dt,
        sensitivity=sensitivity,
        specificity=specificity,
        precision=_divide(tp, tp + fp),
        f1=_divide(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(
            None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2
        ),
        accuracy=_divide(tp + tn, tp + tn + fp + fn),
        valid_seconds=(tp + tn + fp + fn) * dt,
    )


def _ranking(y, p, valid):
    labels = y[valid].astype(bool)
    scores = p[valid]
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not len(labels):
        return dict(auroc=None, auprc_average_precision=None)
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(scores) - 1]
    tp = np.cumsum(labels)[ends].astype(float)
    fp = (ends + 1) - tp
    if positive and negative:
        tpr = np.r_[0.0, tp / positive]
        fpr = np.r_[0.0, fp / negative]
        auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))
    else:
        auc = None
    if positive:
        recall = tp / positive
        precision = tp / (tp + fp)
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    else:
        ap = None
    return dict(auroc=auc, auprc_average_precision=ap)


def _episodes(active, valid, times, dt):
    """Observed positive runs; unknown gaps truncate, never bridge, scoring runs."""
    on = np.asarray(active, dtype=bool) & valid
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    ends = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
    episodes = []
    for a, b in zip(starts, ends):
        episodes.append(
            dict(
                start_index=int(a),
                end_index_exclusive=int(b),
                start_seconds=float(times[a] - dt),
                end_seconds=float(times[b - 1]),
                first_decision_seconds=float(times[a]),
                duration_seconds=float((b - a) * dt),
                left_truncated=bool(a == 0 or not valid[a - 1]),
                right_truncated=bool(b == len(on) or not valid[b]),
            )
        )
    return episodes


def _match(truth, alarms):
    """Deterministic maximum-cardinality one-to-one strict temporal overlap."""
    candidates = []
    start = 0
    for t in truth:
        while start < len(alarms) and alarms[start]["end_seconds"] <= t["start_seconds"]:
            start += 1
        adjacent = []
        for j in range(start, len(alarms)):
            p = alarms[j]
            if p["start_seconds"] >= t["end_seconds"]:
                break
            if min(t["end_seconds"], p["end_seconds"]) > max(t["start_seconds"], p["start_seconds"]):
                adjacent.append(j)
        candidates.append(adjacent)
    truth_match = {}
    alarm_match = {}
    for initial in range(len(truth)):
        queue = deque([initial])
        seen_truth = {initial}
        parent_alarm = {}
        free = None
        while queue and free is None:
            t = queue.popleft()
            for a in candidates[t]:
                if a in parent_alarm:
                    continue
                parent_alarm[a] = t
                if a not in alarm_match:
                    free = a
                    break
                other = alarm_match[a]
                if other not in seen_truth:
                    seen_truth.add(other)
                    queue.append(other)
        if free is not None:
            a = free
            while True:
                t = parent_alarm[a]
                old = truth_match.get(t)
                truth_match[t] = a
                alarm_match[a] = t
                if old is None:
                    break
                a = old
    return [(t, truth_match[t]) for t in sorted(truth_match)]


def _episode_metrics(truth, alarms, valid_seconds, negative_seconds):
    pairs = _match(truth, alarms)
    matched = len(pairs)
    false = len(alarms) - matched
    delays = []
    preexisting = 0
    unknown_onset_matched = 0
    for t, a in pairs:
        episode = truth[t]
        prediction = alarms[a]
        if episode["left_truncated"]:
            unknown_onset_matched += 1
            continue
        first = max(episode["start_seconds"], prediction["first_decision_seconds"])
        delays.append(max(0.0, first - episode["start_seconds"]))
        preexisting += int(prediction["first_decision_seconds"] <= episode["start_seconds"])
    return dict(
        truth_episode_count=len(truth),
        predicted_alarm_count=len(alarms),
        matched_episode_count=matched,
        missed_episode_count=len(truth) - matched,
        false_alarm_count=false,
        episode_sensitivity=_divide(matched, len(truth)),
        event_precision=_divide(matched, len(alarms)),
        event_f1=_divide(2 * matched, len(truth) + len(alarms)),
        false_alarms_per_monitoring_hour=_divide(false, valid_seconds / 3600),
        false_alarms_per_non_af_hour=_divide(false, negative_seconds / 3600),
        matched_pairs=[dict(truth_index=t, alarm_index=a) for t, a in pairs],
        detection_delays_seconds=delays,
        detection_delay_mean_seconds=float(np.mean(delays)) if delays else None,
        detection_delay_median_seconds=float(np.median(delays)) if delays else None,
        detection_delay_max_seconds=float(max(delays)) if delays else None,
        delay_eligible_detected_episode_count=len(delays),
        detected_unknown_onset_excluded_from_delay=unknown_onset_matched,
        preexisting_alarm_matches=preexisting,
        left_truncated_truth_count=sum(t["left_truncated"] for t in truth),
        right_truncated_truth_count=sum(t["right_truncated"] for t in truth),
    )


def compute_stream_metrics(
    times,
    y,
    probability,
    valid=None,
    threshold=0.5,
    trailing_frames=3,
    episode_min_seconds=30.0,
    sample_period=None,
    reference_probability=None,
    reference_alarm=None,
    prediction_valid=None,
):
    """Score one record. Inputs use uniform seconds and endpoint binary labels.

    valid is the evaluation mask. prediction_valid independently denotes usable
    predictions, so unknown labels cannot change causal smoothing or alarms.
    Return JSON-compatible metrics plus explicit truth/alarm episode tables.
    Reference probabilities use the same causal aggregation and prediction mask.
    Reference alarm is an already causal, unfiltered binary stream.
    """
    t = np.asarray(times, dtype=float)
    labels = np.asarray(y, dtype=float)
    p = np.asarray(probability, dtype=float)
    if t.ndim != 1 or labels.shape != t.shape or p.shape != t.shape:
        raise ValueError("times, y, probability must be equally sized one-dimensional streams")
    if len(t) == 0:
        raise ValueError("at least one frame is required")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    if sample_period is None:
        if len(t) < 2:
            raise ValueError("sample_period required for a single frame")
        dt = float(t[1] - t[0])
    else:
        dt = float(sample_period)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("sample period must be positive")
    if len(t) > 1 and not np.allclose(np.diff(t), dt, rtol=1e-8, atol=1e-9):
        raise ValueError("times must be uniformly increasing")
    if not np.isfinite(episode_min_seconds) or episode_min_seconds < 0:
        raise ValueError("episode_min_seconds must be nonnegative")
    known = (labels == 0) | (labels == 1)
    if np.any(~known & ~(np.isnan(labels) | (labels == -1))):
        raise ValueError("labels must be 0, 1, or unknown (-1/NaN)")
    requested = np.ones(t.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if requested.shape != t.shape:
        raise ValueError("valid shape mismatch")
    score, alarm, pv = causal_alarm(p, prediction_valid, threshold, trailing_frames)
    mask = requested & known & pv
    safe_y = np.where(known, labels, 0).astype(bool)
    truth = _episodes(safe_y, mask, t, dt)
    predicted = _episodes(alarm, mask, t, dt)
    eligible = [e for e in truth if e["duration_seconds"] + 1e-9 >= episode_min_seconds]
    raw = _frame(safe_y, p >= threshold, mask, dt)
    raw.update(_ranking(safe_y, p, mask))
    valid_seconds = float(mask.sum() * dt)
    negative_seconds = float(np.count_nonzero(mask & ~safe_y) * dt)
    result = dict(
        frame=raw,
        alarm_frame=_frame(safe_y, alarm, mask, dt),
        episodes_all_af=_episode_metrics(truth, predicted, valid_seconds, negative_seconds),
        episodes_30s=_episode_metrics(eligible, predicted, valid_seconds, negative_seconds),
        truth_episodes_all_af=truth,
        truth_episodes_eligible=eligible,
        predicted_alarm_episodes=predicted,
        episode_min_seconds=float(episode_min_seconds),
        threshold=float(threshold),
        trailing_frames=int(trailing_frames),
        sample_period_seconds=dt,
        frame_count=len(t),
        valid_frame_count=int(mask.sum()),
        unknown_label_frame_count=int((~known).sum()),
        scoring_mask_excluded_frame_count=int((~requested).sum()),
        unavailable_prediction_frame_count=int((~pv).sum()),
        valid_monitoring_seconds=valid_seconds,
        valid_non_af_seconds=negative_seconds,
        alarm_rule="Available trailing-frame arithmetic mean >= threshold; no predicted duration filter.",
        matching_rule="Maximum-cardinality one-to-one positive temporal overlap; no boundary tolerance.",
        duration_rule="Endpoint labels represent preceding uniform time cells; observed durations only.",
        stream_reference=None,
    )
    if reference_probability is not None and reference_alarm is not None:
        raise ValueError("provide one reference stream")
    if reference_probability is not None or reference_alarm is not None:
        if reference_probability is not None:
            rp = np.asarray(reference_probability, dtype=float)
            if rp.shape != p.shape:
                raise ValueError("reference_probability shape mismatch")
            _, ra, rv = causal_alarm(rp, pv, threshold, trailing_frames)
            agreement_mask = mask & rv
        else:
            ra = np.asarray(reference_alarm)
            if ra.shape != p.shape or np.any((ra != 0) & (ra != 1)):
                raise ValueError("reference_alarm must be binary with matching shape")
            ra = ra.astype(bool)
            agreement_mask = mask
        changed = agreement_mask & (alarm != ra)
        ref_episodes = _episodes(ra, agreement_mask, t, dt)
        got_episodes = _episodes(alarm, agreement_mask, t, dt)
        episode_pairs = _match(ref_episodes, got_episodes)
        exact = set((e["start_index"], e["end_index_exclusive"]) for e in ref_episodes)
        exact_got = set((e["start_index"], e["end_index_exclusive"]) for e in got_episodes)
        exact_shared = len(exact & exact_got)
        result["stream_reference"] = dict(
            alarm_agreement=_divide(
                int(np.count_nonzero(agreement_mask & ~changed)), int(agreement_mask.sum())
            ),
            changed_alarm_frames=int(changed.sum()),
            changed_alarm_seconds=float(changed.sum() * dt),
            disagreement_run_count=len(_episodes(changed, agreement_mask, t, dt)),
            reference_alarm_episode_count=len(ref_episodes),
            evaluated_alarm_episode_count=len(got_episodes),
            overlap_matched_alarm_episodes=len(episode_pairs),
            added_alarm_episodes=len(got_episodes) - len(episode_pairs),
            removed_alarm_episodes=len(ref_episodes) - len(episode_pairs),
            exactly_unchanged_alarm_episodes=exact_shared,
            changed_or_added_alarm_episodes=len(got_episodes) - exact_shared,
            changed_or_removed_reference_alarm_episodes=len(ref_episodes) - exact_shared,
        )
    return result
