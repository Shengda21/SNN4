"""Record-disjoint cross-validation on AFDB and training of the readout models."""

from __future__ import annotations
import argparse, json, time, gc, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score
import joblib
from ecg_model import projection, currents_from_features, soe, readout_features, HORIZON, DT, TAUS, warmup
from ecg_metrics import compute_stream_metrics, causal_alarm

PROTOCOL_ID = "ecg_v1_2s_reservoir"
SEEDS = [321, 322, 323]
CS = [0.01, 0.1, 1.0]
THRESHOLDS = np.arange(0.10, 0.9001, 0.025)
VARIANTS = (
    [("frac", 0.6, s) for s in SEEDS]
    + [("frac", a, 321) for a in (0.3, 0.9)]
    + [("lif", 1.0, 321), ("linear", None, 321), ("hgb", None, 321)]
)


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def model_config(kind, alpha, seed):
    return dict(
        protocol_id=PROTOCOL_ID,
        kind=kind,
        alpha=alpha,
        seed=seed,
        dt=float(DT),
        neurons=64,
        leak=0.05,
        threshold=1.0,
        rank_training=64 if kind == "frac" else None,
        recent=8,
        horizon=int(HORIZON),
        taus=TAUS.tolist(),
        input_features=27,
        projection="signed_pairs_and_gaussian_v1",
        immediate_drive=[0.4, 0.65],
        C_grid=CS,
        threshold_grid=THRESHOLDS.tolist(),
        training_stride=5,
        weights="equal record mass before global class balancing; final mean weight1",
    )


def load_records(root, dataset="afdb"):
    from ecg_data import VERSION, FEATURE_NAMES

    out = {}
    for path in sorted((Path(root) / dataset).glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                d = {k: z[k] for k in ("X", "y", "t", "mask")}
            if (
                meta.get("schema") != VERSION
                or meta.get("dataset") != dataset
                or meta.get("record") != path.stem
            ):
                raise ValueError("feature schema/dataset/record mismatch")
            if meta.get("config", {}).get("step_seconds") != DT or meta.get("feature_names") != FEATURE_NAMES:
                raise ValueError("requires declared2s grid and exact27-feature order")
            X, y, t, mask = (d[k] for k in ("X", "y", "t", "mask"))
            n = len(t)
            if not n or X.shape != (n, 27) or y.shape != (n,) or mask.shape != (n,) or mask.dtype != np.bool_:
                raise ValueError("invalid array shapes or non-boolean mask")
            if (
                not np.all(np.isfinite(X))
                or not np.all(np.isfinite(t))
                or not np.allclose(t, np.arange(1, n + 1) * DT, rtol=0, atol=1e-8)
            ):
                raise ValueError("nonfinite features or invalid uniform2s endpoint grid")
            if not np.all(np.isin(y, [-1, 0, 1])) or np.any(mask & ~np.isin(y, [0, 1])):
                raise ValueError("invalid labels or unknown scored label")
            if n > HORIZON:
                raise ValueError("record longer than frozen kernel horizon")
            out[path.stem] = d
        except Exception as exc:
            raise ValueError(f"Invalid feature record {path}: {exc}") from exc
    return out


def _check_model(out, modelid, configuration):
    path = Path(out) / "models" / (modelid + ".npz")
    if not path.is_file():
        raise ValueError("missing model " + str(path))
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["protocol_id"]) != PROTOCOL_ID
            or json.loads(str(z["training_config"])) != configuration
            or str(z["model_id"]) != modelid
        ):
            raise ValueError("saved model configuration mismatch")
        if (
            z["mean"].shape != (27,)
            or z["scale"].shape != (27,)
            or z["head"].shape != (192,)
            or z["common_weights"].shape != (27,)
        ):
            raise ValueError("saved model shape mismatch")
        for k in (
            "mean",
            "scale",
            "W",
            "projection_bias",
            "head",
            "bias",
            "common_weights",
            "probability_threshold",
        ):
            if not np.all(np.isfinite(z[k])):
                raise ValueError("nonfinite saved model " + k)
    if configuration["kind"] == "hgb":
        joblib.load(path.with_suffix(".joblib"))


def _resume_cv(out, target, modelid, configuration, fold, train_ids, val_ids, test_ids):
    try:
        info = json.loads((target / "DONE.json").read_text(encoding="utf8"))
        if (
            info.get("protocol_id") != PROTOCOL_ID
            or info.get("training_config") != configuration
            or info.get("model_id") != modelid
        ):
            raise ValueError("completion configuration mismatch")
        for k, v in [
            ("fold", fold),
            ("training_records", train_ids),
            ("validation_records", val_ids),
            ("test_records", test_ids),
        ]:
            if info.get(k) != v:
                raise ValueError("completion " + k + " mismatch")
        _check_model(out, modelid, configuration)
        for rid in test_ids:
            row = json.loads((target / (rid + ".json")).read_text(encoding="utf8"))
            if row.get("model_id") != modelid or row.get("record") != rid:
                raise ValueError("prediction JSON identity mismatch")
            with np.load(target / (rid + ".npz"), allow_pickle=False) as z:
                if str(z["protocol_id"]) != PROTOCOL_ID or str(z["model_id"]) != modelid:
                    raise ValueError("prediction NPZ identity mismatch")
                n = len(z["t"])
                if (
                    not n
                    or any(z[k].shape != (n,) for k in ("probability", "y", "mask"))
                    or not np.all(np.isfinite(z["probability"]))
                ):
                    raise ValueError("prediction NPZ shape/nonfinite mismatch")
        return dict(model=modelid, status="existing")
    except Exception as exc:
        raise ValueError(
            f"Stale/corrupt completed evidence at {target}: {exc}; use a new output directory or explicitly repair artifacts"
        ) from exc


def fixed_splits(records, out):
    path = Path(out) / "folds.json"
    ids = sorted(records)
    if len(ids) != 23:
        raise ValueError(f"Expected23 AFDB waveform records, found{len(ids)}")
    if path.exists():
        obj = json.loads(path.read_text())
        assert sorted(sum(obj["folds"], [])) == ids
        return obj["folds"]
    rng = np.random.default_rng(20261003)
    ids = np.array(ids)
    rng.shuffle(ids)
    folds = [list(map(str, g)) for g in np.array_split(ids, 5)]
    dump(
        path,
        dict(
            seed=20261003,
            unit="record",
            folds=folds,
            rule="test=f,validation=(f+1)%5,training=remaining3folds",
        ),
    )
    return folds


def sample_training(records, ids, features):
    XX = []
    yy = []
    ww = []
    for rid in ids:
        d = records[rid]
        index = np.flatnonzero(d["mask"] & (np.arange(len(d["y"])) % 5 == 0))
        if not len(index):
            continue
        XX.append(features[rid][index])
        yy.append(d["y"][index])
        ww.append(np.full(len(index), 1 / len(index)))
    X = np.vstack(XX)
    y = np.concatenate(yy)
    w = np.concatenate(ww)
    if len(np.unique(y)) != 2:
        raise ValueError("Training split lacks a class")
    for c in (0, 1):
        w[y == c] *= 0.5 / w[y == c].sum()
    w *= len(w)
    return X, y, w


def normalizer(records, ids):
    # Standardize with training records only.
    chunks = [d["X"][d["mask"]][::5] for rid, d in records.items() if rid in ids]
    z = np.vstack(chunks)
    mean = z.mean(axis=0)
    scale = z.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def make_features(records, mean, scale, kind, alpha, seed):
    p = len(mean)
    W, pb = projection(p, seed, 64)
    features = {}
    for rid, d in records.items():
        if kind in ("linear", "hgb"):
            features[rid] = np.clip((d["X"] - mean) / scale, -5.0, 5.0)
        else:
            current, _ = currents_from_features(d["X"], mean, scale, W, pb, alpha=alpha)
            s = soe(current, alpha=alpha, rank=64)["spikes"]
            features[rid] = readout_features(s)
    return features, W, pb


def pick_threshold(records, ids, probs):
    labels = []
    scores = []
    for rid in ids:
        # Smoothing does not depend on labels or the threshold.
        score, _, _ = causal_alarm(probs[rid], None, 0.5, 3)
        mask = records[rid]["mask"]
        labels.append(records[rid]["y"][mask])
        scores.append(score[mask])
    y = np.concatenate(labels)
    p = np.concatenate(scores)
    if len(np.unique(y)) < 2:
        raise ValueError("Validation split lacks a class")
    values = [float(balanced_accuracy_score(y, p >= t)) for t in THRESHOLDS]
    best = max(values)
    candidates = [i for i, v in enumerate(values) if abs(v - best) <= 1e-12]
    idx = min(candidates, key=lambda i: abs(THRESHOLDS[i] - 0.5))
    return float(THRESHOLDS[idx]), values


def fit_head(records, train_ids, val_ids, features, kind, C_fixed=None):
    X, y, weight = sample_training(records, train_ids, features)
    mu = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    if kind == "hgb":
        mu = np.zeros(X.shape[1])
        scale = np.ones(X.shape[1])
    X = (X - mu) / scale
    grid = [None] if kind == "hgb" else ([C_fixed] if C_fixed is not None else CS)
    candidates = []
    best = None
    for C in grid:
        if kind == "hgb":
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_leaf_nodes=15,
                max_depth=3,
                min_samples_leaf=100,
                learning_rate=0.08,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=321,
            )
        else:
            clf = LogisticRegression(C=C, max_iter=600, tol=1e-5, solver="lbfgs")
        clf.fit(X, y, sample_weight=weight)
        probs = {rid: clf.predict_proba((features[rid] - mu) / scale)[:, 1] for rid in val_ids}
        if val_ids:
            vy = np.concatenate([records[r]["y"][records[r]["mask"]] for r in val_ids])
            vp = np.concatenate([probs[r][records[r]["mask"]] for r in val_ids])
            score = float(average_precision_score(vy, vp))
        else:
            score = 0.0
        row = dict(
            C=C,
            validation_auprc=score,
            n_iter=(
                int(clf.n_iter_[0])
                if hasattr(clf, "n_iter_") and isinstance(clf.n_iter_, np.ndarray)
                else int(getattr(clf, "n_iter_", 0))
            ),
        )
        candidates.append(row)
        if best is None or score > best[0] + 1e-12:
            best = (score, clf, C, probs)
    _, clf, C, probs = best
    return clf, mu, scale, C, probs, candidates


def name(kind, alpha, seed, fold):
    return f'f{fold}_{kind}_a{str(alpha).replace(".","")}_s{seed}'


def save_model(out, modelid, kind, alpha, seed, mean, scale, W, pb, clf, mu, sd, threshold, C):
    folder = Path(out) / "models"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / (modelid + ".npz")
    common = np.zeros(len(mean))
    head = np.zeros(64 * 3)
    bias = 0.0
    if kind != "hgb":
        effective = clf.coef_[0] / sd
        bias = float(clf.intercept_[0] - effective @ mu)
        if kind == "linear":
            common = effective
        else:
            head = effective
    np.savez_compressed(
        p,
        mean=mean,
        scale=scale,
        W=W,
        projection_bias=pb,
        alpha=np.array(alpha if alpha is not None else 0.6),
        h=np.array(DT),
        leak=np.array(0.05),
        threshold=np.array(1.0),
        head=head,
        bias=np.array(bias),
        common_weights=common,
        probability_threshold=np.array(threshold),
        taus=TAUS,
        rank_training=np.array(64),
        horizon=np.array(HORIZON),
        kind=np.array(kind),
        seed=np.array(seed),
        C=np.array(-1 if C is None else C),
        readout_mean=mu,
        readout_scale=sd,
        model_id=np.array(modelid),
        protocol_id=np.array(PROTOCOL_ID),
        training_config=np.array(json.dumps(model_config(kind, alpha, seed), sort_keys=True)),
    )
    if kind == "hgb":
        joblib.dump(clf, folder / (modelid + ".joblib"))
    return p


def train_cv_job(feature_root, out, fold, kind, alpha, seed):
    modelid = name(kind, alpha, seed, fold)
    target = Path(out) / "cv" / modelid
    start = time.perf_counter()
    records = load_records(feature_root)
    folds = json.loads((Path(out) / "folds.json").read_text())["folds"]
    test_ids = folds[fold]
    val_ids = folds[(fold + 1) % 5]
    train_ids = sum([v for i, v in enumerate(folds) if i not in (fold, (fold + 1) % 5)], [])
    configuration = model_config(kind, alpha, seed)
    if (target / "DONE.json").exists():
        return _resume_cv(out, target, modelid, configuration, fold, train_ids, val_ids, test_ids)
    mean, scale = normalizer(records, train_ids)
    features, W, pb = make_features(records, mean, scale, kind, alpha, seed)
    clf, mu, sd, C, valprobs, candidates = fit_head(records, train_ids, val_ids, features, kind)
    threshold, threshold_curve = pick_threshold(records, val_ids, valprobs)
    modelpath = save_model(out, modelid, kind, alpha, seed, mean, scale, W, pb, clf, mu, sd, threshold, C)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for rid in test_ids:
        probs = clf.predict_proba((features[rid] - mu) / sd)[:, 1]
        d = records[rid]
        metrics = compute_stream_metrics(d["t"], d["y"], probs, d["mask"], threshold=threshold)
        dump(
            target / (rid + ".json"),
            dict(
                model_id=modelid,
                record=rid,
                dataset="afdb",
                fold=fold,
                kind=kind,
                alpha=alpha,
                seed=seed,
                metrics=metrics,
            ),
        )
        np.savez_compressed(
            target / (rid + ".npz"),
            probability=probs,
            y=d["y"],
            t=d["t"],
            mask=d["mask"],
            protocol_id=np.array(PROTOCOL_ID),
            model_id=np.array(modelid),
        )
        rows.append(dict(record=rid, frame_f1=metrics["alarm_frame"]["f1"], threshold=threshold))
    done = dict(
        protocol_id=PROTOCOL_ID,
        training_config=configuration,
        model_id=modelid,
        model_file=str(modelpath),
        fold=fold,
        kind=kind,
        alpha=alpha,
        seed=seed,
        C=C,
        probability_threshold=threshold,
        training_records=train_ids,
        validation_records=val_ids,
        test_records=test_ids,
        regularization_search=candidates,
        threshold_grid=THRESHOLDS.tolist(),
        threshold_balanced_accuracy=threshold_curve,
        elapsed_seconds=time.perf_counter() - start,
        rows=rows,
        training_rule=(
            "Fixed input projection; independent "
            + kind
            + " spike bank; supervised logistic readout; "
            + ("rank64 training; " if kind == "frac" else "implicit-Euler LIF; ")
            if kind in ("frac", "lif")
            else "Causal raw features; "
            + ("histogram gradient boosting; " if kind == "hgb" else "logistic classifier; ")
        )
        + "10s training spacing; equal record mass before global class balancing; final mean weight1.",
    )
    dump(target / "DONE.json", done)
    return dict(model=modelid, status="complete", seconds=done["elapsed_seconds"], C=C, threshold=threshold)


def external_threshold(out, kind, alpha, seed):
    allrecords = {}
    probs = {}
    choices = []
    for fold in range(5):
        folder = Path(out) / "cv" / name(kind, alpha, seed, fold)
        meta = json.loads((folder / "DONE.json").read_text())
        choices.append(meta["C"])
        for rid in meta["test_records"]:
            with np.load(folder / (rid + ".npz")) as z:
                allrecords[rid] = {k: z[k] for k in ("y", "t", "mask")}
                probs[rid] = z["probability"]
    t, _ = pick_threshold(allrecords, list(allrecords), probs)
    C = None if kind == "hgb" else min(set(choices), key=lambda v: (-choices.count(v), v))
    return C, t


def train_external(feature_root, out, kind, alpha, seed):
    modelid = name(kind, alpha, seed, "external")
    path = Path(out) / "external_models" / (modelid + ".json")
    if path.exists():
        try:
            info = json.loads(path.read_text(encoding="utf8"))
            if (
                info.get("protocol_id") != PROTOCOL_ID
                or info.get("training_config") != model_config(kind, alpha, seed)
                or info.get("model_id") != modelid
            ):
                raise ValueError("external configuration mismatch")
            _check_model(out, modelid, model_config(kind, alpha, seed))
            return dict(model=modelid, status="existing")
        except Exception as exc:
            raise ValueError(
                f"Stale/corrupt external evidence {path}: {exc}; use a new output directory or explicitly repair artifacts"
            ) from exc
    start = time.perf_counter()
    records = load_records(feature_root)
    ids = sorted(records)
    C, threshold = external_threshold(out, kind, alpha, seed)
    mean, scale = normalizer(records, ids)
    features, W, pb = make_features(records, mean, scale, kind, alpha, seed)
    clf, mu, sd, C, _, _ = fit_head(records, ids, [], features, kind, C_fixed=C)
    modelpath = save_model(out, modelid, kind, alpha, seed, mean, scale, W, pb, clf, mu, sd, threshold, C)
    info = dict(
        protocol_id=PROTOCOL_ID,
        training_config=model_config(kind, alpha, seed),
        model_id=modelid,
        model_file=str(modelpath),
        kind=kind,
        alpha=alpha,
        seed=seed,
        C=C,
        probability_threshold=threshold,
        training_records=ids,
        external_records_used_for_training=False,
        threshold_source="AFDB out-of-fold predictions only",
        elapsed_seconds=time.perf_counter() - start,
    )
    dump(path, info)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["cv", "external"])
    p.add_argument("--features", default="data/features")
    p.add_argument("--out", default="results/task")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--main-only", action="store_true")
    a = p.parse_args()
    records = load_records(a.features)
    fixed_splits(records, a.out)
    del records
    variants = VARIANTS[:3] if a.main_only else VARIANTS
    jobs = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.stage == "cv":
            for fold in range(5):
                for kind, alpha, seed in variants:
                    jobs.append(pool.submit(train_cv_job, a.features, a.out, fold, kind, alpha, seed))
        else:
            # Three main seeds, two feature baselines and an ordinary LIF.
            for kind, alpha, seed in variants:
                if kind == "frac" and alpha != 0.6:
                    continue
                jobs.append(pool.submit(train_external, a.features, a.out, kind, alpha, seed))
        for future in as_completed(jobs):
            print(json.dumps(future.result()), flush=True)
    dump(Path(a.out) / (a.stage + "_COMPLETE.json"), dict(stage=a.stage, jobs=len(jobs), time=time.time()))


if __name__ == "__main__":
    main()
