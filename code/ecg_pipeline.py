"""Preprocess, train and compare in one resumable run."""

from __future__ import annotations
import json, os, sys, time, subprocess, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ECG = ROOT


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_suffix(path.suffix + ".tmp")
    p.write_text(json.dumps(obj, indent=2))
    p.replace(path)


def run(stage, args):
    target = ECG / "logs" / (stage + ".complete.json")
    if target.exists():
        return
    atomic(
        ECG / "logs" / (stage + ".running.json"),
        dict(stage=stage, pid=os.getpid(), start=time.time(), command=args),
    )
    with (ECG / "logs" / (stage + ".log")).open("a", buffering=1) as log:
        result = subprocess.run([PY, *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{stage} failed code{result.returncode}; read its log")
    atomic(target, dict(stage=stage, completed=time.time(), returncode=0))
    print(json.dumps({"completed_stage": stage}), flush=True)


def prepare(dataset):
    manifest = ECG / "data" / "raw" / dataset / "download_manifest.json"
    while not manifest.exists():
        time.sleep(20)
    data = json.loads(manifest.read_text())
    if data.get("errors"):
        raise RuntimeError("Download failed: " + dataset)
    expected = 25 if dataset == "afdb" else 84
    if len(data.get("completed_records", [])) != expected:
        raise RuntimeError("Incomplete download manifest: " + dataset)
    run(
        "prepare_" + dataset,
        [
            "code/ecg_prepare.py",
            "--dataset",
            dataset,
            "--raw-root",
            "data/raw",
            "--out-root",
            "data/features",
            "--workers",
            "4",
        ],
    )


def compare_one(feature, model, out, trace=False):
    from ecg_compare import evaluate_record

    result = evaluate_record(
        feature,
        model,
        out,
        solverranks=(8, 16, 24, 32, 48, 64),
        resume=True,
        trace_ranks=(8, 16, 48) if trace else (),
        store_full_states=trace,
    )
    return dict(feature=str(feature), model=str(model), completed=True)


def compare_cv():
    target = ECG / "results" / "AFDB_COMPARISONS_COMPLETE.json"
    if target.exists():
        return
    tasks = []
    base = ECG / "results" / "task"
    for folder in sorted((base / "cv").glob("f*_frac_a06_s*")):
        meta = json.loads((folder / "DONE.json").read_text())
        model = base / "models" / (meta["model_id"] + ".npz")
        for record in meta["test_records"]:
            tasks.append(
                (
                    str(ECG / "data" / "features" / "afdb" / (record + ".npz")),
                    str(model),
                    str(ECG / "results" / "comparisons"),
                    False,
                )
            )
    if len(tasks) != 69:
        raise RuntimeError(f"Expected69main model-record pairs, found{len(tasks)}")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(compare_one, *task) for task in tasks]
        for job in as_completed(jobs):
            print(json.dumps(job.result()), flush=True)
    atomic(target, dict(pairs=len(tasks), completed=time.time()))


def baseline_external(feature, model, out):
    import numpy as np, joblib
    from scipy.special import expit
    from ecg_model import currents_from_features, soe, readout_features
    from ecg_metrics import compute_stream_metrics

    p = Path(feature)
    mfile = Path(model)
    with np.load(mfile, allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    kind = str(m["kind"])
    record = p.stem
    modelid = str(m["model_id"])
    folder = Path(out) / modelid / "ltafdb"
    target = folder / (record + ".json")
    if target.exists():
        return
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in ("X", "y", "t", "mask")}
    X = np.clip((d["X"] - m["mean"]) / m["scale"], -5.0, 5.0)
    if kind == "hgb":
        prob = joblib.load(mfile.with_suffix(".joblib")).predict_proba(X)[:, 1]
    elif kind == "linear":
        prob = expit(X @ m["common_weights"] + float(m["bias"]))
    elif kind == "lif":
        current, _ = currents_from_features(
            d["X"], m["mean"], m["scale"], m["W"], m["projection_bias"], alpha=1.0
        )
        prob = expit(readout_features(soe(current, alpha=1.0)["spikes"]) @ m["head"] + float(m["bias"]))
    else:
        raise ValueError(kind)
    met = compute_stream_metrics(d["t"], d["y"], prob, d["mask"], threshold=float(m["probability_threshold"]))
    atomic(target, dict(model_id=modelid, dataset="ltafdb", record=record, kind=kind, metrics=met))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / (record + ".npz"), probability=prob)


def compare_external():
    target = ECG / "results" / "LTAFDB_COMPARISONS_COMPLETE.json"
    if target.exists():
        return
    base = ECG / "results" / "task"
    records = sorted((ECG / "data" / "features" / "ltafdb").glob("*.npz"))
    if len(records) != 84:
        raise RuntimeError("External features incomplete")
    tasks = []
    baselines = []
    for spec in sorted((base / "external_models").glob("*.json")):
        meta = json.loads(spec.read_text())
        model = base / "models" / (meta["model_id"] + ".npz")
        for record in records:
            if meta["kind"] == "frac":
                tasks.append((str(record), str(model), str(ECG / "results" / "comparisons"), False))
            else:
                baselines.append((str(record), str(model), str(ECG / "results" / "external_task")))
    if len(tasks) != 252:
        raise RuntimeError("Expected3seed models times84external records")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(compare_one, *task) for task in tasks] + [
            pool.submit(baseline_external, *task) for task in baselines
        ]
        for job in as_completed(jobs):
            value = job.result()
            if value:
                print(json.dumps(value), flush=True)
    atomic(target, dict(fractional_pairs=len(tasks), baseline_pairs=len(baselines), completed=time.time()))


def main():
    state = ECG / "PIPELINE_STATE.json"
    began = time.time()
    atomic(state, dict(phase="preprocessing", pid=os.getpid(), started=began, complete=False))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            af = pool.submit(prepare, "afdb")
            lta = pool.submit(prepare, "ltafdb")
            af.result()
            atomic(state, dict(phase="AFDB_training", pid=os.getpid(), started=began, complete=False))
            run(
                "train_cv",
                [
                    "code/ecg_train.py",
                    "cv",
                    "--features",
                    "data/features",
                    "--out",
                    "results/task",
                    "--workers",
                    "2",
                ],
            )
            run(
                "train_external_models",
                [
                    "code/ecg_train.py",
                    "external",
                    "--features",
                    "data/features",
                    "--out",
                    "results/task",
                    "--workers",
                    "2",
                ],
            )
            atomic(
                state, dict(phase="AFDB_solver_comparison", pid=os.getpid(), started=began, complete=False)
            )
            compare_cv()
            lta.result()
        atomic(
            state,
            dict(
                phase="LTAFDB_external_comparison",
                pid=os.getpid(),
                started=began,
                external_evaluation_started=True,
                complete=False,
            ),
        )
        compare_external()
        atomic(
            state,
            dict(
                phase="experiments_ready_for_analysis",
                pid=os.getpid(),
                started=began,
                finished=time.time(),
                experiments_complete=True,
                manuscript_complete=False,
                complete=False,
            ),
        )
    except Exception as exc:
        atomic(
            state,
            dict(
                phase="error",
                pid=os.getpid(),
                started=began,
                error=str(exc),
                traceback=traceback.format_exc(),
                complete=False,
            ),
        )
        raise


if __name__ == "__main__":
    main()
