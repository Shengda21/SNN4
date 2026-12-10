"""Full-history references for the SHDB-AF evaluation pairs."""

import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from ecg_compare import evaluate_record
from ecg_revision_mechanism import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecg-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()
    root = args.ecg_root.resolve()
    start = time.monotonic()
    frozen = json.loads((root / "data/raw/shdb-af/frozen_annotated_manifest.json").read_text())
    records = frozen["annotated_records"]
    models = [root / "results/task/models" / f"fexternal_frac_a06_s{s}.npz" for s in (321, 322, 323)]
    if len(records) != 98 or any(not m.is_file() for m in models):
        raise ValueError("Incomplete immutable inventory")
    sent = set()
    completed = []
    jobs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while len(completed) < len(records) * len(models):
            if time.monotonic() - start > args.timeout:
                raise TimeoutError("SHDB preparation/reference deadline")
            for record in records:
                feature = root / "data/features/shdb-af" / f"{record}.npz"
                if not feature.is_file():
                    continue
                for m in models:
                    identity = (record, m.stem)
                    if identity not in sent:
                        jobs[
                            pool.submit(
                                evaluate_record, feature, m, root / "results/comparisons", solverranks=()
                            )
                        ] = identity
                        sent.add(identity)
            if not jobs:
                time.sleep(10)
                continue
            done, _ = wait(jobs, timeout=10, return_when=FIRST_COMPLETED)
            for job in done:
                result = job.result()
                identity = jobs.pop(job)
                completed.append(identity)
                print(
                    json.dumps(
                        dict(
                            completed=len(completed),
                            total=294,
                            record=identity[0],
                            model_id=identity[1],
                            elapsed=time.monotonic() - start,
                        )
                    ),
                    flush=True,
                )
    write_json(
        root / "results/SHDB_AF_REFERENCES_COMPLETE.json",
        dict(
            complete=True,
            version="1.0.1",
            records=records,
            seeds=[321, 322, 323],
            pairs=len(completed),
            note="Frozen AFDB models and all-weight reference; no retraining or adaptive-controller evaluation",
        ),
    )


if __name__ == "__main__":
    main()
