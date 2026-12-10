"""Extract features for downloaded AFDB or LTAFDB records."""

import argparse, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from ecg_data import extract_record, FeatureConfig, NO_WAVE


def _prepare_one(dataset, record, raw_root, out_root, step_seconds, overwrite):
    begin = time.perf_counter()
    out = Path(out_root) / dataset / (record + ".npz")
    existed = out.exists()
    try:
        meta = extract_record(
            dataset, record, raw_root, out_root, FeatureConfig(step_seconds=step_seconds), overwrite
        )
        return dict(
            dataset=dataset,
            record=record,
            status=meta.get("status", "resumed" if existed and not overwrite else "prepared"),
            elapsed_seconds=time.perf_counter() - begin,
            rows_valid=meta.get("valid_rows"),
            rhythms=meta.get("rhythms"),
            output=str(out) if out.exists() else None,
        )
    except Exception as exc:
        return dict(
            dataset=dataset,
            record=record,
            status="error",
            elapsed_seconds=time.perf_counter() - begin,
            error=str(exc),
            traceback=traceback.format_exc(),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["afdb", "ltafdb"], required=True)
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--out-root", default="data/features")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--records", nargs="+")
    p.add_argument("--step-seconds", type=float, default=2.0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        raise ValueError("workers must be positive")
    raw = Path(a.raw_root) / a.dataset
    listed = raw / "RECORDS"
    records = a.records or (
        listed.read_text().split() if listed.exists() else sorted(p.stem for p in raw.glob("*.hea"))
    )
    if not records or len(records) != len(set(records)):
        raise ValueError("No records or duplicate records")
    # Require completed downloads.
    missing = []
    for record in records:
        if not record.isdigit():
            raise ValueError("Invalid record")
        extensions = ["hea", "atr"] if a.dataset == "afdb" and record in NO_WAVE else ["hea", "atr", "dat"]
        missing.extend(
            str(raw / (record + "." + ext))
            for ext in extensions
            if not (raw / (record + "." + ext)).is_file() or (raw / (record + "." + ext)).stat().st_size == 0
        )
    if missing:
        raise FileNotFoundError("Run after downloads complete. Missing final files: " + ", ".join(missing))
    out = Path(a.out_root) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    log = out / "prepare_status.jsonl"
    results = []
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool, log.open("a", encoding="utf-8") as stream:
        jobs = [
            pool.submit(_prepare_one, a.dataset, r, a.raw_root, a.out_root, a.step_seconds, a.overwrite)
            for r in records
        ]
        for future in as_completed(jobs):
            row = future.result()
            results.append(row)
            line = json.dumps(row)
            stream.write(line + "\n")
            stream.flush()
            print(line, flush=True)
    summary = dict(
        dataset=a.dataset,
        workers=a.workers,
        step_seconds=a.step_seconds,
        elapsed_seconds=time.perf_counter() - begin,
        records=len(results),
        errors=sum(r["status"] == "error" for r in results),
        statuses={
            status: sum(r["status"] == status for r in results)
            for status in sorted({r["status"] for r in results})
        },
        results=sorted(results, key=lambda r: r["record"]),
    )
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
