"""Download SHDB-AF v1.0.1 annotated records and extract features.

AT, PAT and NOD rhythms are labelled non-AF; unannotated prefixes are not scored.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import ecg_data


VERSION = "1.0.1"
DATASET = "shdb-af"
BASE = ecg_data.S3_BASE + DATASET + "/" + VERSION + "/"
PROVIDER = "https://physionet.org/content/shdb-af/" + VERSION + "/"
NEW_NEGATIVE = {"AT", "PAT", "NOD"}


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def inventory(raw_root):
    folder = Path(raw_root) / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("RECORDS.txt", "AdditionalData.csv", "ANNOTATORS"):
        ecg_data.download_file(BASE + name, folder / name)
    records = [x.strip() for x in (folder / "RECORDS.txt").read_text().splitlines() if x.strip()]
    if (
        len(records) != 128
        or len(records) != len(set(records))
        or any(len(r) != 3 or not r.isdigit() for r in records)
    ):
        raise ValueError("Unexpected official SHDB-AF v1.0.1 RECORDS.txt")
    with (folder / "AdditionalData.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    by_id = {row["Data_ID"].strip(): row for row in rows}
    if len(rows) != 128 or len(by_id) != 128 or set(by_id) != set(records):
        raise ValueError("RECORDS.txt and AdditionalData.csv disagree")
    values = {row["Annotated"].strip().lower() for row in rows}
    if values != {"true", "false"}:
        raise ValueError("Unexpected Annotated values: " + repr(values))
    annotated = sorted(r for r in records if by_id[r]["Annotated"].strip().lower() == "true")
    if len(annotated) != 98:
        raise ValueError("Expected 98 annotated records, got " + str(len(annotated)))
    frozen = dict(
        dataset=DATASET,
        version=VERSION,
        provider=PROVIDER,
        dataset_doi="10.13026/n6yq-fq90",
        license="ODC-By-1.0",
        record_source="official RECORDS.txt intersect AdditionalData.csv Annotated=True",
        all_records=records,
        annotated_records=annotated,
        unannotated_records=sorted(set(records) - set(annotated)),
        source_files={
            n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
            for n in ("RECORDS.txt", "AdditionalData.csv", "ANNOTATORS")
        },
    )
    _write_json(folder / "frozen_annotated_manifest.json", frozen)
    return frozen


def _download_one(args):
    record, raw_root = args
    folder = Path(raw_root) / DATASET
    sizes = {}
    for ext in ("hea", "atr", "dat"):
        path = folder / (record + "." + ext)
        ecg_data.download_file(BASE + record + "." + ext, path)
        sizes[ext] = path.stat().st_size
    if min(sizes.values()) <= 0:
        raise ValueError("Empty SHDB file for " + record)
    return dict(record=record, bytes=sizes)


def download(raw_root, workers):
    if workers < 1 or workers > 4:
        raise ValueError("workers must be 1..4")
    frozen = inventory(raw_root)
    records = frozen["annotated_records"]
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_download_one, (r, raw_root)): r for r in records}
        for future in as_completed(jobs):
            r = jobs[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(dict(stage="download", **result)), flush=True)
            except Exception as exc:
                errors.append(dict(record=r, error=repr(exc)))
                print(json.dumps(dict(stage="download_error", record=r, error=repr(exc))), flush=True)
    report = dict(
        dataset=DATASET,
        version=VERSION,
        workers=workers,
        selected_records=records,
        completed=sorted(x["record"] for x in results),
        file_bytes=sum(sum(x["bytes"].values()) for x in results),
        errors=errors,
    )
    _write_json(Path(raw_root) / DATASET / "download_manifest.json", report)
    if errors:
        raise RuntimeError(str(len(errors)) + " SHDB downloads failed")
    return report


def _features_one(args):
    record, raw_root, out_root = args
    import wfdb

    base = Path(raw_root) / DATASET / record
    header = wfdb.rdheader(str(base))
    if header.n_sig != 2 or float(header.fs) != 200 or list(header.fmt) != ["16", "16"]:
        raise ValueError("Unexpected SHDB waveform format: " + record)
    if list(header.units) != ["mV", "mV"] or list(header.sig_name) != ["ECG1", "ECG2"]:
        raise ValueError("Unexpected SHDB signal units/channels: " + record)
    annotations = wfdb.rdann(str(base), "atr")
    intervals = ecg_data.rhythm_intervals(annotations.sample, annotations.aux_note, int(header.sig_len))
    if not any(x["rhythm"] in {"AFIB", "N", "AFL", "AT", "PAT", "NOD"} for x in intervals):
        raise ValueError("Missing expected SHDB rhythm annotations: " + record)
    ecg_data.NEGATIVE_RHYTHMS.update(NEW_NEGATIVE)
    meta = ecg_data.extract_record(DATASET, record, raw_root, out_root)
    # ecg_data writes /1.0.0/ into provenance; fix the version in the metadata only.
    out = Path(out_root) / DATASET / (record + ".npz")
    with np.load(out, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    patched = json.loads(str(arrays["metadata"]))
    patched.update(
        source="https://physionet.org/files/shdb-af/1.0.1/",
        provider_page=PROVIDER,
        dataset_version=VERSION,
        dataset_doi="10.13026/n6yq-fq90",
        label_rule="AFIB positive; explicit N/AFL/AT/PAT/NOD and original known rhythms negative; unknown unscored; endpoint sample end-1",
        qrs_source="causal detector on released waveform; SHDB supplied .qrs not used",
        released_signal_note="Provider zero-phase filtered then resampled to 200 Hz before release",
    )
    arrays["metadata"] = np.array(json.dumps(patched))
    temp = out.with_name(out.name + ".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temp.replace(out)
    return dict(
        record=record,
        fs=header.fs,
        channels=header.sig_name,
        units=header.units,
        samples=header.sig_len,
        annotation_count=len(annotations.sample),
        rhythms=sorted({x["rhythm"] for x in intervals}),
        known_rows=patched["known_label_rows"],
        valid_rows=patched["valid_rows"],
        feature_rows=len(arrays["X"]),
        feature_width=arrays["X"].shape[1],
        output_bytes=out.stat().st_size,
    )


def features(raw_root, out_root, workers):
    if workers < 1 or workers > 4:
        raise ValueError("workers must be 1..4")
    frozen = inventory(raw_root)
    records = frozen["annotated_records"]
    # Extract features only after every annotated record is downloaded.
    missing = [
        r
        for r in records
        for ext in ("hea", "atr", "dat")
        if not (Path(raw_root) / DATASET / (r + "." + ext)).is_file()
    ]
    if missing:
        raise ValueError("Missing downloaded annotated files: " + ",".join(sorted(set(missing))[:10]))
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_features_one, (r, raw_root, out_root)): r for r in records}
        for future in as_completed(jobs):
            r = jobs[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(dict(stage="features", **result)), flush=True)
            except Exception as exc:
                errors.append(dict(record=r, error=repr(exc)))
                print(json.dumps(dict(stage="feature_error", record=r, error=repr(exc))), flush=True)
    report = dict(
        dataset=DATASET,
        version=VERSION,
        workers=workers,
        selected_records=records,
        completed=sorted(x["record"] for x in results),
        records=sorted(results, key=lambda x: x["record"]),
        errors=errors,
    )
    _write_json(Path(out_root) / DATASET / "prepare_manifest.json", report)
    if errors:
        raise RuntimeError(str(len(errors)) + " SHDB feature jobs failed")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inventory", "download", "features"])
    p.add_argument("--raw-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "inventory":
        result = inventory(args.raw_root)
        print(
            json.dumps(
                dict(
                    stage="inventory",
                    all_count=len(result["all_records"]),
                    annotated_count=len(result["annotated_records"]),
                )
            )
        )
    elif args.stage == "download":
        download(args.raw_root, args.workers)
    else:
        features(args.raw_root, args.out_root, args.workers)


if __name__ == "__main__":
    main()
