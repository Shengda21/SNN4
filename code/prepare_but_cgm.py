"""Select, download and featurize the BUT CGM day-long recordings; no rhythm labels are used."""

from __future__ import annotations
import argparse, concurrent.futures, csv, datetime as dt, io, json, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import asdict
import numpy as np
import ecg_data

DATASET = "but-cgm"
VERSION = "1.0.0"
BASE = ecg_data.S3_BASE + DATASET + "/" + VERSION + "/"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def inventory(raw_root, plan_path):
    folder = Path(raw_root) / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("measurement_starts_and_ends.csv", "README.txt", "LICENSE.txt", "SHA256SUMS.txt"):
        ecg_data.download_file(BASE + name, folder / name)
    rows = sorted(
        csv.DictReader(
            io.StringIO((folder / "measurement_starts_and_ends.csv").read_text(encoding="utf-8-sig")),
            delimiter=";",
        ),
        key=lambda r: r["ID"],
    )
    selected = []
    excluded = []
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for row in rows:
        ident = row["ID"]
        start = dt.datetime.fromisoformat(row["start"])
        stop = dt.datetime.fromisoformat(row["stop"])
        url = (
            ecg_data.S3_BASE
            + "?"
            + urllib.parse.urlencode(
                {"list-type": "2", "prefix": f"{DATASET}/{VERSION}/{ident}/", "max-keys": "1000"}
            )
        )
        for attempt in range(5):
            try:
                root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
                break
            except Exception:
                if attempt == 4:
                    raise
        if root.findtext("s:IsTruncated", namespaces=ns) != "false":
            raise ValueError("Truncated listing")
        files = []
        for entry in root.findall("s:Contents", ns):
            key = entry.findtext("s:Key", namespaces=ns)
            if not key.endswith("_ECG.h5"):
                continue
            day = dt.datetime.strptime(Path(key).name.split("_")[1], "%Y-%m-%d")
            if day >= start and day + dt.timedelta(days=1) <= stop:
                files.append((key, int(entry.findtext("s:Size", namespaces=ns))))
        if not files:
            excluded.append(dict(record=ident, reason="no released ECG file for interior calendar day"))
            continue
        key, size = sorted(files)[0]
        selected.append(
            dict(
                record=ident,
                key=key,
                relative_path="/".join(key.split("/")[2:]),
                url=ecg_data.S3_BASE + key,
                bytes=size,
                date=Path(key).name.split("_")[1],
                measurement_start=row["start"],
                measurement_stop=row["stop"],
            )
        )
        if len(selected) == 12:
            break
    if len(selected) != 12 or len({r["record"][:3] for r in selected}) != 12:
        raise ValueError("Expected12 distinct participants")
    plan = dict(
        dataset=DATASET,
        version=VERSION,
        release_date="2026-11-02",
        doi="10.13026/hv8f-3w60",
        license="CC-BY-4.0",
        selection="first12 eligible session IDs lexicographically with released ECG interior calendar day; earliest released daily ECG file fully inside published measurement start/stop; preserve NaN gaps; no selection by inference outcomes",
        excluded_metadata_only=excluded,
        label_policy="unlabelled numerical evaluation only; no AF accuracy",
        files=selected,
        total_bytes=sum(r["bytes"] for r in selected),
    )
    write_json(plan_path, plan)
    return plan


def text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def h5_schema(handle):
    import h5py

    datasets = []
    handle.visititems(
        lambda name, obj: datasets.append((name, obj)) if isinstance(obj, h5py.Dataset) else None
    )
    candidates = [
        (name, obj)
        for name, obj in datasets
        if len(obj.shape) == 1 or (len(obj.shape) == 2 and min(obj.shape) == 1)
    ]
    candidates = [(name, obj) for name, obj in candidates if np.prod(obj.shape) >= 1000]
    if len(candidates) != 1:
        raise ValueError("Ambiguous ECG datasets: " + str([(n, d.shape) for n, d in datasets]))
    name, data = candidates[0]
    attrs = {str(k): v for node in (handle, data) for k, v in node.attrs.items()}
    fs = (
        float(np.asarray(handle["sampling_freq"][()]).item())
        if "sampling_freq" in handle
        else float(attrs.get("sampling_freq", attrs.get("sampling_frequency", attrs.get("fs", 0))))
    )
    if fs != 1000:
        raise ValueError("Expected source sampling_freq=1000: " + str(attrs))
    unit = next(
        (text(attrs[k]) for k in ("units", "unit", "physical_unit", "physical_units") if k in attrs), None
    )
    factor = {"mV": 1.0, "uV": 0.001, "µV": 0.001, "V": 1000.0}.get(unit)
    if factor is None:
        raise ValueError("No verified physical unit in HDF5 attributes: " + repr(attrs))
    serial = {
        k: (text(v) if isinstance(v, (bytes, str)) else np.asarray(v).tolist()) for k, v in attrs.items()
    }
    serial["sampling_freq_dataset"] = fs
    return data, fs, unit, factor, serial


def adapt(signal, factor):
    x = np.asarray(signal, dtype=np.float64).reshape(-1) * factor
    return np.column_stack((x, np.full(len(x), np.nan)))


def reuse_existing(out, row, cfg, fs, total, unit, attrs):
    """Reuse a complete artifact only if its source and feature settings match."""
    expected = dict(
        schema=ecg_data.VERSION,
        dataset=DATASET,
        record=row["record"],
        dataset_version=VERSION,
        source=row["url"],
        source_bytes=row["bytes"],
        config=asdict(cfg),
        feature_names=ecg_data.FEATURE_NAMES,
        fs=fs,
        sample_count=total,
        processed_samples=total,
        duration_seconds=total / fs,
        source_units=[unit, None],
        hdf5_attributes=attrs,
        channels=["ECG", "unavailable"],
        license="CC-BY-4.0",
        label_rule="all y=-1,label_mask=false; no AF ground truth",
        mask_rule="completed-block signal available and endpoint>=30s; numerical evaluation only",
        qrs_source="frozen causal detector on raw waveform; released HR/QRS files unused",
        single_lead_adapter="source lead in channel0; channel1 NaN",
        gap_policy="all calendar endpoints retained; engine state persists across NaN gaps",
        normalization="none; frozen training normalization applied downstream",
        known_label_rows=0,
        rhythms=[],
    )

    def require(ok, message):
        if not ok:
            raise ValueError("Refusing incompatible existing feature file " + str(out) + ": " + message)

    with np.load(out, allow_pickle=False) as saved:
        require(saved["metadata"].shape == (), "metadata scalar")
        meta = json.loads(str(saved["metadata"]))
        for key, value in expected.items():
            require(meta.get(key) == value, "metadata " + key)
        step = int(round(fs * cfg.step_seconds))
        ends = np.arange(step, total + 1, step, dtype=np.int64)
        n = len(ends)
        require(saved["X"].shape == (n, len(ecg_data.FEATURE_NAMES)), "X shape")
        require(
            np.issubdtype(saved["X"].dtype, np.floating) and np.isfinite(saved["X"]).all(),
            "finite floating X",
        )
        require(
            saved["end_samples"].shape == (n,) and np.array_equal(saved["end_samples"], ends), "endpoints"
        )
        require(saved["t"].shape == (n,) and np.array_equal(saved["t"], ends / fs), "endpoint seconds")
        require(
            saved["y"].shape == (n,)
            and np.issubdtype(saved["y"].dtype, np.signedinteger)
            and np.all(saved["y"] == -1),
            "unknown labels",
        )
        for key in ("label_mask", "signal_mask", "warmup_mask", "mask"):
            require(saved[key].shape == (n,) and saved[key].dtype == np.dtype(bool), key + " shape/type")
        require(not saved["label_mask"].any(), "label mask")
        require(np.array_equal(saved["warmup_mask"], ends / fs >= cfg.history_seconds), "warmup mask")
        require(np.array_equal(saved["mask"], saved["signal_mask"] & saved["warmup_mask"]), "numerical mask")
        require(
            saved["channel_valid"].shape == (n, 2) and saved["channel_valid"].dtype == np.dtype(bool),
            "channel validity",
        )
        require(not saved["channel_valid"][:, 1].any(), "missing second channel")
        require(meta.get("signal_valid_rows") == int(saved["signal_mask"].sum()), "signal count")
        require(meta.get("valid_rows") == int(saved["mask"].sum()), "numerical count")
        require(
            meta.get("valid_channel_rows") == saved["channel_valid"].sum(axis=0).tolist(), "channel counts"
        )
    return meta


def extract_one(args):
    row, raw_root, out_root = args
    import h5py

    path = Path(raw_root) / DATASET / row["relative_path"]
    out = Path(out_root) / DATASET / (row["record"] + ".npz")
    if path.stat().st_size != row["bytes"]:
        raise ValueError("Source byte mismatch")
    cfg = ecg_data.FeatureConfig()
    with h5py.File(path, "r") as handle:
        data, fs, unit, factor, attrs = h5_schema(handle)
        total = int(np.prod(data.shape))
        if total != 86400000:
            raise ValueError("Expected24h full calendar grid")
        if out.exists():
            return reuse_existing(out, row, cfg, fs, total, unit, attrs)
        engine = ecg_data.CausalFeatures(fs, cfg)
        ends = np.arange(engine.step, total + 1, engine.step, dtype=np.int64)
        X = np.zeros((len(ends), len(ecg_data.FEATURE_NAMES)))
        signal_mask = np.zeros(len(ends), bool)
        channel_valid = np.zeros((len(ends), 2), bool)
        k = 0
        for start in range(0, total, 60000):
            stop = min(start + 60000, total)
            source = data[start:stop] if data.ndim == 1 or data.shape[0] > 1 else data[:, start:stop]
            block = adapt(source, factor)
            for a in range(0, len(block), engine.step):
                X[k], signal_mask[k], channel_valid[k], _ = engine.update(block[a : a + engine.step])
                k += 1
    warm = ends / fs >= cfg.history_seconds
    mask = signal_mask & warm
    y = np.full(len(ends), -1, np.int8)
    labels = np.zeros(len(ends), bool)
    meta = dict(
        schema=ecg_data.VERSION,
        dataset=DATASET,
        record=row["record"],
        dataset_version=VERSION,
        release_date="2026-11-02",
        dataset_doi="10.13026/hv8f-3w60",
        license="CC-BY-4.0",
        source=row["url"],
        source_bytes=row["bytes"],
        config=asdict(cfg),
        feature_names=ecg_data.FEATURE_NAMES,
        fs=fs,
        sample_count=total,
        processed_samples=total,
        duration_seconds=total / fs,
        channels=["ECG", "unavailable"],
        source_units=[unit, None],
        hdf5_attributes=attrs,
        feature_units="waveform mV; RR seconds; rate bpm; dimensionless fractions",
        known_label_rows=0,
        signal_valid_rows=int(signal_mask.sum()),
        valid_rows=int(mask.sum()),
        valid_channel_rows=channel_valid.sum(axis=0).tolist(),
        label_rule="all y=-1,label_mask=false; no AF ground truth",
        mask_rule="completed-block signal available and endpoint>=30s; numerical evaluation only",
        qrs_source="frozen causal detector on raw waveform; released HR/QRS files unused",
        single_lead_adapter="source lead in channel0; channel1 NaN",
        gap_policy="all calendar endpoints retained; engine state persists across NaN gaps",
        normalization="none; frozen training normalization applied downstream",
        rhythms=[],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            X=X,
            y=y,
            t=ends / fs,
            end_samples=ends,
            label_mask=labels,
            signal_mask=signal_mask,
            warmup_mask=warm,
            mask=mask,
            channel_valid=channel_valid,
            metadata=np.array(json.dumps(meta)),
        )
    tmp.replace(out)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "download", "features"])
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--out-root", default="data/features")
    p.add_argument("--plan", default="protocol/but_cgm_external_plan.json")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.workers <= 4:
        raise ValueError("workers1..4")
    if a.mode == "plan":
        print(json.dumps(inventory(a.raw_root, a.plan)))
        return
    plan = json.loads(Path(a.plan).read_text())
    rows = plan["files"]
    if a.mode == "download":

        def dl(row):
            target = Path(a.raw_root) / DATASET / row["relative_path"]
            ecg_data.download_file(row["url"], target)
            if target.stat().st_size != row["bytes"]:
                raise ValueError("bytes mismatch")
            print(json.dumps(dict(record=row["record"], bytes=row["bytes"])), flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(dl, rows))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
            results = list(pool.map(extract_one, [(r, a.raw_root, a.out_root) for r in rows]))
        write_json(Path(a.out_root) / DATASET / "feature_manifest.json", results)


if __name__ == "__main__":
    main()
