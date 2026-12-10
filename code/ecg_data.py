"""PhysioNet download (AFDB, LTAFDB) and causal ECG features on a two-second grid."""

from __future__ import annotations
import argparse, json, re, time, http.client, urllib.request, urllib.error, urllib.parse
from pathlib import Path
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, find_peaks

VERSION = "ecg_causal_v1"
BASE = "https://physionet.org/files/"
S3_BASE = "https://physionet-open.s3.amazonaws.com/"
OFFICIAL_HOSTS = {"physionet.org", "physionet-open.s3.amazonaws.com"}
NO_WAVE = {"00735", "03665"}
# Unknown rhythms stay unknown; they are not mapped to non-AF.
NEGATIVE_RHYTHMS = {"N", "AFL", "J", "AB", "B", "BII", "IVR", "P", "PREX", "SBR", "SVTA", "T", "VT", "VFL"}
RR_NAMES = ["rate_bpm", "median_rr", "cv_rr", "rmssd", "pnn50", "iqr_over_median", "valid_rr_fraction"]
FEATURE_NAMES = (
    [f"rr{w}_{n}" for w in (10, 30) for n in RR_NAMES]
    + [
        f"lead{c}_{n}"
        for c in (0, 1)
        for n in ("p95_p05", "diff_rms", "bandpass_rms", "zero_fraction", "nonfinite_fraction")
    ]
    + ["valid_channel_count", "rr30_available", "warmup_fraction"]
)


@dataclass(frozen=True)
class FeatureConfig:
    step_seconds: float = 2.0
    history_seconds: float = 30.0
    short_seconds: float = 10.0
    band_low_hz: float = 5.0
    band_high_hz: float = 20.0
    band_order: int = 3
    energy_seconds: float = 0.12
    refractory_seconds: float = 0.25
    rr_min_seconds: float = 0.25
    rr_max_seconds: float = 2.5
    threshold_mad: float = 4.0
    threshold_p95_fraction: float = 0.2
    max_bad_fraction: float = 0.01
    min_rr: int = 3
    zero_run_seconds: float = 1.0


def _name(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("record must contain digits only")
    return value


def download_file(url, path, retries=5, timeout=60):
    """Atomic download with resumable partials; only official PhysioNet URLs."""
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc not in OFFICIAL_HOSTS
        or not (url.startswith(BASE) or url.startswith(S3_BASE))
    ):
        raise ValueError("Only official PhysioNet files are allowed")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    part = path.with_name(path.name + ".part")
    for attempt in range(retries):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "ECGResearch/1.0", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=timeout
            ) as response:
                redirect = urllib.parse.urlsplit(response.geturl())
                if redirect.scheme != "https" or redirect.netloc != parsed.netloc:
                    raise ValueError("Unexpected download redirect")
                status = response.status
                if offset and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise IOError("Invalid range response")
                    mode = "ab"
                else:
                    offset = 0
                    mode = "wb"
                expected = (
                    int(response.headers["Content-Length"])
                    if response.headers.get("Content-Length")
                    else None
                )
                received = 0
                with part.open(mode) as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        received += len(chunk)
                if expected is not None and received != expected:
                    raise IOError("Incomplete download")
            if part.stat().st_size == 0:
                raise IOError("Empty download")
            part.replace(path)
            return
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                # Retry a stale or complete partial from scratch; its length is not trusted.
                part.unlink(missing_ok=True)
            if attempt + 1 == retries:
                raise
            time.sleep(min(2**attempt, 16))


def acquire(dataset, root, records=None, retries=5, include_qrs=False, mirror="s3", workers=4):
    if dataset not in ("afdb", "ltafdb"):
        raise ValueError("dataset")
    if mirror not in ("s3", "physionet"):
        raise ValueError("mirror")
    folder = Path(root) / dataset
    url = (S3_BASE if mirror == "s3" else BASE) + dataset + "/1.0.0/"
    download_file(url + "RECORDS", folder / "RECORDS", retries)
    available = [_name(r.strip()) for r in (folder / "RECORDS").read_text().splitlines() if r.strip()]
    if len(available) != len(set(available)) or len(available) != {"afdb": 25, "ltafdb": 84}[dataset]:
        raise ValueError("Unexpected official RECORDS list for v1.0.0")
    chosen = available if records is None else [_name(r) for r in records]
    if not set(chosen) <= set(available):
        raise ValueError("Unknown record")
    if len(chosen) != len(set(chosen)):
        raise ValueError("Duplicate record")
    if workers < 1:
        raise ValueError("workers must be positive")

    def one_record(record):
        extensions = ["hea", "atr"]
        if dataset != "afdb" or record not in NO_WAVE:
            extensions.append("dat")
        if include_qrs:
            extensions.append("qrs")
        for ext in extensions:
            download_file(url + record + "." + ext, folder / (record + "." + ext), retries)
        record_manifest = dict(
            dataset=dataset,
            record=record,
            downloaded=extensions,
            mirror=mirror,
            source=url,
            license="ODC-By-1.0",
        )
        (folder / (record + ".download.json")).write_text(json.dumps(record_manifest, indent=2))
        print(json.dumps(record_manifest), flush=True)
        return record_manifest

    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(one_record, record): record for record in chosen}
        for future in as_completed(jobs):
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append(dict(record=jobs[future], error=str(exc)))
    manifest = dict(
        dataset=dataset,
        version="1.0.0",
        mirror=mirror,
        workers=workers,
        records=chosen,
        completed_records=sorted(r["record"] for r in results),
        errors=errors,
        no_waveform_records=sorted(set(chosen) & NO_WAVE) if dataset == "afdb" else [],
        source=url,
        license="ODC-By-1.0",
        provider_page="https://physionet.org/content/" + dataset + "/1.0.0/",
        mirror_attribution="Provider documents anonymous AWS s3 sync from physionet-open; paths unchanged",
    )
    (folder / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    if errors:
        raise RuntimeError("Download incomplete; see download_manifest.json: " + json.dumps(errors))
    return manifest


def rhythm_intervals(samples, aux_notes, length):
    """Half-open sample intervals; only explicit '(' rhythm notes change state."""
    changes = []
    for s, note in zip(samples, aux_notes):
        note = note.replace("\x00", "").strip()
        if note.startswith("("):
            rhythm = note[1:].strip().split()[0] if note[1:].strip() else "UNKNOWN"
            if 0 <= int(s) < length:
                changes.append((int(s), rhythm))
    changes.sort(key=lambda v: v[0])
    merged = {s: r for s, r in changes}
    starts = sorted(merged)
    out = []
    pos = 0
    rhythm = "UNKNOWN"
    for s in starts:
        if s > pos:
            out.append(dict(start_sample=pos, end_sample=s, rhythm=rhythm))
        pos = s
        rhythm = merged[s]
    if pos < length:
        out.append(dict(start_sample=pos, end_sample=int(length), rhythm=rhythm))
    return out


def endpoint_labels(end_samples, intervals):
    """Label each endpoint at its last observed sample (end-1)."""
    starts = np.array([i["start_sample"] for i in intervals], dtype=np.int64)
    y = np.full(len(end_samples), -1, dtype=np.int8)
    for k, e in enumerate(end_samples):
        j = np.searchsorted(starts, int(e) - 1, side="right") - 1
        if j >= 0 and int(e) - 1 < intervals[j]["end_sample"]:
            r = intervals[j]["rhythm"]
            if r == "AFIB":
                y[k] = 1
            elif r in NEGATIVE_RHYTHMS:
                y[k] = 0
    return y, y >= 0


def rr_features(peaks, fs, seconds, cfg):
    peaks = np.asarray(peaks)
    rr = np.diff(peaks) / fs
    valid = (rr >= cfg.rr_min_seconds) & (rr <= cfg.rr_max_seconds)
    v = rr[valid]
    adj = np.diff(rr)
    pair = valid[1:] & valid[:-1]
    d = adj[pair]
    median = float(np.median(v)) if len(v) else 0.0
    return np.array(
        [
            len(peaks) * 60 / seconds,
            median,
            float(np.std(v) / (np.mean(v) + 1e-12)) if len(v) else 0.0,
            float(np.sqrt(np.mean(d * d))) if len(d) else 0.0,
            float(np.mean(np.abs(d) > 0.05)) if len(d) else 0.0,
            float((np.percentile(v, 75) - np.percentile(v, 25)) / (median + 1e-12)) if len(v) else 0.0,
            float(np.mean(valid)) if len(rr) else 0.0,
        ]
    ), len(v)


class CausalFeatures:
    """Feed exactly one grid step at a time; filter state persists across steps."""

    def __init__(self, fs, cfg=FeatureConfig()):
        self.fs = float(fs)
        self.cfg = cfg
        if not (0 < cfg.step_seconds <= cfg.short_seconds <= cfg.history_seconds <= 30):
            raise ValueError("window sizes")
        if cfg.short_seconds != 10 or cfg.history_seconds != 30:
            raise ValueError("v1 feature schema uses 10/30s windows")
        if cfg.band_high_hz >= fs / 2:
            raise ValueError("Sampling frequency too low")
        self.step = int(round(fs * cfg.step_seconds))
        self.capacity = int(round(fs * cfg.history_seconds))
        if not np.isclose(self.step / fs, cfg.step_seconds):
            raise ValueError("Step must contain integer samples")
        self.sos = butter(
            cfg.band_order, [cfg.band_low_hz, cfg.band_high_hz], btype="bandpass", fs=fs, output="sos"
        )
        self.zi = np.zeros((len(self.sos), 2, 2))
        self.m = max(1, int(round(fs * cfg.energy_seconds)))
        self.ezi = np.zeros((self.m - 1, 2))
        self.b = np.ones(self.m) / self.m
        self.raw = np.empty((0, 2))
        self.band = self.raw.copy()
        self.energy = self.raw.copy()
        self.bad = np.empty((0, 2), bool)
        self.zero = self.bad.copy()
        self.seen = 0

    def update(self, signal, zero_mask=None):
        x = np.asarray(signal, dtype=np.float64)
        if x.shape != (self.step, 2):
            raise ValueError("Expected one full step and two leads")
        bad = ~np.isfinite(x)
        z = (x == 0) if zero_mask is None else np.asarray(zero_mask, bool)
        if z.shape != x.shape:
            raise ValueError("zero mask shape")
        clean = np.where(bad, 0.0, x)
        band, self.zi = sosfilt(self.sos, clean, axis=0, zi=self.zi)
        energy, self.ezi = lfilter(self.b, [1.0], band * band, axis=0, zi=self.ezi)
        for name, new in [("raw", clean), ("band", band), ("energy", energy), ("bad", bad), ("zero", z)]:
            setattr(self, name, np.concatenate((getattr(self, name), new))[-self.capacity :])
        self.seen += self.step
        n = len(self.raw)
        seconds = n / self.fs
        zero_frac = self.zero.mean(axis=0)
        bad_frac = self.bad.mean(axis=0)
        valid = (
            (zero_frac <= self.cfg.max_bad_fraction)
            & (bad_frac <= self.cfg.max_bad_fraction)
            & (np.std(self.raw, axis=0) > 1e-6)
        )
        lead = int(np.flatnonzero(valid)[0]) if np.any(valid) else 0
        energy = self.energy[:, lead]
        med = np.median(energy)
        mad = np.median(np.abs(energy - med))
        threshold = max(
            med + self.cfg.threshold_mad * mad,
            self.cfg.threshold_p95_fraction * np.percentile(energy, 95),
            1e-12,
        )
        peaks = find_peaks(
            energy, height=threshold, distance=max(1, int(self.fs * self.cfg.refractory_seconds))
        )[0]
        features = []
        counts = []
        for window in (self.cfg.short_seconds, self.cfg.history_seconds):
            length = min(n, int(round(window * self.fs)))
            p = peaks[peaks >= n - length]
            f, count = rr_features(p, self.fs, length / self.fs, self.cfg)
            features.extend(f)
            counts.append(count)
        for c in range(2):
            a = clean[:, c]
            features.extend(
                [
                    np.percentile(a, 95) - np.percentile(a, 5),
                    np.sqrt(np.mean(np.diff(a) ** 2)) if len(a) > 1 else 0.0,
                    np.sqrt(np.mean(band[:, c] ** 2)),
                    float(z[:, c].mean()),
                    float(bad[:, c].mean()),
                ]
            )
        features.extend(
            [valid.sum(), counts[1] >= self.cfg.min_rr, min(1.0, seconds / self.cfg.history_seconds)]
        )
        # Noise or detector failure keeps the endpoint; only missing block data removes it.
        available = (bad.mean(axis=0) <= self.cfg.max_bad_fraction) & (z.mean(axis=0) < 0.95)
        usable = bool(np.any(available))
        return np.asarray(features, np.float64), usable, valid, lead


class ZeroRuns:
    def __init__(self, fs, seconds):
        self.minimum = int(round(fs * seconds))
        self.starts = [None, None]
        self.intervals = [[], []]
        self.seen = 0

    def update(self, z):
        z = np.asarray(z, bool)
        for c in range(2):
            for index in np.flatnonzero(np.diff(np.r_[self.starts[c] is not None, z[:, c]].astype(np.int8))):
                absolute = self.seen + int(index)
                if z[index, c]:
                    self.starts[c] = absolute
                else:
                    if absolute - self.starts[c] >= self.minimum:
                        self.intervals[c].append([self.starts[c], absolute])
                    self.starts[c] = None
        self.seen += len(z)

    def finish(self):
        for c, s in enumerate(self.starts):
            if s is not None and self.seen - s >= self.minimum:
                self.intervals[c].append([s, self.seen])
        return self.intervals


def extract_record(dataset, record, raw_root, out_root, cfg=FeatureConfig(), overwrite=False):
    import wfdb

    record = _name(record)
    base = Path(raw_root) / dataset / record
    out = Path(out_root) / dataset / (record + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        with np.load(out, allow_pickle=False) as saved:
            meta = json.loads(str(saved["metadata"]))
        if meta["schema"] != VERSION or meta["config"] != asdict(cfg):
            raise ValueError("Existing feature schema/config differs; use --overwrite")
        return meta
    if dataset == "afdb" and record in NO_WAVE:
        return dict(record=record, status="no_waveform")
    header = wfdb.rdheader(str(base))
    fs = float(header.fs)
    if header.n_sig != 2:
        raise ValueError("Expected two ECG leads")
    engine = CausalFeatures(fs, cfg)
    total = int(header.sig_len)
    endpoints = np.arange(engine.step, total + 1, engine.step, dtype=np.int64)
    annotation = wfdb.rdann(str(base), "atr")
    intervals = rhythm_intervals(annotation.sample, annotation.aux_note, total)
    X = np.zeros((len(endpoints), len(FEATURE_NAMES)), np.float64)
    signal_mask = np.zeros(len(endpoints), bool)
    channel_valid = np.zeros((len(endpoints), 2), bool)
    zeros = ZeroRuns(fs, cfg.zero_run_seconds)
    k = 0
    chunk_samples = engine.step * max(1, int(60 / cfg.step_seconds))
    units = header.units
    unit_factors = []
    for u in units:
        if u == "mV":
            unit_factors.append(1.0)
        elif u in ("uV", "\u00b5V"):
            unit_factors.append(0.001)
        elif u == "V":
            unit_factors.append(1000.0)
        else:
            raise ValueError("Unknown ECG physical unit " + str(u))
    for start in range(0, len(endpoints) * engine.step, chunk_samples):
        stop = min(start + chunk_samples, len(endpoints) * engine.step)
        rec = wfdb.rdrecord(str(base), sampfrom=start, sampto=stop, physical=False)
        digital = rec.d_signal
        zero = digital == 0
        physical = (digital.astype(float) - np.asarray(header.baseline)) / np.asarray(header.adc_gain)
        for c, fmt in enumerate(header.fmt):
            missing = {"212": -2048, "16": -32768, "80": -128, "24": -8388608, "32": -2147483648}.get(fmt)
            if missing is None:
                raise ValueError("Unsupported digital missing sentinel format " + str(fmt))
            physical[digital[:, c] == missing, c] = np.nan
        physical *= np.asarray(unit_factors)
        zeros.update(zero)
        for a in range(0, len(physical), engine.step):
            X[k], signal_mask[k], channel_valid[k], _ = engine.update(
                physical[a : a + engine.step], zero[a : a + engine.step]
            )
            k += 1
    y, label_mask = endpoint_labels(endpoints, intervals)
    warmup_mask = endpoints / fs >= cfg.history_seconds
    meta = dict(
        schema=VERSION,
        dataset=dataset,
        record=record,
        config=asdict(cfg),
        feature_names=FEATURE_NAMES,
        fs=fs,
        sample_count=total,
        processed_samples=int(endpoints[-1]) if len(endpoints) else 0,
        duration_seconds=total / fs,
        channels=header.sig_name,
        source_units=units,
        feature_units="waveform mV; RR seconds; rate bpm; dimensionless fractions",
        rhythm_intervals=[
            dict(i, start_seconds=i["start_sample"] / fs, end_seconds=i["end_sample"] / fs) for i in intervals
        ],
        digital_zero_intervals=zeros.finish(),
        rhythms=sorted({i["rhythm"] for i in intervals}),
        label_rule="AFIB positive; explicit known other rhythms negative; unlabelled/unknown masked; label at end_sample-1",
        known_label_rows=int(label_mask.sum()),
        signal_valid_rows=int(signal_mask.sum()),
        valid_rows=int((label_mask & signal_mask & warmup_mask).sum()),
        warmup_exclusion_seconds=cfg.history_seconds,
        mask_rule="label known and completed-block signal available and endpoint >=30s; noise/insufficient RR retained",
        valid_channel_rows=channel_valid.sum(axis=0).tolist(),
        normalization="none; fit later on training records only",
        qrs_source="raw causal filtered energy; no annotation beat positions used",
        source=BASE + dataset + "/1.0.0/",
        license="ODC-By-1.0",
        wfdb_version=wfdb.__version__,
    )
    temp = out.with_name(out.name + ".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(
            f,
            X=X,
            y=y,
            t=endpoints / fs,
            end_samples=endpoints,
            label_mask=label_mask,
            signal_mask=signal_mask,
            warmup_mask=warmup_mask,
            mask=label_mask & signal_mask & warmup_mask,
            channel_valid=channel_valid,
            metadata=np.array(json.dumps(meta)),
        )
    temp.replace(out)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["dl", "features"])
    p.add_argument("--dataset", required=True, choices=["afdb", "ltafdb"])
    p.add_argument("--records", nargs="+")
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--out-root", default="data/features")
    p.add_argument("--step-seconds", type=float, default=2.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--mirror", choices=["s3", "physionet"], default="s3")
    p.add_argument("--download-workers", type=int, default=4)
    p.add_argument("--include-qrs", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.mode == "dl":
        acquire(a.dataset, a.raw_root, a.records, a.retries, a.include_qrs, a.mirror, a.download_workers)
        return
    folder = Path(a.raw_root) / a.dataset
    records = a.records or sorted(f.stem for f in folder.glob("*.hea"))
    if not records:
        raise ValueError("No local records")
    report = []
    for record in records:
        meta = extract_record(
            a.dataset, record, a.raw_root, a.out_root, FeatureConfig(step_seconds=a.step_seconds), a.overwrite
        )
        report.append(meta)
        print(
            json.dumps({k: meta[k] for k in ("dataset", "record", "valid_rows", "rhythms") if k in meta}),
            flush=True,
        )
    out = Path(a.out_root) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature_manifest.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
