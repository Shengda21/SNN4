"""Allowance at the first unresolved spike for grouped or individual magnitude histories, with and without fine error histories."""

from pathlib import Path
import json, numpy as np
from scipy.signal import lfilter
from run_sparse_fine import load_case, write, ROOT
import ecg_sparse_fine as sparse
import ecg_model as model


def main():
    banks = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text())
    fit = banks["nominal_banks"]["legacy_positive_refit"]
    rows = []
    for ds, rec, seed in [("ltafdb", "01", 321), ("shdb-af", "052", 323), ("shdb-af", "117", 322)]:
        f, base, kw, mask = load_case(ds, rec, seed)
        q, _ = model.coefficients(kw["alpha"], kw["h"], kw["leak"])
        with np.load(
            ROOT / f"results/comparisons/fexternal_frac_a06_s{seed}/{ds}/{rec}/full_reference.npz"
        ) as z:
            rz = z["logit"].copy()
        for groups in [32, 64]:
            for Q in [0, 11, 14]:
                err = banks["error_banks"][str(Q or 11)]
                r = sparse.solve(
                    *base,
                    **kw,
                    fit=fit,
                    error_fit=err,
                    selected_ids=np.arange(64) if Q else (),
                    groups=groups,
                    capture_diagnostics=True,
                )
                ids = np.argwhere(~r["certified"])
                first = ids[0].tolist() if len(ids) else None
                row = dict(
                    dataset=ds,
                    record=rec,
                    seed=seed,
                    G=groups,
                    Q=Q,
                    coverage=float(np.mean(r["alarm_certified"][mask])),
                    internal_unknown=int(np.sum(~r["certified"])),
                    first=first,
                    numeric_bytes=r["numeric_bytes"],
                )
                if first:
                    n, d = first
                    g = d * groups // 64
                    groupids = np.flatnonzero(np.arange(64) * groups // 64 == g)
                    u = r["voltage"] - kw["theta"] * r["spikes"]
                    old = u[: max(0, n - 8)]
                    maxabs = np.max(np.abs(old[:, groupids]), axis=1) if len(old) else np.zeros(0)
                    mag = 0.0
                    for b, rho in zip(fit["weights"], fit["rho"]):
                        mag += b * float(lfilter([1.0], [1.0, -rho], maxabs)[-1]) if len(old) else 0.0
                    an = (n + 1.0) ** (1.0 - kw["alpha"]) - n ** (1.0 - kw["alpha"])
                    aw = 9.0 ** (1.0 - kw["alpha"]) - 8.0 ** (1.0 - kw["alpha"])
                    allow = min(max(0.0, aw - an) * np.max(np.abs(u[:n, d])), mag / (1.0 - fit["epsilon"]))
                    forcing = q * fit["epsilon"] * allow
                    cushion = 2e-12 * (1.0 + abs(r["voltage"][n, d]))
                    row.update(
                        voltage=float(r["voltage"][n, d]),
                        margin=float(abs(r["voltage"][n, d] - kw["theta"])),
                        bound=float(r["error_pre"][n, d]),
                        forcing=float(forcing),
                        cushion=float(cushion),
                        inherited=float(r["error_pre"][n, d] - forcing - cushion),
                        group_neurons=groupids.tolist(),
                    )
                rows.append(row)
                print(json.dumps(row), flush=True)
        write(
            ROOT / "results/sparse_guard_diagnosis_v1/analysis.json",
            dict(
                rows=rows,
                scope="Factorial diagnostics, all-neuron teacher arms exceed48KiB; no deployment claim.",
            ),
        )


if __name__ == "__main__":
    main()
