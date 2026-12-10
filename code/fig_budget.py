"""Figure fig3_budget.pdf: ten configurations at two memory caps on the 27 diagnostic pairs."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, GRAY, DARK = "#0072B2", "#D55E00", "#666666", "#222222"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.6,
        "axes.titlesize": 7.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

ORDER = [
    "b32_uniform_g32",
    "b32_inflated_uniform_g32",
    "b32_inflated_uniform_g64",
    "b32_inflated",
    "b32_samebank_full64",
    "b48_uniform_g40",
    "b48_inflated_uniform_g64",
    "b48_inflated",
    "b48_inflated_q16",
    "b48_samebank_full64",
]
KIND = {
    "uniform": ("Binary64 uniform", "^"),
    "inflated_uniform": ("Corrected uniform", "D"),
    "inflated": ("Corrected fine", "o"),
    "full_fine": ("Binary64 fine*", "x"),
}


def title(ax, letter, text):
    ax.set_title(r"$\mathbf{(" + letter + ")}$ " + text, loc="left", pad=4)


def label(arm):
    name, _ = KIND[arm["kind"]]
    detail = f"K{arm['K']} " + (f"Q{arm['Q']}" if arm["Q"] else f"G{arm['G']}")
    return f"{arm['budget'] // 1024}: {name} {detail}"


def main():
    source = ROOT / "results/bound_storage_inflated_v1/summary.json"
    d = json.loads(source.read_text(encoding="utf-8"))
    assert d["complete"] is True
    arms = d["summary"]
    assert set(ORDER) == set(arms)
    rows = d["rows"]
    pairs = sorted(
        {(r["dataset"], r["record"], r["seed"]) for r in rows}, key=lambda k: (k[0], int(k[2]), int(k[1]))
    )
    assert len(pairs) == 27 and len(rows) == 270
    cov = np.full((len(ORDER), len(pairs)), np.nan)
    for r in rows:
        i = ORDER.index(r["id"])
        j = pairs.index((r["dataset"], r["record"], r["seed"]))
        cov[i, j] = 100 * r["certified_scored"] / r["scored_frames"]
    assert np.isfinite(cov).all()

    fig = plt.figure(figsize=(6.6, 5.5))
    gs_top = fig.add_gridspec(
        1, 2, width_ratios=[1.45, 1.0], left=0.10, right=0.985, top=0.955, bottom=0.625, wspace=0.83
    )
    gs_bot = fig.add_gridspec(1, 1, left=0.27, right=0.925, top=0.448, bottom=0.135)
    ax = fig.add_subplot(gs_top[0, 0])
    tx = fig.add_subplot(gs_top[0, 1])
    hx = fig.add_subplot(gs_bot[0, 0])

    for arm_id in ORDER:
        a = arms[arm_id]
        color = BLUE if a["budget"] == 32768 else ORANGE
        marker = KIND[a["kind"]][1]
        ax.scatter(
            a["bytes"] / 1024,
            100 * a["certified_scored"] / a["scored_frames"],
            s=34,
            color=color,
            marker=marker,
            linewidths=1.2,
            zorder=3,
        )
    for cap, ha, dx in ((32, "left", 0.4), (48, "left", 0.4)):
        ax.axvline(cap, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
        ax.text(
            cap + dx,
            101.6,
            f"{cap} KiB cap",
            fontsize=6.3,
            color=BLUE if cap == 32 else ORANGE,
            va="center",
            ha=ha,
        )
    ax.set_xlabel("Counted numerical memory (KiB)")
    ax.set_ylabel("Certified scored frames (%)")
    ax.set_ylim(60, 103.5)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    handles = [
        Line2D([], [], marker=m, linestyle="", color="#444444", markersize=4.5, label=l)
        for l, m in KIND.values()
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.03),
        frameon=False,
        handlelength=1.0,
        labelspacing=0.3,
        borderaxespad=0.2,
    )
    title(ax, "a", "Memory and certification")

    for i, arm_id in enumerate(ORDER):
        a = arms[arm_id]
        times = [r["warm_median"] for r in rows if r["id"] == arm_id]
        assert len(times) == 27
        value = float(sum(times))
        if "warm_sum" in a:
            assert abs(float(a["warm_sum"]) - value) < 1e-9
        color = BLUE if a["budget"] == 32768 else ORANGE
        tx.plot([0, value], [i, i], color="#CCCCCC", linewidth=1.1)
        tx.scatter(value, i, s=30, color=color, marker=KIND[a["kind"]][1], linewidths=1.2, zorder=3)
        tx.text(value + 0.4, i, f"{value:.1f}", va="center", fontsize=6.3, color=DARK)
    tx.set_yticks(np.arange(len(ORDER)), [label(arms[a]) for a in ORDER], fontsize=6.4)
    tx.invert_yaxis()
    tx.set_xlim(0, 21)
    tx.set_xlabel("Sum of per-pair warm medians (s)")
    tx.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    title(tx, "b", "Warm execution time")

    cmap = LinearSegmentedColormap.from_list("cov", ["#F7FBFF", "#C6DBEF", "#6BAED6", BLUE, "#08306B"])
    im = hx.imshow(cov, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    hx.set_yticks(np.arange(len(ORDER)), [label(arms[a]) for a in ORDER], fontsize=6.4)
    hx.set_xticks(
        np.arange(len(pairs)),
        [f"{'L' if ds == 'ltafdb' else 'S'}{rec}/{seed}" for ds, rec, seed in pairs],
        rotation=90,
        fontsize=6.2,
    )
    hx.set_xticks(np.arange(-0.5, len(pairs), 1), minor=True)
    hx.set_yticks(np.arange(-0.5, len(ORDER), 1), minor=True)
    hx.grid(which="minor", color="white", linewidth=0.6)
    hx.tick_params(which="minor", length=0)
    hx.tick_params(which="major", length=0)
    for s in ("top", "right", "left", "bottom"):
        hx.spines[s].set_visible(False)
    hx.axhline(4.5, color="white", linewidth=2.2)
    for i, j in np.argwhere((cov < 100) & (cov >= 99)):
        hx.plot(j, i, marker=".", color="white", markersize=2.5)
    cb = fig.colorbar(im, ax=hx, fraction=0.022, pad=0.012)
    cb.set_label("Certified (%)", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.3)
    title(hx, "c", "Certified frames per pair (L: LTAFDB, S: SHDB-AF; record/model)")
    fig.text(
        0.27,
        0.012,
        "* Beyond-cap binary64 precision controls.  Dots mark pairs above 99% but incomplete.",
        fontsize=6.3,
        color=GRAY,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_budget.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    evidence = dict(
        source=str(source.relative_to(ROOT)).replace("\\", "/"),
        pairs=[list(p) for p in pairs],
        order=ORDER,
        coverage_percent=np.round(cov, 4).tolist(),
        incomplete_cells=int((cov < 100).sum()),
    )
    (OUT / "fig3_budget.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("fig3 written; incomplete cells", evidence["incomplete_cells"])


if __name__ == "__main__":
    main()
