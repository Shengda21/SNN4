"""Figure fig4_reserved.pdf: the 48 KiB configurations on the 519 reserved pairs."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, GRAY, DARK, GREEN = "#0072B2", "#D55E00", "#666666", "#222222", "#009E73"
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
FINE, UNI, F64 = "b48_inflated", "b48_inflated_uniform_g64", "b48_samebank_full64"


def title(ax, letter, text):
    ax.set_title(r"$\mathbf{(" + letter + ")}$ " + text, loc="left", pad=4)


def short(key):
    ds, rec, seed = key
    return f"{'L' if ds == 'ltafdb' else 'S'}{rec}/{seed}"


def main():
    source = ROOT / "results/bound_storage_confirmation_v1/summary.json"
    d = json.loads(source.read_text(encoding="utf-8"))
    assert d["complete"] is True and d["cases_completed"] == 519
    by = {}
    for r in d["rows"]:
        by.setdefault((r["dataset"], r["record"], r["seed"]), {})[r["id"]] = r
    keys = sorted(by, key=lambda k: (k[0], int(k[2]), k[1]))
    assert len(keys) == 519 and all(set(by[k]) == {FINE, UNI, F64} for k in keys)
    for k in keys:
        assert by[k][FINE]["scored_frames"] == by[k][UNI]["scored_frames"] == by[k][F64]["scored_frames"]
        assert by[k][FINE]["certified_scored"] == by[k][F64]["certified_scored"]
    unc_f = np.array([by[k][FINE]["scored_frames"] - by[k][FINE]["certified_scored"] for k in keys])
    unc_u = np.array([by[k][UNI]["scored_frames"] - by[k][UNI]["certified_scored"] for k in keys])
    ds = np.array([k[0] for k in keys])
    analysis = json.loads(
        (ROOT / "results/precision_route_analysis_v1/analysis.json").read_text(encoding="utf-8")
    )
    conf = analysis["confirmation519"]
    assert conf["complete"] is True

    fig = plt.figure(figsize=(6.6, 2.9))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 0.95, 1.1], left=0.08, right=0.985, top=0.9, bottom=0.19, wspace=0.6
    )
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))

    for name, color, marker, lab in (
        ("ltafdb", BLUE, "o", "LTAFDB, 237 pairs"),
        ("shdb-af", ORANGE, "^", "SHDB-AF, 282 pairs"),
    ):
        m = ds == name
        ax.scatter(
            unc_u[m],
            unc_f[m],
            s=16,
            color=color,
            marker=marker,
            alpha=0.75,
            linewidths=0.6,
            edgecolors="white",
            zorder=3,
            label=lab,
        )
    lim = max(unc_u.max(), unc_f.max()) * 1.8
    ax.plot([0, lim], [0, lim], color="#BBBBBB", linewidth=0.7, zorder=1)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(-1.2, lim)
    ax.set_ylim(-1.2, lim)
    ticks = [0, 10, 100, 1000, 10000]
    ax.set_xticks(ticks, ["0", "10", "$10^2$", "$10^3$", "$10^4$"])
    ax.set_yticks(ticks, ["0", "10", "$10^2$", "$10^3$", "$10^4$"])
    ax.set_xlabel("Corrected uniform")
    ax.set_ylabel("Corrected fine")
    gains = [k for k in keys if by[k][FINE]["certified_scored"] > by[k][UNI]["certified_scored"]]
    losses = [k for k in keys if by[k][FINE]["certified_scored"] < by[k][UNI]["certified_scored"]]
    assert not losses
    offsets = {
        ("shdb-af", "084", 323): (1200, 2.2),
        ("shdb-af", "056", 322): (60, 9),
        ("shdb-af", "019", 322): (4000, 300),
    }
    for k in gains:
        i = keys.index(k)
        if k in offsets:
            ax.annotate(
                short(k),
                xy=(unc_u[i], unc_f[i]),
                xytext=offsets[k],
                fontsize=6.2,
                ha="center" if k[1] == "019" else "left",
                va="center",
                color=DARK,
                arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.6, shrinkB=2),
            )
    ax.text(
        0.97,
        0.43,
        f"{len(gains)} pairs below\nthe diagonal,\n0 above, {519 - len(gains)} on it",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.3,
        color=DARK,
    )
    ax.legend(loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.1)
    title(ax, "a", "Uncertified frames per pair")

    items = []
    for lab, block in (
        ("All 519 pairs", conf),
        ("LTAFDB, 237", conf["per_dataset"]["ltafdb"]),
        ("SHDB-AF, 282", conf["per_dataset"]["shdb-af"]),
    ):
        c = [c for c in block["comparisons"] if c["first"] == FINE and c["second"] == UNI]
        assert len(c) == 1
        c = c[0]
        items.append((lab, c["coverage_difference_pp"], c["ci95_pp"], c["gain_pairs"], c["loss_pairs"]))
    ys = np.arange(len(items))
    for y, (lab, est, (lo, hi), g, l) in zip(ys, items):
        bx.plot([lo, hi], [y, y], color=GRAY, linewidth=1.3, solid_capstyle="butt")
        bx.plot([lo, lo], [y - 0.12, y + 0.12], color=GRAY, linewidth=1.0)
        bx.plot([hi, hi], [y - 0.12, y + 0.12], color=GRAY, linewidth=1.0)
        bx.scatter(est, y, s=28, color=BLUE, zorder=3)
        bx.text(
            0.0, y - 0.3, f"{est:.6f}  [{lo:.6f}, {hi:.6f}]", fontsize=6.1, color=DARK, ha="left", va="center"
        )
    bx.axvline(0, color="#BBBBBB", linewidth=0.7, zorder=0)
    bx.set_yticks(ys, [it[0] for it in items])
    bx.set_ylim(len(items) - 0.5, -0.7)
    bx.set_xlim(-0.05, 0.8)
    bx.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    bx.set_xlabel("Fine minus uniform (pp)")
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    title(bx, "b", "Paired difference, 95% CI")

    inc = [k for k in keys if unc_f[keys.index(k)] > 0 or unc_u[keys.index(k)] > 0]
    inc.sort(key=lambda k: 100 * by[k][FINE]["coverage"])
    ys = np.arange(len(inc))
    for y, k in zip(ys, inc):
        u, f = 100 * by[k][UNI]["coverage"], 100 * by[k][FINE]["coverage"]
        if f - u >= 1:
            cx.annotate(
                "",
                xy=(f, y),
                xytext=(u, y),
                arrowprops=dict(
                    arrowstyle="-|>", color=GREEN, linewidth=1.0, mutation_scale=7, shrinkA=2, shrinkB=2
                ),
            )
        cx.scatter(u, y, s=22, color=GRAY, zorder=3)
        cx.scatter(f, y, s=22, color=BLUE, zorder=4, edgecolors="white", linewidths=0.5)
    cx.set_yticks(ys, [short(k) for k in inc], fontsize=6.4)
    cx.invert_yaxis()
    cx.set_xlim(35, 102)
    cx.set_xlabel("Certified scored frames (%)")
    cx.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=GRAY, markersize=4.5, label="Corrected uniform"),
        Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=4.5, label="Corrected fine"),
    ]
    cx.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.0, 0.55),
        frameon=False,
        handlelength=1.0,
        borderaxespad=0.1,
    )
    title(cx, "c", f"The {len(inc)} incomplete pairs")

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"fig4_reserved.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    evidence = dict(
        source=str(source.relative_to(ROOT)).replace("\\", "/"),
        pairs=519,
        gain_pairs=[list(k) for k in gains],
        incomplete_pairs=[list(k) for k in inc],
        differences=[
            dict(label=it[0], estimate_pp=it[1], ci95_pp=it[2], gain=it[3], loss=it[4]) for it in items
        ],
    )
    (OUT / "fig4_reserved.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("fig4 written; gains", [short(tuple(k)) for k in evidence["gain_pairs"]], "incomplete", len(inc))


if __name__ == "__main__":
    main()
