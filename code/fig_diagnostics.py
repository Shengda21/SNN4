"""Figure fig2_diagnostics.pdf: one unresolved spike, prefix versus continuing test, first failing comparison, reset image.

Inputs: results/revision_mechanism, results/sparse_guard_diagnosis_v1, results/reset_envelope.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, LogFormatterMathtext
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, GRAY, GREEN, DARK, LIGHT = "#0072B2", "#D55E00", "#666666", "#009E73", "#222222", "#BBBBBB"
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


def title(ax, letter, text):
    ax.set_title(r"$\mathbf{(" + letter + ")}$ " + text, loc="left", pad=4)


def panel_ab(ax, flags):
    source = ROOT / "results/revision_mechanism/pairs/fexternal_frac_a06_s321/ltafdb/00/snippet_rank32.csv"
    d = np.genfromtxt(source, delimiter=",", names=True)
    t = d["time_seconds"]
    dt = float(t[1] - t[0])
    assert len(d) == 61 and np.allclose(np.diff(t), dt)
    idx = np.flatnonzero(d["new_uncertain_spikes"] > 0)
    origin = float(t[idx[0]])
    x = t - origin
    edges = np.r_[x, x[-1] + dt]
    lower, upper, reference = d["alarm_score_lower"], d["alarm_score_upper"], d["reference_score"]
    threshold = float(d["threshold"][0])
    assert np.all(lower > 0) and np.all(upper > 0) and np.all(reference > 0)
    extra = (d["final_certified"] == 1) & (d["prefix_certified"] == 0) & (d["scored"] == 1)
    starts = np.flatnonzero(extra & ~np.r_[False, extra[:-1]])
    ends = np.flatnonzero(extra & ~np.r_[extra[1:], False]) + 1
    windows = [(float(edges[a]), float(edges[b])) for a, b in zip(starts, ends)]
    for a, b in windows:
        for target in (ax, flags):
            target.axvspan(a, b, color=GREEN, alpha=0.10, zorder=0)
    ax.fill_between(
        edges,
        np.r_[lower, lower[-1]],
        np.r_[upper, upper[-1]],
        step="post",
        color=BLUE,
        alpha=0.22,
        label="Score interval",
    )
    ax.step(x, upper, where="post", color=BLUE, linewidth=0.9)
    ax.step(x, lower, where="post", color=BLUE, linewidth=0.9)
    ax.step(x, reference, where="post", color=DARK, linestyle="--", linewidth=1.0, label="Full-history score")
    ax.axhline(threshold, color=ORANGE, linestyle=":", linewidth=1.0, label=f"Alarm threshold {threshold:g}")
    ax.set_yscale("log")
    ax.set_ylim(float(lower.min()) * 0.55, 1.9)
    ax.yaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-8, 1e-4, 1]))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Alarm score (log scale)")
    title(ax, "a", "Score interval, record 00, model 321, rank 32")
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.5)
    ax.tick_params(axis="x", labelbottom=False)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        handlelength=1.5,
        borderaxespad=0.2,
    )
    rows = [
        ("Prefix certified", d["prefix_certified"] == 1, GRAY),
        ("Continuing certified", d["final_certified"] == 1, BLUE),
        ("Unresolved spike", d["new_uncertain_spikes"] > 0, DARK),
    ]
    for y, (label, active, color) in zip([2, 1, 0], rows):
        flags.add_patch(
            Rectangle(
                (edges[0], y - 0.26),
                edges[-1] - edges[0],
                0.52,
                facecolor="#F2F2F2",
                edgecolor="#D9D9D9",
                linewidth=0.5,
            )
        )
        for i, a in enumerate(active):
            if a:
                flags.add_patch(Rectangle((edges[i], y - 0.26), dt, 0.52, facecolor=color, edgecolor="none"))
    flags.set_yticks([2, 1, 0], [r[0] for r in rows])
    flags.tick_params(axis="y", length=0, pad=3)
    flags.spines["left"].set_visible(False)
    flags.set_ylim(-0.5, 2.6)
    title(flags, "b", "Decision flags (filled = true)")
    flags.set_xlabel(f"Time from first unresolved spike at {int(origin):,} s (s)")
    flags.set_xlim(edges[0], x[-1])
    flags.set_xticks([-30, 0, 30, 60, 90])
    for target in (ax, flags):
        target.axvline(0, color=GRAY, linestyle="--", linewidth=0.8)
        for a, b in windows:
            target.axvline(b, color="#A6A6A6", linestyle=":", linewidth=0.7)
    for a, b in windows:
        flags.text(
            (a + b) / 2,
            1.56,
            f"+{int(extra.sum())} decisions",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=DARK,
        )
    return dict(
        source=str(source.relative_to(ROOT)).replace("\\", "/"),
        origin_seconds=origin,
        additional_decisions=int(extra.sum()),
        windows=windows,
    )


def panel_c(ax):
    source = ROOT / "results/revision_mechanism/coverage_state.csv"
    d = np.genfromtxt(source, delimiter=",", names=True, dtype=None, encoding="utf-8")
    d = d[d["dataset"] == "ltafdb"]
    seeds = sorted(set(d["seed"].tolist()))
    ranks = sorted(set(d["rank"].tolist()))
    assert set(d["records"].tolist()) == {84}
    gains32 = []
    for seed in seeds:
        rows = d[d["seed"] == seed]
        rows = rows[np.argsort(rows["rank"])]
        ax.plot(
            rows["rank"], 100 * rows["final_coverage"], color=BLUE, marker="o", markersize=3, linewidth=1.1
        )
        ax.plot(
            rows["rank"],
            100 * rows["prefix_coverage"],
            color=GRAY,
            marker="s",
            markersize=2.6,
            linewidth=1.0,
            linestyle="--",
        )
        r32 = rows[rows["rank"] == 32][0]
        gains32.append(100 * (r32["final_coverage"] - r32["prefix_coverage"]))
    ax.axvline(32, color=LIGHT, linestyle=":", linewidth=0.8, zorder=0)
    lo, hi = min(gains32), max(gains32)
    ax.annotate(
        f"rank 32:\n+{lo:.2f} to +{hi:.2f} pp",
        xy=(32.3, 50),
        xytext=(36, 24),
        fontsize=6.6,
        ha="left",
        va="center",
        color=DARK,
        arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.6),
    )
    ax.set_xticks(ranks)
    ax.set_xlabel("Nominal rank $K$ (84 LTAFDB recordings)")
    ax.set_ylabel("Certified scored frames (%)")
    ax.set_ylim(-3, 103)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.5)
    handles = [
        Line2D(
            [], [], color=BLUE, marker="o", markersize=3, linewidth=1.1, label="Continuing test, 3 models"
        ),
        Line2D(
            [],
            [],
            color=GRAY,
            marker="s",
            markersize=2.6,
            linewidth=1.0,
            linestyle="--",
            label="Prefix test, 3 models",
        ),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.8)
    title(ax, "c", "Prefix versus continuing test")
    return dict(source=str(source.relative_to(ROOT)).replace("\\", "/"), rank32_gain_pp=[lo, hi], seeds=seeds)


def panel_d(ax):
    source = ROOT / "results/sparse_guard_diagnosis_v1/analysis.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["rows"]
    cases = [
        ("ltafdb", "01", 321, "LTAFDB 01 / model 321"),
        ("shdb-af", "052", 323, "SHDB-AF 052 / model 323"),
    ]
    arms = [
        (32, 0, "G32", GRAY),
        (32, 14, "G32 + Q14", BLUE),
        (64, 0, "G64", GRAY),
        (64, 14, "G64 + Q14", BLUE),
    ]
    scale = 1e9
    y = 0
    yticks, ylabels, evidence = [], [], []
    for dataset, record, seed, name in cases:
        header = y
        ax.text(0.15, header, name, ha="left", va="center", fontsize=6.6, color=DARK)
        y += 1
        block_top = y
        margin = None
        for G, Q, label, color in arms:
            r = [
                r
                for r in rows
                if (r["dataset"], r["record"], r["seed"], r["G"], r["Q"]) == (dataset, record, seed, G, Q)
            ]
            assert len(r) == 1, (dataset, record, G, Q)
            r = r[0]
            if r["first"] is None:
                assert r["coverage"] == 1.0 and r["internal_unknown"] == 0
                ax.text(
                    margin + 0.25 if margin is not None else 0.15,
                    y,
                    "record complete",
                    va="center",
                    ha="left",
                    fontsize=6.4,
                    color=color,
                    fontstyle="italic",
                )
                evidence.append(dict(record=record, seed=seed, G=G, Q=Q, bound=None, complete=True))
            else:
                margin = r["margin"] * scale
                ax.barh(y, r["bound"] * scale, height=0.64, color=color)
                evidence.append(
                    dict(
                        record=record,
                        seed=seed,
                        G=G,
                        Q=Q,
                        bound=r["bound"],
                        margin=r["margin"],
                        complete=False,
                    )
                )
            yticks.append(y)
            ylabels.append(label)
            y += 1
        ax.plot([margin, margin], [block_top - 0.45, y - 1 + 0.45], color=ORANGE, linewidth=1.3)
        ax.text(9.1, header, f"margin {margin:.2f}", color=ORANGE, fontsize=6.4, ha="right", va="center")
        y += 0.6
    ax.set_yticks(yticks, ylabels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(y - 0.9, -0.6)
    ax.set_xlim(0, 9.2)
    ax.set_xlabel(r"Error radius ($\times10^{-9}$)")
    ax.spines["left"].set_visible(False)
    title(ax, "d", "First failing comparison")
    return dict(source=str(source.relative_to(ROOT)).replace("\\", "/"), rows=evidence)


def panel_e(ax):
    source = ROOT / "results/reset_envelope/pilot_summary.json"
    d = json.loads(source.read_text(encoding="utf-8"))
    items = []
    for p in d["pairs"]:
        for r in p["rows"]:
            if r["name"] == "full_fine_r64_e16" and "max_post" in r["legacy"]:
                items.append(
                    (
                        p["record"],
                        int(p["seed"]),
                        r["legacy"]["max_post"],
                        r["tight"]["max_post"],
                        int(r["legacy"]["uncertain_events"]),
                        int(r["tight"]["uncertain_events"]),
                    )
                )
    items.sort(key=lambda it: int(it[0]))
    xs = np.arange(len(items))
    w = 0.36
    ax.bar(xs - w / 2, [it[2] for it in items], width=w, color=GRAY, label=r"Additive $B+\theta\chi$")
    ax.bar(xs + w / 2, [it[3] for it in items], width=w, color=BLUE, label=r"Sharp image $E^*$")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 30000)
    ax.set_yticks([1, 10, 100, 1000])
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Largest post-reset allowance")
    ax.set_xticks(xs, [f"record {it[0]}" for it in items])
    ax.set_xlabel("LTAFDB, model 321")
    ax.text(
        -0.4,
        420,
        "unresolved spikes, additive $\\to$ sharp:",
        ha="left",
        va="bottom",
        fontsize=6.2,
        color=GRAY,
    )
    for x, it in zip(xs, items):
        ax.text(x, 30, f"{it[4]:,}\n$\\to$ {it[5]:,}", ha="center", va="bottom", fontsize=6.2, color=DARK)
    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=2,
        handlelength=1.0,
        columnspacing=1.2,
        bbox_to_anchor=(-0.02, 1.03),
    )
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.5)
    title(ax, "e", "Sharp reset image")
    return dict(
        source=str(source.relative_to(ROOT)).replace("\\", "/"),
        rows=[
            dict(
                record=it[0],
                seed=it[1],
                legacy_max_post=it[2],
                tight_max_post=it[3],
                legacy_unresolved=it[4],
                tight_unresolved=it[5],
            )
            for it in items
        ],
    )


def main():
    fig = plt.figure(figsize=(6.6, 4.7))
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.3, 1.0],
        height_ratios=[2.35, 1.6],
        left=0.16,
        right=0.985,
        top=0.925,
        bottom=0.085,
        wspace=0.32,
        hspace=0.44,
    )
    left = outer[0, 0].subgridspec(2, 1, height_ratios=[1.75, 1.0], hspace=0.3)
    ax_a = fig.add_subplot(left[0])
    ax_b = fig.add_subplot(left[1], sharex=ax_a)
    ax_c = fig.add_subplot(outer[0, 1])
    ax_d = fig.add_subplot(outer[1, 0])
    ax_e = fig.add_subplot(outer[1, 1])
    evidence = dict(ab=panel_ab(ax_a, ax_b), c=panel_c(ax_c), d=panel_d(ax_d), e=panel_e(ax_e))
    # One legend row above (a) keeps the curves uncovered; (a) and (c) share the title height.
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
        borderaxespad=0.1,
    )
    for ax in (ax_a, ax_c):
        ax.set_title(ax.get_title(loc="left"), loc="left", pad=15)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_diagnostics.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    (OUT / "fig2_diagnostics.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("fig2 written; rank-32 gain pp", evidence["c"]["rank32_gain_pp"])


if __name__ == "__main__":
    main()
