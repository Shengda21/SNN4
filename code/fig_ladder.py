"""Figure fig_ladder.pdf: changed and certified alarms along the kernel accuracy ladder."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
HOURS = 2 / 3600


def title(ax, letter, text):
    ax.set_title(r"$\mathbf{(" + letter + ")}$ " + text, loc="left", pad=4)


def main():
    src = ROOT / "results/agreement_ladder_v1"
    plan = json.loads((src / "run_plan.json").read_text(encoding="utf-8"))
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((src / "cases").rglob("*.json"))]
    assert len(cases) == 651 and all(
        c["complete"] and [r["arm"] for r in c["rows"]] == plan["arms"] for c in cases
    )
    rows = [(c["case"], r) for c in cases for r in c["rows"]]
    assert sum(r["wrong"] + r["internal_wrong"] for _, r in rows) == 0
    dev_len = max(r["frames"] for c, r in rows if c["dataset"] == "afdb") * HOURS

    stats = {}
    for arm in plan["arms"]:
        dev = [r for c, r in rows if r["arm"] == arm and c["dataset"] == "afdb"]
        ev = [r for c, r in rows if r["arm"] == arm and c["dataset"] != "afdb"]
        assert len(dev) == 69 and len(ev) == 582
        n = sum(r["scored"] for r in ev)
        stats[arm] = dict(
            eps=ev[0]["epsilon"],
            quad=arm.startswith("logquad"),
            dev=100 * np.mean([r["alarm_flips"] > 0 for r in dev]),
            ev=100 * np.mean([r["alarm_flips"] > 0 for r in ev]),
            ev_pairs=sum(r["alarm_flips"] > 0 for r in ev),
            dev_pairs=sum(r["alarm_flips"] > 0 for r in dev),
            cert=100 * sum(r["certified_scored"] for r in ev) / n,
            same=100 * (1 - sum(r["alarm_flips"] for r in ev) / n),
            first=[r["first_alarm_flip"] * HOURS for r in ev if r["alarm_flips"] > 0],
        )

    fig = plt.figure(figsize=(6.6, 2.85))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 1.0, 1.05], left=0.075, right=0.985, top=0.88, bottom=0.255, wspace=0.5
    )
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))
    fams = ((False, BLUE, "o", "Fitted banks"), (True, ORANGE, "s", "Quadrature banks"))

    # (a) pairs with a changed alarm
    for quad, color, marker, _ in fams:
        arms = sorted((a for a in stats if stats[a]["quad"] == quad), key=lambda a: stats[a]["eps"])
        e = [stats[a]["eps"] for a in arms]
        ax.plot(
            e,
            [stats[a]["ev"] for a in arms],
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.1,
            mec="white",
            mew=0.6,
            zorder=3,
        )
        ax.plot(
            e,
            [stats[a]["dev"] for a in arms],
            color=color,
            marker=marker,
            ms=4.2,
            lw=0.9,
            ls="--",
            mfc="white",
            mec=color,
            mew=0.9,
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.45)
    ax.set_ylim(-0.03, 150)
    ax.set_yticks([0, 0.1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
    ax.set_xlim(1e-9, 0.2)
    ax.set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_xlabel(r"Relative kernel error $\varepsilon_K$")
    ax.set_ylabel("Pairs with a changed alarm (%)")
    hand = [
        Line2D([], [], color=BLUE, marker="o", mec="white", lw=1.1, ms=4.2, label="Fitted banks"),
        Line2D([], [], color=ORANGE, marker="s", mec="white", lw=1.1, ms=4.2, label="Quadrature banks"),
        Line2D([], [], color=GRAY, lw=1.1, label="Evaluation, 582 pairs"),
        Line2D(
            [], [], color=GRAY, lw=0.9, ls="--", marker="o", mfc="white", ms=4, label="Development, 69 pairs"
        ),
    ]
    fig.legend(
        handles=hand,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.4,
    )
    title(ax, "a", "Changed alarms")

    # (b) certified against unchanged alarms
    for quad, color, marker, _ in fams:
        arms = sorted((a for a in stats if stats[a]["quad"] == quad), key=lambda a: stats[a]["eps"])
        bx.plot(
            [stats[a]["eps"] for a in arms],
            [stats[a]["cert"] for a in arms],
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.1,
            mec="white",
            mew=0.6,
            zorder=3,
        )
    allarms = sorted(stats, key=lambda a: stats[a]["eps"])
    bx.plot(
        [stats[a]["eps"] for a in allarms], [stats[a]["same"] for a in allarms], color=GRAY, lw=1.1, zorder=2
    )
    bx.text(3e-4, 103.5, "alarms unchanged", color=GRAY, fontsize=6.6, ha="center", va="bottom")
    p = stats["legacy_positive_refit"]
    bx.annotate(
        f"primary bank,\n{p['cert']:.1f}% certified",
        (p["eps"] * 1.3, p["cert"] - 1),
        (1.2e-6, 86),
        fontsize=6.3,
        color=DARK,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY),
    )
    bx.text(1.6e-6, 46, "certified", color=DARK, fontsize=6.6, ha="left")
    bx.set_xscale("log")
    bx.set_xlim(1e-9, 0.2)
    bx.set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1])
    bx.set_ylim(-3, 112)
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_xlabel(r"Relative kernel error $\varepsilon_K$")
    bx.set_ylabel("Scored frames, evaluation pairs (%)")
    title(bx, "b", "Agreement and its proof")

    # (c) hour of the first changed alarm where development testing showed none
    pick = [
        ("fit_k21_canonical_nnls", BLUE, "o", "Fitted\n$\\varepsilon_K=3.4{\\times}10^{-5}$"),
        ("fit_k24_canonical_nnls", BLUE, "o", "Fitted\n$\\varepsilon_K=4.1{\\times}10^{-6}$"),
        ("logquad_40", ORANGE, "s", "Quadrature\n$\\varepsilon_K=7.0{\\times}10^{-7}$"),
    ]
    rng = np.random.default_rng(7)
    for i, (arm, color, marker, lab) in enumerate(pick):
        s = stats[arm]
        assert s["dev_pairs"] == 0
        h = np.array(s["first"])
        y = len(pick) - 1 - i + rng.uniform(-0.17, 0.17, len(h))
        cx.scatter(h, y, s=14, color=color, marker=marker, edgecolors="white", linewidths=0.5, zorder=3)
        late = int(np.sum(h > dev_len))
        cx.text(
            26.6,
            len(pick) - 1 - i + 0.33,
            f"{late} of {len(h)} after",
            fontsize=6.3,
            color=DARK,
            ha="right",
            va="bottom",
        )
    cx.axvline(dev_len, color=GRAY, lw=0.8, ls=":", zorder=1)
    cx.text(
        dev_len - 0.4,
        2.42,
        "longest development\nrecording",
        fontsize=6.3,
        color=GRAY,
        ha="right",
        va="bottom",
    )
    cx.set_yticks(range(len(pick)), [p[3] for p in pick][::-1])
    cx.tick_params(axis="y", length=0, labelsize=6.5)
    cx.set_ylim(-0.5, len(pick) + 0.05)
    cx.set_xlim(0, 26.8)
    cx.set_xticks([0, 6, 12, 18, 24])
    cx.set_xlabel("Hour of first changed alarm")
    cx.spines["left"].set_visible(False)
    title(cx, "c", "Missed by testing")
    cx.yaxis.set_label_position("right")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_ladder.pdf")
    fig.savefig(OUT / "fig_ladder.png", dpi=220)
    print(
        {
            a: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "first"}
            for a, s in stats.items()
        }
    )


if __name__ == "__main__":
    main()
