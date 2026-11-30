"""
Figure 1: overall score (chrF) and the three skills against model size. Open-weight models only, since GPT sizes aren't published.
Thinking off (Qwen) or no thinking mode (Gemma).

    .venv.nosync/bin/python scoring/plots/fig1_model_size.py [--size 1000]

Draws two versions: log-scaled and linear x-axis. Sizes are total parameters (model_sizes.csv).
"""

import argparse
import csv

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import common as c

FAMILIES = ("Gemma 3", "Qwen3.5")
PANELS = {"chrf": ("Overall (chrF)", None), **c.SKILLS}


def model_sizes():
    with open(c.HERE / "model_sizes.csv", encoding="utf-8", newline="") as f:
        return {r["model"]: float(r["total_billions"]) for r in csv.DictReader(f)}


def draw(size, scale):
    sizes, rows = model_sizes(), []
    fig, axes = c.plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)
    for ax, (metric, (title, coverage)) in zip(axes, PANELS.items()):
        base = c.floor("to_conlang", size, "chrf") if metric == "chrf" else c.baseline(size, metric)
        ax.axhline(base, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for family in FAMILIES:
            group = c.without_thinking((family,))
            xs = [sizes[m] for m, _ in group]
            points = [c.score("to_conlang", size, m, t, metric) for m, t in group]
            color = c.COLOR[family]
            ax.plot(xs, [p[0] for p in points], color=c.blend(color, 0.6), lw=1.4, zorder=2)
            for x, (value, low, high), (m, thinking) in zip(xs, points, group):
                cover = c.score("to_conlang", size, m, thinking, coverage)[0] if coverage else None
                tone = c.blend(color, 0.3 + 0.7 * cover if coverage else 1)
                ax.plot([x, x], [low, high], color=tone, lw=1.2, zorder=3, solid_capstyle="butt")
                ax.plot(x, value, marker=c.MARKER[family], ms=7, mec=tone, mfc=tone, ls="none", zorder=4)
                rows.append({"size": size, "metric": metric, "model": m, "thinking": thinking,
                             "parameters_billions": sizes[m], "score": value, "low": low, "high": high,
                             "coverage": cover if coverage else "", "baseline": base})
        ax.set(title=title, xscale=scale, ylim=(-0.05, 1.05))
        if scale == "log":
            ticks = sorted(sizes.values())
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            for tick, label in zip(ticks, ax.set_xticklabels([f"{t:g}" for t in ticks])):
                if tick in (27, 35):  # too close together to center both
                    label.set_horizontalalignment("right" if tick == 27 else "left")
            ax.set_xlim(ticks[0] * 0.75, ticks[-1] * 1.35)
        else:
            ax.set_xticks(range(0, 401, 100))
            ax.set_xlim(-12, 420)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(f"Total parameters (billions{', log scale' if scale == 'log' else ''})")
        ax.annotate("floor" if metric == "chrf" else "baseline", (0.995, base), xycoords=("axes fraction", "data"), xytext=(0, -3), textcoords="offset points", ha="right",
                    va="top", fontsize=7.5, color=c.MUTED)
    axes[0].set_ylabel("Score")
    handles = [Line2D([], [], marker=c.MARKER[f], ms=7, color=c.COLOR[f], label=f) for f in FAMILIES]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=2)
    fig.suptitle(f"Overall score and skills by model size, English to conlang, {size}-word story, no thinking", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bars: 95% intervals over test sentences. Paler points (order and grammar): the score covers less of the test, because "
                  "fewer roots were right.\nQwen often reasons in its written answer even with thinking off.", fontsize=7.5, color=c.MUTED)
    c.save(fig, f"fig1_model_size_total{'_linear' if scale == 'linear' else ''}_{size}", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="1000", choices=c.SIZES)
    size = parser.parse_args().size
    for scale in ("log", "linear"):
        draw(size, scale)
