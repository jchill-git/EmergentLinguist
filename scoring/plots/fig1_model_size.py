"""
Figure 1: the three skills against model size. Open-weight models only, since GPT sizes aren't published.

    .venv.nosync/bin/python scoring/plots/fig1_model_size.py [--size 1000]

Draws two versions: total parameters, and active parameters (those a mixture-of-experts model
uses for each word; the same as total for Gemma).
"""

import argparse
import csv

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import common as c

FAMILIES = ("Gemma 3", "Qwen3.5")


def model_sizes():
    with open(c.HERE / "model_sizes.csv", encoding="utf-8", newline="") as f:
        return {r["model"]: {k: float(r[f"{k}_billions"]) for k in ("total", "active")} for r in csv.DictReader(f)}


def draw(size, which):
    sizes, rows = model_sizes(), []
    fig, axes = c.plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
    for ax, (metric, (title, coverage)) in zip(axes, c.SKILLS.items()):
        base = c.baseline(size, metric)
        ax.axhline(base, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for family in FAMILIES:
            for thinking in ("none", "off", "on"):
                models = [m for m, t in c.settings((family,)) if t == thinking]
                if not models:
                    continue
                shift = {"off": 0.97, "on": 1.03}.get(thinking, 1)  # keeps the intervals apart
                xs = [sizes[m][which] * shift for m in models]
                points = [c.score("to_conlang", size, m, thinking, metric) for m in models]
                color = c.COLOR[family]
                ax.plot(xs, [p[0] for p in points], color=c.blend(color, 0.6), lw=1.4,
                        ls="-" if thinking == "on" else (0, (1, 1)) if thinking == "off" else "-", zorder=2)
                for x, (value, low, high), m in zip(xs, points, models):
                    cover = c.score("to_conlang", size, m, thinking, coverage)[0] if coverage else None
                    tone = c.blend(color, 0.3 + 0.7 * cover if coverage else 1)
                    ax.plot([x, x], [low, high], color=tone, lw=1.2, zorder=3, solid_capstyle="butt")
                    ax.plot(x, value, marker=c.MARKER[family], ms=7, mec=tone, mew=1.6, ls="none", zorder=4,
                            mfc=tone if thinking == "on" else "white")
                    rows.append({"size": size, "metric": metric, "model": m, "thinking": thinking,
                                 "parameters_billions": sizes[m][which], "score": value, "low": low, "high": high,
                                 "coverage": cover if coverage else "", "baseline": base})
        ax.set(title=title, xscale="log", ylim=(-0.05, 1.05))
        ticks = sorted({sizes[m][which] for m in sizes})
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        for tick, label in zip(ticks, ax.set_xticklabels([f"{t:g}" for t in ticks])):
            if which == "total" and tick in (27, 35):  # too close together to center both
                label.set_horizontalalignment("right" if tick == 27 else "left")
        ax.set_xlim(ticks[0] * 0.75, ticks[-1] * 1.35)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(f"{which.capitalize()} parameters (billions, log scale)")
        ax.annotate("baseline", (ticks[-1] * 1.33, base), xytext=(0, -3), textcoords="offset points", ha="right",
                    va="top", fontsize=7.5, color=c.MUTED)
    axes[0].set_ylabel("Score")
    g, q = c.COLOR["Gemma 3"], c.COLOR["Qwen3.5"]
    handles = [Line2D([], [], marker="s", ms=7, mec=g, mfc="white", mew=1.6, color=c.blend(g, 0.6), label="Gemma 3 (no thinking mode)"),
               Line2D([], [], marker="o", ms=7, mec=q, mfc="white", mew=1.6, color=c.blend(q, 0.6), ls=(0, (1, 1)), label="Qwen3.5, thinking off"),
               Line2D([], [], marker="o", ms=7, mec=q, mfc=q, color=c.blend(q, 0.6), label="Qwen3.5, thinking on")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=3)
    fig.suptitle(f"Skill by model size, English to conlang, {size}-word story", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bars: 95% intervals over test sentences. Paler points: the score covers less of the test, because "
                  "fewer roots were right.", fontsize=7.5, color=c.MUTED)
    c.save(fig, f"fig1_model_size_{which}_{size}", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="1000", choices=c.SIZES)
    size = parser.parse_args().size
    for which in ("total", "active"):
        draw(size, which)
