"""
Figure 1: scores against model size. The log-scaled version has a row for each direction, with the same four metrics:
overall score (chrF), roots, word order, and exact word form. The linear version is into the conlang only and
shows grammar (affixes) instead of word form. Open-weight models only, since GPT sizes aren't published.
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
# metric -> (title, coverage column)
PANELS = {
    "log": {"chrf": ("Overall (chrF)", None), **c.WORD_FORM_SKILLS},
    "linear": {"chrf": ("Overall (chrF)", None), **c.SKILLS},
}
ROWS = {"to_conlang": "English to conlang", "to_english": "Conlang to English"}


def model_sizes():
    with open(c.HERE / "model_sizes.csv", encoding="utf-8", newline="") as f:
        return {r["model"]: float(r["total_billions"]) for r in csv.DictReader(f)}


def draw_row(axes, direction, size, scale, sizes, rows):
    for ax, (metric, (title, coverage)) in zip(axes, PANELS[scale].items()):
        is_floor = metric == "chrf"
        base = c.floor(direction, size, metric) if is_floor else c.baseline(size, metric, direction)
        ax.axhline(base, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for family in FAMILIES:
            group = c.without_thinking((family,))
            xs = [sizes[m] for m, _ in group]
            points = [c.score(direction, size, m, t, metric) for m, t in group]
            color = c.COLOR[family]
            ax.plot(xs, [p[0] for p in points], color=c.blend(color, 0.6), lw=1.4, zorder=2)
            for x, (value, low, high), (m, thinking) in zip(xs, points, group):
                cover = c.score(direction, size, m, thinking, coverage)[0] if coverage else None
                tone = c.blend(color, 0.3 + 0.7 * cover if coverage else 1)
                ax.plot([x, x], [low, high], color=tone, lw=1.2, zorder=3, solid_capstyle="butt")
                ax.plot(x, value, marker=c.MARKER[family], ms=7, mec=tone, mfc=tone, ls="none", zorder=4)
                rows.append({"direction": direction, "size": size, "metric": metric, "model": m, "thinking": thinking,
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
        ax.annotate("floor" if is_floor else "baseline", (0.995, base), xycoords=("axes fraction", "data"), xytext=(0, -3), textcoords="offset points", ha="right",
                    va="top", fontsize=7.5, color=c.MUTED)


def draw(size, scale):
    sizes, rows = model_sizes(), []
    directions = ("to_conlang", "to_english") if scale == "log" else ("to_conlang",)
    two = len(directions) == 2
    fig, axes = c.plt.subplots(len(directions), 4, figsize=(13, 6.8 if two else 3.5), constrained_layout=True, squeeze=False)
    for row, direction in zip(axes, directions):
        draw_row(row, direction, size, scale, sizes, rows)
        row[0].set_ylabel("Score")
        if two:
            row[0].annotate(ROWS[direction], (0, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                            fontsize=10.5, color=c.INK)
    handles = [Line2D([], [], marker=c.MARKER[f], ms=7, color=c.COLOR[f], label=f) for f in FAMILIES]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=2)
    title = "Scores by model size" if two else "Overall score and skills by model size, English to conlang"
    fig.suptitle(f"{title}, {size}-word story, no thinking", x=0.01, ha="left", fontsize=11)
    fig.supxlabel(f"Bars: 95% intervals over test sentences. Paler points (order and {'word form' if two else 'grammar'}): the score covers less of the test, because "
                  "fewer roots were right.\nQwen often reasons in its written answer even with thinking off."
, fontsize=7.5, color=c.MUTED)
    c.save(fig, f"fig1_model_size_total{'_linear' if scale == 'linear' else ''}_{size}", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="1000", choices=c.SIZES)
    size = parser.parse_args().size
    for scale in ("log", "linear"):
        draw(size, scale)
