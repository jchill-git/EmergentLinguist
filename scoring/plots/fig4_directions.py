"""
Figure 4: chrF into English against chrF into the conlang, one point per model and thinking mode.

    .venv.nosync/bin/python scoring/plots/fig4_directions.py [--size 1000]
"""

import argparse

from matplotlib.lines import Line2D

import common as c

# Where each name goes, in points from its marker: the thinking-on one, or the only one.
LABEL_OFFSETS = {"gpt-5.4": (-9, 5, "right"), "gpt-5.4-mini": (-9, 6, "right"), "gpt-5.4-nano": (9, 3, "left"),
                 "qwen3.5-397b-a17b": (-9, 5, "right"), "qwen3.5-122b-a10b": (-9, 6, "right"),
                 "qwen3.5-35b-a3b": (-62, 42, "right"), "gemma-3-27b-it": (-9, -4, "right"),
                 "gemma-3-12b-it": (-9, 4, "right")}


def draw(size):
    rows, points = [], {}
    fig, ax = c.plt.subplots(figsize=(6, 5.6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, zorder=1)
    floors = [c.floor(d, size, "chrf") for d in ("to_conlang", "to_english")]
    ax.plot(*floors, marker="x", color=c.MUTED, ms=6, mew=1.5, ls="none")
    ax.annotate("floor", floors, xytext=(7, -3), textcoords="offset points", fontsize=7.5, color=c.MUTED)
    for m, thinking in c.settings():
        x, y = (c.score(d, size, m, thinking, "chrf") for d in ("to_conlang", "to_english"))
        points[m, thinking] = x[0], y[0]
        family = c.MODELS[m][1]
        color = c.COLOR[family]
        ax.plot([x[1], x[2]], [y[0]] * 2, color=c.blend(color, 0.3), lw=1, zorder=2)
        ax.plot([x[0]] * 2, [y[1], y[2]], color=c.blend(color, 0.3), lw=1, zorder=2)
        ax.plot(x[0], y[0], marker=c.MARKER[family], ms=7.5, mec=color, mew=1.6, ls="none", zorder=4,
                mfc=color if thinking == "on" else "white")
        rows.append({"size": size, "model": m, "thinking": thinking, "to_conlang": x[0], "to_conlang_low": x[1],
                     "to_conlang_high": x[2], "to_english": y[0], "to_english_low": y[1], "to_english_high": y[2]})
    for m in c.MODELS:
        if (m, "on") in points:
            (x0, y0), (x1, y1) = points[m, "off"], points[m, "on"]
            ax.plot([x0, x1], [y0, y1], color=c.blend(c.COLOR[c.MODELS[m][1]], 0.6), lw=1.4, zorder=3)
        dx, dy, ha = LABEL_OFFSETS.get(m, (8, -10, "left"))
        ax.annotate(c.MODELS[m][0], points.get((m, "on")) or points[m, "none"], xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=8, zorder=5,
                    arrowprops={"arrowstyle": "-", "color": c.MUTED, "lw": 0.7, "shrinkB": 5} if abs(dx) > 20 else None)
    ax.set(xlim=(0.1, 0.9), ylim=(0.1, 0.9), xlabel="chrF, English to conlang", ylabel="chrF, conlang to English", aspect="equal")
    handles = [Line2D([], [], marker=c.MARKER[f], ms=7, color=c.COLOR[f], ls="none", label=f) for f in c.FAMILIES]
    handles += [Line2D([], [], marker="o", ms=7, mec=c.MUTED, mfc=c.MUTED, ls="none", label="Thinking on"),
                Line2D([], [], marker="o", ms=7, mec=c.MUTED, mfc="white", mew=1.6, ls="none", label="Off, or no thinking mode")]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    fig.suptitle(f"Both directions, {size}-word story", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bars: 95% intervals over test sentences. A line joins one model's two modes. English and conlang chrF are not\n"
                  "on quite the same scale, so compare points with each other more than with the diagonal.", fontsize=7.5, color=c.MUTED)
    c.save(fig, f"fig4_directions_{size}", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="1000", choices=c.SIZES)
    draw(parser.parse_args().size)
