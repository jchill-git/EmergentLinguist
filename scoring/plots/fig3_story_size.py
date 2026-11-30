"""
Figure 3: overall score (chrF) for each story size. One row per direction, one column per model family.
Thinking off, or no thinking mode (Gemma).

    .venv.nosync/bin/python scoring/plots/fig3_story_size.py

Each size is a different story with different test sentences, so a change from one size to the next
is not only the effect of seeing more text.
"""

from matplotlib.lines import Line2D

import common as c

DIRECTIONS = {"to_conlang": "chrF, English to conlang", "to_english": "chrF, conlang to English"}


def draw():
    rows = []
    fig, axes = c.plt.subplots(2, 3, figsize=(9.5, 5.8), sharex=True, sharey=True, constrained_layout=True)
    for i, (direction, title) in enumerate(DIRECTIONS.items()):
        floors = [c.floor(direction, s, "chrf") for s in c.SIZES]
        for j, family in enumerate(c.FAMILIES):
            ax = axes[i, j]
            for x, value in enumerate(floors):  # not joined up: each story has its own floor
                ax.plot([x - 0.25, x + 0.25], [value] * 2, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            group = c.without_thinking((family,))
            for k, (m, thinking) in enumerate(group):
                shift = (k - (len(group) - 1) / 2) * 0.06  # keeps the intervals apart
                xs = [x + shift for x in range(3)]
                points = [c.score(direction, s, m, thinking, "chrf") for s in c.SIZES]
                color = c.shade(m)
                ax.plot(xs, [p[0] for p in points], color=color, lw=1.4, zorder=3)
                for x, (value, low, high), s, floor in zip(xs, points, c.SIZES, floors):
                    ax.plot([x, x], [low, high], color=c.blend(color, 0.45), lw=1, zorder=2)
                    ax.plot(x, value, marker=c.MARKER[family], ms=5.5, mec=color, mfc=color, zorder=4)
                    rows.append({"direction": direction, "size": s, "model": m, "thinking": thinking, "chrf": value,
                                 "low": low, "high": high, "floor": floor})
            ax.set_xticks(range(3), c.SIZES)
            ax.set_xlim(-0.35, 2.35)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel(title)
            if i == 0:
                ax.set_title(family, pad=22)
                handles = [Line2D([], [], marker=c.MARKER[family], ms=5.5, color=c.shade(m), 
                                  label=c.MODELS[m][0].split()[-1] if " " in c.MODELS[m][0] else "full")
                           for m in dict.fromkeys(m for m, _ in group)]
                ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.03, 0.98), ncols=3, fontsize=7.5,
                          handlelength=1.8, columnspacing=1, borderpad=0.2)
            else:
                ax.set_xlabel("Story size (words)")
    axes[0, 0].set_ylim(0, 1)
    handles = [Line2D([], [], color=c.MUTED, lw=1, ls=(0, (4, 3)), label="Floor")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=1)
    fig.suptitle("Overall score (chrF) by story size, no thinking", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bars: 95% intervals over test sentences (15, 30 and 60 sentences). Each size is a different story "
                  "with different test sentences.\nFloor: every sentence answered with another sentence's correct answer. "
                  "The two directions are not on quite the same scale. Qwen often reasons in its written answer even with thinking off.", fontsize=7.5, color=c.MUTED)
    c.save(fig, "fig3_story_size", rows)


if __name__ == "__main__":
    draw()
