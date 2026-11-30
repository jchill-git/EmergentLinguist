"""
Figure 3: the three skills for each story size. One row per skill, one column per model family.

    .venv.nosync/bin/python scoring/plots/fig3_story_size.py

Each size is a different story with different test sentences, so a change from one size to the next
is not only the effect of seeing more text.
"""

from matplotlib.lines import Line2D

import common as c


def draw():
    rows = []
    fig, axes = c.plt.subplots(3, 3, figsize=(9.5, 8), sharex=True, sharey="row", constrained_layout=True)
    for i, (metric, (title, coverage)) in enumerate(c.SKILLS.items()):
        for j, family in enumerate(c.FAMILIES):
            ax = axes[i, j]
            for x, s in enumerate(c.SIZES):  # not joined up: each story has its own baseline
                ax.plot([x - 0.25, x + 0.25], [c.baseline(s, metric)] * 2, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            group = c.settings((family,))
            for k, (m, thinking) in enumerate(group):
                shift = (k - (len(group) - 1) / 2) * 0.06  # keeps the intervals apart
                xs = [x + shift for x in range(3)]
                points = [c.score("to_conlang", s, m, thinking, metric) for s in c.SIZES]
                color = c.shade(m)
                ax.plot(xs, [p[0] for p in points], color=color, lw=1.4, ls="-" if thinking != "off" else (0, (1, 1)), zorder=3)
                for x, (value, low, high), s in zip(xs, points, c.SIZES):
                    ax.plot([x, x], [low, high], color=c.blend(color, 0.45), lw=1, zorder=2)
                    ax.plot(x, value, marker=c.MARKER[family], ms=5.5, mec=color, mew=1.4, zorder=4,
                            mfc=color if thinking == "on" else "white")
                    rows.append({"size": s, "metric": metric, "model": m, "thinking": thinking, "score": value,
                                 "low": low, "high": high, "coverage": c.score("to_conlang", s, m, thinking, coverage)[0]
                                 if coverage else "", "baseline": c.baseline(s, metric)})
            ax.set_xticks(range(3), c.SIZES)
            ax.set_xlim(-0.35, 2.35)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel(title)
            if i == 0:
                ax.set_title(family, pad=22)
                handles = [Line2D([], [], marker=c.MARKER[family], ms=5.5, color=c.shade(m), mec=c.shade(m), mew=1.4, mfc="white"
                                  if family == "Gemma 3" else c.shade(m), label=c.MODELS[m][0].split()[-1] if " " in c.MODELS[m][0] else "full")
                           for m in dict.fromkeys(m for m, _ in group)]
                ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.03, 0.98), ncols=3, fontsize=7.5,
                          handlelength=1.8, columnspacing=1, borderpad=0.2)
            if i == 2:
                ax.set_xlabel("Story size (words)")
        axes[i, 0].set_ylim((-0.05, 1.05) if metric == "root_f1" else (0, 1.05) if metric == "word_order_tau" else (0.3, 1.0))
    handles = [Line2D([], [], marker="o", ms=5.5, mec=c.MUTED, mfc=c.MUTED, color=c.MUTED, label="Thinking on"),
               Line2D([], [], marker="o", ms=5.5, mec=c.MUTED, mfc="white", mew=1.4, color=c.MUTED, ls=(0, (1, 1)), label="Thinking off"),
               Line2D([], [], marker="s", ms=5.5, mec=c.MUTED, mfc="white", mew=1.4, color=c.MUTED, label="No thinking mode"),
               Line2D([], [], color=c.MUTED, lw=1, ls=(0, (4, 3)), label="Baseline")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=4)
    fig.suptitle("Skill by story size, English to conlang", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bars: 95% intervals over test sentences (15, 30 and 60 sentences). Each size is a different story "
                  "with different test sentences.", fontsize=7.5, color=c.MUTED)
    c.save(fig, "fig3_story_size", rows)


if __name__ == "__main__":
    draw()
