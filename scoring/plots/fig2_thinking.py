"""
Figure 2: roots, word order and exact word form with thinking off and on, for the six models that have both.
One row for each direction.

    .venv.nosync/bin/python scoring/plots/fig2_thinking.py [--size 1000]
"""

import argparse

from matplotlib.lines import Line2D

import common as c


ROWS = {"to_conlang": "English to conlang", "to_english": "Conlang to English"}


def draw(size):
    models = [m for m, t in c.settings(("GPT-5.4", "Qwen3.5")) if t == "on"]
    models.sort(key=lambda m: (("GPT-5.4", "Qwen3.5").index(c.MODELS[m][1]), -c.MODELS[m][2]))
    y = {m: -i - 0.5 * (c.MODELS[m][1] == "Qwen3.5") for i, m in enumerate(models)}
    rows = []
    fig, axes = c.plt.subplots(2, 3, figsize=(10, 6.8), sharey=True, constrained_layout=True)
    for row, (direction, row_title) in zip(axes, ROWS.items()):
        row[0].annotate(row_title, (0, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                        fontsize=10.5, color=c.INK)
        for ax, (metric, (title, coverage)) in zip(row, c.WORD_FORM_SKILLS.items()):
            base = c.baseline(size, metric, direction)
            ax.axvline(base, color=c.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            for m in models:
                off, on = (c.score(direction, size, m, t, metric) for t in ("off", "on"))
                change, low, high = c.difference(direction, size, m, "off", "on", metric)
                clear = low > 0 or high < 0
                color = c.COLOR[c.MODELS[m][1]]
                ax.plot([off[0], on[0]], [y[m]] * 2, color=c.blend(color, 0.5), lw=2.2, zorder=2)
                ax.plot(off[0], y[m], marker="o", ms=7, mec=color, mfc="white", mew=1.6, zorder=3)
                ax.plot(on[0], y[m], marker="o", ms=7, mec=color, mfc=color, mew=1.6, zorder=4)
                ax.text(1.10, y[m], f"{change:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00").replace("-", "\u2212"), va="center", ha="right", fontsize=8.5,
                        color=c.INK if clear else "#8a8a8a", fontweight="bold" if clear else "normal")
                rows.append({"direction": direction, "size": size, "metric": metric, "model": m, "off": off[0], "off_low": off[1], "off_high": off[2],
                             "on": on[0], "on_low": on[1], "on_high": on[2], "change": change, "change_low": low,
                             "change_high": high, **{f"coverage_{t}": c.score(direction, size, m, t, coverage)[0]
                                                     if coverage else "" for t in ("off", "on")}, "baseline": base})
            ax.set(title=title, xlim=(0, 1.12), ylim=(min(y.values()) - 0.6, 0.9), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.text(1.10, 0.6, "change", ha="right", va="center", fontsize=7.5, color=c.MUTED)
            left = base > 0.7  # no room on the right, next to "change"
            ax.text(base + (-0.015 if left else 0.015), 0.6, "baseline", ha="right" if left else "left", va="center", fontsize=7.5, color=c.MUTED)
            ax.set_yticks(list(y.values()), [c.MODELS[m][0] for m in models])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlabel("Score")
    handles = [Line2D([], [], marker="o", ms=7, mec=c.MUTED, mfc="white", mew=1.6, ls="none", label="Thinking off"),
               Line2D([], [], marker="o", ms=7, mec=c.MUTED, mfc=c.MUTED, ls="none", label="Thinking on")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.01), ncols=2)
    fig.suptitle(f"Thinking off and on, {size}-word story", x=0.01, ha="left", fontsize=11)
    fig.supxlabel("Bold change: its 95% interval (over test sentences) leaves out 0. Qwen often reasons in its written "
                  "answer even with thinking off.", fontsize=7.5, color=c.MUTED)
    c.save(fig, f"fig2_thinking_{size}", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="1000", choices=c.SIZES)
    draw(parser.parse_args().size)
