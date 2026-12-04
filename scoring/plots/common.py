"""
Shared by the figure scripts: the data, the bootstrap, and the look.

Data: scoring/output/answers.csv (run score.py first). Only the settings with five runs are used:
temperature 1, or GPT-5.4's default. GPT-4.1 is left out of every figure.

95% intervals: the test sentences are resampled with replacement (10,000 times, same samples for
every model), keeping each sentence's five runs together. They show how much a score depends on
which sentences were tested, not on which runs came up.
"""

import csv
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
FIGURES = OUTPUT / "figures"
sys.path.insert(0, str(HERE.parent))

TEMPERATURES = {"1", "default"}
LEFT_OUT = {"gpt-4.1"}
SIZES = ("250", "500", "1000")
DRAWS, SEED = 10_000, 0

# model -> (name, family, rank in the family from smallest to largest)
MODELS = {
    "gemma-3-4b-it": ("Gemma 3 4B", "Gemma 3", 0), "gemma-3-12b-it": ("Gemma 3 12B", "Gemma 3", 1),
    "gemma-3-27b-it": ("Gemma 3 27B", "Gemma 3", 2),
    "qwen3.5-35b-a3b": ("Qwen3.5 35B", "Qwen3.5", 0), "qwen3.5-122b-a10b": ("Qwen3.5 122B", "Qwen3.5", 1),
    "qwen3.5-397b-a17b": ("Qwen3.5 397B", "Qwen3.5", 2),
    "gpt-5.4-nano": ("GPT-5.4 nano", "GPT-5.4", 0), "gpt-5.4-mini": ("GPT-5.4 mini", "GPT-5.4", 1),
    "gpt-5.4": ("GPT-5.4", "GPT-5.4", 2),
}
FAMILIES = ("Gemma 3", "Qwen3.5", "GPT-5.4")
COLOR = {"Gemma 3": "#257de0", "Qwen3.5": "#f47230", "GPT-5.4": "#00b894"}
MARKER = {"Gemma 3": "s", "Qwen3.5": "o", "GPT-5.4": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

# The three skills: column -> (title, coverage column)
SKILLS = {"root_f1": ("Roots (F1)", None), "word_order_tau": ("Word order (Kendall's tau)", "word_order_coverage"),
          "affix_on_right_roots": ("Grammar (affix F1 on right roots)", "affix_coverage")}

# The same, with exact word form (scored in both directions) instead of grammar
WORD_FORM_SKILLS = {"root_f1": SKILLS["root_f1"], "word_order_tau": SKILLS["word_order_tau"],
                    "form_on_right_roots": ("Exact word form (on right roots)", "form_coverage")}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": "#bbbbbb",
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

@cache
def load():
    """{(direction, size, model, thinking): {column: array of sentences x runs}}"""
    with open(OUTPUT / "answers.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["temperature"] in TEMPERATURES and r["model"] not in LEFT_OUT]
    groups = defaultdict(list)
    for r in rows:
        groups[r["direction"], r["size"], r["model"], r["thinking"]].append(r)
    data = {}
    for key, group in groups.items():
        sentences = sorted({int(r["sentence"]) for r in group})
        seeds = sorted({r["seed"] for r in group})
        assert len(group) == len(sentences) * len(seeds) and len(seeds) == 5, key
        group.sort(key=lambda r: (int(r["sentence"]), r["seed"]))
        data[key] = {c: np.array([float(r[c]) for r in group]).reshape(len(sentences), len(seeds))
                     for c in group[0] if c not in {"direction", "size", "model", "thinking", "temperature", "seed",
                                                    "sentence", "source", "answer", "key"} and group[0][c] != ""}
    return data


@cache
def weights(n):
    """How often each of n sentences is drawn, in each bootstrap sample."""
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)


def _values(columns, metric, w):
    """The metric for each row of weights w (samples x sentences)."""
    def total(c):
        return w @ columns[c].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if metric == "word_order_tau":
            return 2 * total("order_same") / total("order_pairs") - 1
        if metric == "word_order_coverage":
            return total("order_pairs") / total("order_pairs_key")
        if metric == "form_on_right_roots":
            return total("form_right") / total("form_words")
        if metric == "form_coverage":
            return total("form_words") / total("form_words_key")
        if metric == "affix_on_right_roots":
            return 2 * total("affix_shared") / (total("affix_given") + total("affix_key"))
        if metric == "affix_coverage":
            return total("affix_words") / total("affix_words_key")
        return total(metric) / (w.sum(axis=1) * columns[metric].shape[1])


def score(direction, size, model, thinking, metric):
    """(score, low, high)"""
    columns = load()[direction, size, model, thinking]
    n = len(next(iter(columns.values())))
    low, high = np.nanpercentile(_values(columns, metric, weights(n)), [2.5, 97.5])
    return float(_values(columns, metric, np.ones((1, n)))[0]), float(low), float(high)


def difference(direction, size, model, a, b, metric):
    """(score with thinking b - score with thinking a, low, high), on the same resampled sentences."""
    x, y = load()[direction, size, model, a], load()[direction, size, model, b]
    n = len(next(iter(x.values())))
    low, high = np.nanpercentile(_values(y, metric, weights(n)) - _values(x, metric, weights(n)), [2.5, 97.5])
    one = np.ones((1, n))
    return float((_values(y, metric, one) - _values(x, metric, one))[0]), float(low), float(high)


def settings(families=FAMILIES):
    """[(model, thinking)] in family order; thinking is 'none' for models that can't think."""
    present = {(m, t) for _, _, m, t in load()}
    return [(m, t) for m in MODELS if MODELS[m][1] in families for t in ("none", "off", "on") if (m, t) in present]


def without_thinking(families=FAMILIES):
    """[(model, thinking)]: thinking off, or no thinking mode."""
    return [(m, t) for m, t in settings(families) if t != "on"]


@cache
def summary():
    with open(OUTPUT / "summary.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def baseline(size, metric, direction="to_conlang"):
    """The skill's baseline, from summary.csv."""
    return float(next(r for r in summary() if r["direction"] == direction and r["size"] == size)[f"{metric}_baseline"])


def floor(direction, size, metric):
    with open(OUTPUT / "floors.csv", encoding="utf-8", newline="") as f:
        return float(next(r for r in csv.DictReader(f) if (r["direction"], r["size"]) == (direction, size))[metric])


def check_against_summary():
    """Every score drawn here is the one in summary.csv."""
    for r in summary():
        key = (r["direction"], r["size"], r["model"], r["thinking"])
        if r["temperature"] not in TEMPERATURES or key not in load():
            continue
        metrics = ["chrf", "root_f1", "word_order_tau", "word_order_coverage", "form_on_right_roots", "form_coverage"]
        metrics += ["affix_on_right_roots", "affix_coverage"] if r["direction"] == "to_conlang" else []
        for m in metrics:
            mine = score(*key, m)[0]
            assert abs(mine - float(r[m])) < 2e-4, (key, m, mine, r[m])


# --------------------------------------------------------------------------
# Look
# --------------------------------------------------------------------------

def blend(color, share):
    """The color mixed with white: share 1 is the full color, 0 white."""
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def darker(color, share):
    return tuple(c * share for c in to_rgb(color))


def shade(model):
    """A model's color: its family's hue, darker for a larger model."""
    _, family, rank = MODELS[model]
    return (blend(COLOR[family], 0.6), COLOR[family], darker(COLOR[family], 0.55))[rank]


def save(fig, name, rows):
    """PNG, PDF, and the numbers drawn as CSV."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    with open(FIGURES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    plt.close(fig)
    print(f"wrote {name}.png, .pdf, .csv")
