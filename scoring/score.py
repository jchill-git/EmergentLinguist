"""
Score every reply in results/ with all the metrics.

    .venv.nosync/bin/python scoring/score.py

Reads results/<direction>/<size>/*.json and the tests in llm_tests/; changes neither, and makes no
API calls. Writes to scoring/output/:
    answers.csv   every answer with its scores, next to the source and the key
    scores.csv    one row per call: the mean of each metric over its sentences
    summary.csv   one row per setting: mean, lowest and highest call for each metric
    floors.csv    the score for answering every sentence with another sentence's correct answer
    review.csv    100 answers to check by hand, next to the part of the reply they came from
See README.md for how answers are found and what the metrics mean.
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import metrics
from baselines import baselines
from extract import extract
from test_sets import load_test

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUTPUT = HERE / "output"
ALL_METRICS = tuple(dict.fromkeys(metrics.CONLANG_METRICS + metrics.ENGLISH_METRICS))
BASELINED = ("root_f1", "word_order_tau", "affix_on_right_roots")
SETTING = ("direction", "size", "model", "thinking", "temperature")
REVIEW_SIZE, REVIEW_SEED = 100, 0


def setting_order(row):
    return row["direction"], int(row["size"]), row["model"], row["thinking"], str(row["temperature"])


def average(values):
    """Mean of the values that aren't blank, or None."""
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def write(name, rows):
    with open(OUTPUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else "" if v is None else v for k, v in row.items()})


def read_calls():
    """[(record, test, answers, number of lists, blocks)] for every reply."""
    calls = []
    for path in sorted(RESULTS.glob("to_*/*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        test = load_test(record["direction"], record["size"])
        calls.append((path, record, test, *extract(record["reply"] or "", test)))
    if not calls:
        raise SystemExit("no replies found in results/")
    return calls


def score_calls(calls):
    call_rows, answer_rows, review_pool = [], [], []
    for path, record, test, answers, n_lists, blocks in calls:
        usage = record.get("usage") or {}
        common = {"direction": record["direction"], "size": record["size"], "model": record["model"].split("/")[1],
                  "thinking": record.get("thinking") or "none", "temperature": record["temperature"],
                  "seed": record["seed"]}
        rows = []
        for k, answer in answers.items():
            scores = metrics.score_answer(answer, test["key"][k - 1], test["target"])
            if test["target"] == "conlang":
                scores |= metrics.counts(answer, test["key"][k - 1])
            rows.append({**common, "sentence": k, "source": test["sources"][k - 1], "answer": answer,
                         "key": test["key"][k - 1], **{m: scores.get(m) for m in ALL_METRICS + metrics.COUNTS}})
            review_pool.append({**common, "sentence": k, "lists_in_reply": n_lists, "source": test["sources"][k - 1],
                                "answer": answer, "part_of_reply": blocks.get(k, "")[:1500]})
        answer_rows += rows
        call_rows.append({
            **common, "pilot": bool(record.get("pilot")), "sentences": len(rows),
            "missing": sum(not r["answer"] for r in rows),
            **{m: average(r[m] for r in rows) for m in ALL_METRICS}, **pooled(rows),
            "lists_in_reply": n_lists, "finish_reason": record["finish_reason"],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": record["cost_usd"], "file": str(path.relative_to(HERE.parent))})
    return call_rows, answer_rows, review_pool


def pooled(answer_rows):
    """The pooled metrics over some rows of answers.csv; blank into English."""
    if answer_rows[0]["direction"] != "to_conlang":
        return dict.fromkeys(metrics.POOLED_METRICS)
    return metrics.pool(answer_rows)


def summarize(call_rows, answer_rows, baseline):
    """baseline: {size: {metric: score}}. The pooled metrics are pooled over all the runs of a setting."""
    groups, answers = defaultdict(list), defaultdict(list)
    for row in answer_rows:
        answers[tuple(row[c] for c in SETTING)].append(row)
    for row in call_rows:
        groups[tuple(row[c] for c in SETTING)].append(row)
    out = []
    for key, rows in groups.items():
        summary = {**dict(zip(SETTING, key)), "runs": len(rows),
                   "missing_rate": sum(r["missing"] for r in rows) / sum(r["sentences"] for r in rows),
                   "hit_token_cap": sum(r["finish_reason"] == "length" for r in rows)}
        overall = pooled(answers[key])
        for m in ALL_METRICS + metrics.POOLED_METRICS:
            values = [r[m] for r in rows if r[m] is not None]
            summary[m] = overall[m] if m in overall else mean(values) if values else None
            summary[f"{m}_min"], summary[f"{m}_max"] = (min(values), max(values)) if values else (None, None)
            if m in BASELINED:
                summary[f"{m}_baseline"] = baseline[summary["size"]][m] if summary["direction"] == "to_conlang" else None
        summary["cost_usd"] = sum(r["cost_usd"] or 0 for r in rows)
        out.append(summary)
    return sorted(out, key=setting_order)


def floors(tests):
    """Every sentence answered with another sentence's key, averaged over all the other sentences."""
    out = []
    for test in tests:
        keys = test["key"]
        pairs = [metrics.score_answer(other, keys[i], test["target"])
                 for i in range(len(keys)) for j, other in enumerate(keys) if i != j]
        out.append({"direction": test["direction"], "size": test["size"],
                    **{m: average(p.get(m) for p in pairs) for m in ALL_METRICS}})
    return sorted(out, key=lambda r: (r["direction"], int(r["size"])))


def review_sample(pool):
    """Two thirds from the hardest replies to read (Gemma 4B, Qwen thinking off), the rest from all others."""
    rng = random.Random(REVIEW_SEED)
    hard = [r for r in pool if r["model"] == "gemma-3-4b-it" or (r["model"].startswith("qwen") and r["thinking"] == "off")]
    hard_ids = {id(r) for r in hard}
    easy = [r for r in pool if id(r) not in hard_ids]
    n_hard = REVIEW_SIZE * 2 // 3
    return rng.sample(hard, n_hard) + rng.sample(easy, REVIEW_SIZE - n_hard)


def print_summary(summary, floor_rows, baseline):
    skills = ("root_f1", "word_order_tau", "word_order_coverage", "affix_on_right_roots", "affix_coverage")
    titles = {"word_error_rate": "wer", "word_order_tau": "order tau", "word_order_coverage": "(covers)",
              "affix_on_right_roots": "affixes", "affix_coverage": "(covers)", "root_f1": "roots"}
    tables = (("to_conlang: the three skills", "to_conlang", skills), ("to_conlang: all other metrics", "to_conlang",
              tuple(m for m in metrics.CONLANG_METRICS if m not in skills)), ("to_english", "to_english", metrics.ENGLISH_METRICS))
    for title, direction, names in tables:
        print(f"\n{title}\n{'size':>5} {'model':18} {'think':5} {'temp':>7} {'runs':>4} {'miss':>6}  "
              + " ".join(f"{titles.get(n, n):>10}" for n in names))

        def line(size, model, row, think="", temp="", runs="", miss=""):
            cells = " ".join(f"{'':>10}" if row.get(m) is None else f"{row[m]:>10.3f}" for m in names)
            print(f"{size:>5} {model:18} {think:5} {temp:>7} {runs:>4} {miss:>6}  {cells}")

        for floor in (f for f in floor_rows if f["direction"] == direction):
            size = floor["size"]
            if names is skills:
                line(size, "(baseline)", baseline[size])
            else:
                line(size, "(floor)", floor)
            for s in summary:
                if (s["direction"], s["size"]) == (direction, size):
                    line(size, s["model"], s, s["thinking"], s["temperature"], s["runs"], f"{s['missing_rate']:.1%}")


def main():
    OUTPUT.mkdir(exist_ok=True)
    calls = read_calls()
    tests = list({(t["direction"], t["size"]): t for _, _, t, *_ in calls}.values())

    # Embed all the English at once, which is much faster than sentence by sentence.
    english = [a for _, _, t, answers, *_ in calls if t["target"] == "english" for a in answers.values() if a]
    english += [r for t in tests if t["target"] == "english" for r in t["key"]]
    if english:
        metrics.prepare_meaning(english)

    call_rows, answer_rows, pool = score_calls(calls)
    floor_rows = floors(tests)
    baseline = {t["size"]: baselines(t, next(f for f in floor_rows if (f["direction"], f["size"]) == ("to_conlang", t["size"])))
                for t in tests if t["target"] == "conlang"}
    summary = summarize(call_rows, answer_rows, baseline)
    write("scores.csv", sorted(call_rows, key=lambda r: (*setting_order(r), r["seed"])))
    write("answers.csv", sorted(answer_rows, key=lambda r: (*setting_order(r), r["seed"], r["sentence"])))
    write("summary.csv", summary)
    write("floors.csv", floor_rows)
    write("review.csv", review_sample(pool))
    print_summary(summary, floor_rows, baseline)
    print(f"\n{len(call_rows)} calls, {len(answer_rows)} answers, {sum(r['missing'] for r in call_rows)} missing")
    print("wrote scoring/output/: answers.csv, scores.csv, summary.csv, floors.csv, review.csv")


if __name__ == "__main__":
    main()
