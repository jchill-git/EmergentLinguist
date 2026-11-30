"""
Score the replies saved by run_llm_tests.py with Jaccard word overlap.

    python score_llm_tests.py

For each reply, finds the model's translation of every test sentence and compares
it with llm_tests/<size>_llm_test_<direction>_answer_key.txt. Writes:
    results/scores.csv    one row per call: Jaccard, settings, tokens, cost
    results/answers.csv   every extracted answer next to the key, to check by hand
and prints the mean and range over trials for each direction, test size, model and
temperature.

Jaccard overlap, per sentence: the distinct words the answer and the key share,
divided by the distinct words in either (lowercase, punctuation ignored). 1 means
the same words, 0 none in common; a call's score is the mean over its sentences.
Word order is ignored, so a correct rewording ("The farmer found the house" for
"The house was found by the farmer") still scores well. Into the conlang, a word
only counts if it is spelled exactly right, affixes included ("kel" is not
"xeakelmiph"). Common words give some overlap for free, so each test also shows
a floor: the score for answering every sentence with the most common word of the
target language in its story ("the" for English).

Finding the answers: models lay out their replies in different ways ("3. <answer>",
"3. <source> - <answer>", a numbered heading followed by word notes and
"Translation: ...", or a "Final Translations" list at the end). The model's first
stated translation for each sentence is used; a repeat of the source sentence and
alternative wordings ("Or more naturally: ...") are skipped. An answer that can't
be found scores 0 and is listed as missing.
"""

import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE / "llm_tests"  # stories, sentences, prompts and answer keys
RESULTS = HERE / "results"
ENGLISH_DICTIONARY = Path("/usr/share/dict/words")  # ships with macOS; optional elsewhere
DIRECTIONS = {"to_english": ("conlang", "english"), "to_conlang": ("english", "conlang")}  # (from, into)


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def jaccard(answer, key):
    a, b = set(words(answer)), set(words(key))
    return 1.0 if not a and not b else len(a & b) / len(a | b)


# --------------------------------------------------------------------------
# The test: answer key, source sentences, and each language's words
# --------------------------------------------------------------------------

def numbered_lines(text):
    return [re.sub(r"^\d+\.\s*", "", l).strip() for l in text.splitlines() if l.strip()]


def load_test(direction, size):
    source, target = DIRECTIONS[direction]
    prompt = (TESTS / f"{size}_llm_test_{direction}_prompt.txt").read_text(encoding="utf-8")
    key = numbered_lines((TESTS / f"{size}_llm_test_{direction}_answer_key.txt").read_text(encoding="utf-8"))
    story, tests = re.split(r"=== Sentences to translate into .*? ===", prompt)
    sources = numbered_lines(tests)
    assert len(sources) == len(key), f"{direction} {size}: prompt and answer key differ in length"

    english_text = " ".join(l for l in story.splitlines() if l.startswith("English: "))
    invented_text = " ".join(l for l in story.splitlines() if l.startswith("Invented: "))
    english_story = [w for w in words(english_text) if w != "english"]
    invented_story = [w for w in words(invented_text) if w != "invented"]
    english, invented = set(english_story), set(invented_story)
    if ENGLISH_DICTIONARY.exists():
        english |= {w.strip().lower() for w in ENGLISH_DICTIONARY.read_text().splitlines()}
    conlang_only = invented - english  # names and "it" are in both
    # Words that show a candidate is still in the source language, not a translation.
    source_words = conlang_only | set(words(tests)) - english if source == "conlang" else english - invented
    target_story = english_story if target == "english" else invented_story
    floor_word = Counter(target_story).most_common(1)[0][0]
    return {"key": key, "sources": sources, "source_words": source_words, "floor_word": floor_word}


# --------------------------------------------------------------------------
# Finding each translation in a reply
# --------------------------------------------------------------------------

# Answer labels: "Translation:", "English:", "Invented:" ... at the start of a line, or
# "... translates to:" / "... the translation is:" anywhere in it.
LABEL = re.compile(r"(^\s*[-•\d.)\s]*(best\s+translation|final\s+translation|translation(\s+of\s+sentence\s+#?\d+)?"
                   r"|english|invented|conlang)|translates\s+to|translation\s+is)\s*:", re.I)
ALTERNATIVE = re.compile(r"\s+/\s+|(?i:[.,;]?\s+(?:alternatively|or more naturally|more naturally|or simply|or more simply)\b)")
QUOTED = re.compile(r"[\"“`]([^\"”`]+)[\"”`]")  # "...", “...” or `...`
ARROW = re.compile(r"-->|->|→|=>")
PARENS = re.compile(r"\(([^()]+)\)")
EMPHASIS = re.compile(r"(?<![*_])[*_]{1,2}([^*_]+)[*_]{1,2}(?![*_])")  # *...* or **...**
# Word notes such as "* **tismo:** river" or "- adosik = brother" (a bullet is followed by a space,
# which tells it apart from a bold label such as "**Invented:** ...").
GLOSS = re.compile(r"^\s*[*\-•]\s+[*_`]*[^\s:*_`]+[*_`]*\s*[:=]")
NUMBERED = re.compile(r"^\s*[#*>\s]*(\d{1,3})[.)]")


def plain(text):
    return re.sub(r"[*_`#>]", "", text).strip()


def unbold(text):
    """Remove bold/italic/heading marks but keep quotes and `backticks`."""
    return re.sub(r"[*_#>]", "", text)


def without_source(line, source, source_words=frozenset()):
    """'<source sentence> - <answer>' -> '<answer>', when the left side is mostly the source
    sentence, or mostly words of the source language (the model quoted another sentence)."""
    for sep in (" - ", " – ", " — ", "→", "->", ": "):
        if sep in line:
            left, right = line.split(sep, 1)
            left_words = set(words(left))
            if left_words and (len(left_words & set(words(source))) >= 0.5 * len(left_words)
                               or len(left_words & source_words) >= 0.6 * len(left_words)):
                return right
    return line


def tidy(text):
    text = re.sub(r"^\s*\d{1,3}[.)]\s*", "", plain(text))  # "1. The father ..." under a label
    for marker in ("translates to", "->", "→"):
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    text = ALTERNATIVE.split(text, maxsplit=1)[0]
    return re.sub(r"\(.*?\)", "", text).strip().lstrip("-–—•").strip().strip("\"“”'‘’:").strip()


def numbered_runs(lines, n_sentences):
    """Every run of numbered lines 1, 2, 3 ... in the reply, as {number: line index}.
    A reply can have more than one (a numbered rules list as well as the translations)."""
    runs = []
    for first, line in enumerate(lines):
        m = NUMBERED.match(line)
        if not (m and int(m.group(1)) == 1):
            continue
        starts, want = {}, 1
        for i in range(first, len(lines)):
            m = NUMBERED.match(lines[i])
            if m and int(m.group(1)) == want:
                starts[want] = i
                want += 1
                if want > n_sentences:
                    break
        runs.append(starts)
    return runs


def candidates(block, source, source_words):
    """Possible answers in one sentence's block, best first. Quotes are read before
    formatting is removed, since some models put the answer in `backticks`."""
    out = []
    # 1. answer labels ("Translation:", "English:", "Invented:" ...); the last one is the final answer
    labels = [i for i, l in enumerate(block) if LABEL.search(plain(l))]
    for i in reversed(labels):
        raw = LABEL.split(unbold(block[i]), maxsplit=1)[-1]
        if not plain(raw):  # the answer is on a following line, after any lead-in ending in ":"
            raw = next((x for x in block[i + 1:i + 6] if plain(x) and not plain(x).endswith(":")), "")
        out += QUOTED.findall(PARENS.sub("", raw)) + [plain(raw)]
    # 2. the last line with an arrow ("<source> -> <answer>", "--> <answer>"), unless it is a
    #    one-word note such as "tik -> is"
    arrows = [l for l in block if ARROW.search(l) and len(words(ARROW.split(plain(l))[0])) != 1]
    if arrows:
        right = ARROW.split(arrows[-1])[-1]
        out += QUOTED.findall(PARENS.sub("", right)) + [plain(right)]
    # 3. the numbered line itself: quoted pieces, the line without the source sentence,
    #    then anything in brackets ("1. <conlang> (English)")
    #    ("1. **<source>** *<answer>*" puts the answer in italics)
    header = re.sub(r"^\s*[#>\s]*\**\s*\d{1,3}[.)]\s*", "", block[0])
    bare = PARENS.sub("", header)
    out += QUOTED.findall(bare) + EMPHASIS.findall(bare)
    out += [without_source(plain(header), source, source_words).replace(source, " ")] + PARENS.findall(header)
    # 4. the next lines, then the rest of the block from the end up, but not word notes
    #    such as "* **tismo:** river" or "- The girl = buka"
    rest = [x for x in block[1:] if plain(x) and not GLOSS.match(x)]
    out += [without_source(plain(x), source, source_words) for x in rest[:3] + rest[3:][::-1]]
    return out


def answers_from(lines, starts, test):
    answers = {}
    for k in range(1, len(test["key"]) + 1):
        answers[k] = ""
        if k not in starts:
            continue
        block = lines[starts[k]:starts.get(k + 1, starts[k] + 15)]
        for raw in candidates(block, test["sources"][k - 1], test["source_words"]):
            answer = tidy(raw)
            ws = words(answer)
            if ws and sum(w in test["source_words"] for w in ws) / len(ws) < 0.6:
                answers[k] = answer
                break
    return answers


def extract(reply, test):
    """{sentence number: translation} for one reply ("" where none was found).
    Of all the numbered runs in the reply, the one that gives the most answers is used;
    on a tie, the later one (a closing list of final translations beats the working above it)."""
    lines = reply.splitlines()
    best = {k: "" for k in range(1, len(test["key"]) + 1)}
    for starts in numbered_runs(lines, len(test["key"])):
        answers = answers_from(lines, starts, test)
        if sum(bool(a) for a in answers.values()) >= sum(bool(a) for a in best.values()):
            best = answers
    return best


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def main():
    files = sorted(RESULTS.glob("*/*/*.json"))
    if not files:
        raise SystemExit("no results yet: run python run_llm_tests.py")
    tests, rows, answer_rows = {}, [], []
    for path in files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        direction, size = rec["direction"], rec["size"]
        test = tests.setdefault((direction, size), load_test(direction, size))
        answers = extract(rec["reply"], test)
        scores = [jaccard(answers[k], test["key"][k - 1]) for k in answers]
        usage = rec.get("usage") or {}
        common = {"direction": direction, "size": size, "model": rec["model"],
                  "temperature": rec["temperature"], "seed": rec["seed"]}
        rows.append({
            **common, "jaccard": round(sum(scores) / len(scores), 4),
            "missing": " ".join(str(k) for k, a in answers.items() if not a),
            "provider": rec["provider"], "finish_reason": rec["finish_reason"],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": rec["cost_usd"], "date": rec["date"], "file": str(path.relative_to(HERE)),
        })
        answer_rows += [{**common, "sentence": k, "jaccard": round(s, 3), "source": test["sources"][k - 1],
                         "answer": answers[k], "key": test["key"][k - 1]}
                        for k, s in zip(answers, scores)]

    for name, data in (("scores.csv", rows), ("answers.csv", answer_rows)):
        with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["direction"], int(r["size"]), r["model"], r["temperature"])].append(r)
    print(f"{'direction':10} {'size':>5}  {'model':24} {'temp':>4}  {'trials':>6}  {'jaccard mean (range)':22} {'cost':>9}  notes")
    for direction, size in sorted({g[:2] for g in groups}, key=lambda d: (list(DIRECTIONS).index(d[0]), d[1])):
        test = tests[(direction, str(size))]
        floor = statistics.mean(jaccard(test["floor_word"], k) for k in test["key"])
        print(f"{direction:10} {size:>5}  {'(floor: ' + test['floor_word'] + ')':24} {'':>4}  {'':>6}  {floor:.3f}")
        for (d, s, model, t), rs in sorted(groups.items()):
            if (d, s) != (direction, size):
                continue
            j = [r["jaccard"] for r in rs]
            notes = []
            if any(r["missing"] for r in rs):
                notes.append("missing answers: " + "; ".join(f"seed{r['seed']}: {r['missing']}" for r in rs if r["missing"]))
            if any(r["finish_reason"] == "length" for r in rs):
                notes.append(f"{sum(r['finish_reason'] == 'length' for r in rs)} hit the token cap")
            spread = f"({min(j):.3f}-{max(j):.3f})" if len(j) > 1 else ""
            print(f"{direction:10} {size:>5}  {model:24} {t:>4}  {len(rs):>6}  {statistics.mean(j):.3f} {spread:15}"
                  f" ${sum(r['cost_usd'] or 0 for r in rs):.4f}  {'; '.join(notes)}")
    print(f"\ntotal cost: ${sum(r['cost_usd'] or 0 for r in rows):.4f}  ({len(rows)} calls)")
    print("wrote results/scores.csv and results/answers.csv")


if __name__ == "__main__":
    main()
