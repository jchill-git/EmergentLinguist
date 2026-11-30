"""Load the six tests (2 directions x 3 sizes): sources, answer key, and each language's words."""

import re
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent / "llm_tests"
ENGLISH_DICTIONARY = Path("/usr/share/dict/words")  # ships with macOS; optional elsewhere
DIRECTIONS = {"to_english": ("conlang", "english"), "to_conlang": ("english", "conlang")}  # (from, into)


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def numbered_lines(text):
    return [re.sub(r"^\d+\.\s*", "", l).strip() for l in text.splitlines() if l.strip()]


@cache
def load_test(direction, size):
    source, target = DIRECTIONS[direction]
    prompt = (TESTS / f"{size}_llm_test_{direction}_prompt.txt").read_text(encoding="utf-8")
    key = numbered_lines((TESTS / f"{size}_llm_test_{direction}_answer_key.txt").read_text(encoding="utf-8"))
    story, tests = re.split(r"=== Sentences to translate into .*? ===", prompt)
    sources = numbered_lines(tests)
    assert len(sources) == len(key), f"{direction} {size}: prompt and answer key differ in length"

    english = set(words(" ".join(l[9:] for l in story.splitlines() if l.startswith("English: "))))
    invented = set(words(" ".join(l[10:] for l in story.splitlines() if l.startswith("Invented: "))))
    if ENGLISH_DICTIONARY.exists():
        english |= {w.strip().lower() for w in ENGLISH_DICTIONARY.read_text().splitlines()}
    # Words that show a piece of text is still in the source language, not a translation.
    # Names and "it" are in both languages.
    source_words = (invented - english) | set(words(tests)) - english if source == "conlang" else \
        (english | set(words(tests))) - invented

    return {"direction": direction, "size": size, "target": target, "key": key, "sources": sources,
            "source_words": source_words}
