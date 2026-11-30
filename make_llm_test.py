"""
Write the LLM test prompts and answer keys for one story size, in both directions.

    python make_llm_test.py 250        # or 500, 1000

Reads story_<size>.txt and <size>_story_sentences.txt from llm_tests/, and writes there, for each
direction (to_english, to_conlang):
    <size>_llm_test_<direction>_prompt.txt
    <size>_llm_test_<direction>_answer_key.txt

Each prompt shows the story sentence by sentence, each sentence in the language
being translated from directly followed by the same sentence in the language
being translated into, then lists the test sentences in the "from" language only.
    to_english:  conlang sentence, English sentence, ...; test sentences in the conlang;
                 the key is the original English.
    to_conlang:  English sentence, conlang sentence, ...; test sentences in English;
                 the key is their conlang translation.
Translations use seed 0, so the same files come out every time.

Sentence pairs are the layout because, on Gemma 3 27B, they scored far better
than the whole story in one language followed by the whole story in the other.
"""

import random
import sys
from pathlib import Path

from conlang_transformation_functions import nlp, sentence_transform, translate_passage

HERE = Path(__file__).resolve().parent
TESTS = HERE / "llm_tests"  # stories, sentences, prompts and answer keys
SEED = 0
NAMES = {"english": "English", "conlang": "the invented language"}
LABELS = {"english": "English", "conlang": "Invented"}
DIRECTIONS = {"to_english": ("conlang", "english"), "to_conlang": ("english", "conlang")}  # (from, into)


def instructions(source, target):
    return (
        "We are working on a Rosetta Stone style translation problem.\n\n"
        f"Below is a story told sentence by sentence. Each sentence in {NAMES[source]} is followed directly "
        f"by the same sentence in {NAMES[target]}. The invented language has its own vocabulary, word order "
        "and grammar, so words do not line up one-to-one with English.\n\n"
        f"Study the parallel text, then translate the sentences at the end from {NAMES[source]} into "
        f"{NAMES[target]}. Each sentence stands on its own. Keep the numbering. After your translation, "
        "briefly list the rules of the language you worked out."
    )


def test_header(target):
    return f"=== Sentences to translate into {NAMES[target]} ==="


def numbered(lines):
    return "\n\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))


def sentence_pairs(paragraph):
    """[{"english": ..., "conlang": ...}] for each sentence, seeded as
    translate_passage(paragraph, seed=SEED) is, so the conlang matches it."""
    random.seed(SEED)
    english = [s.text.strip() for s in nlp(paragraph).sents if s.text.strip()]
    return [{"english": e, "conlang": sentence_transform(e)} for e in english]


def make_tests(size):
    paragraphs = [p.strip() for p in (TESTS / f"story_{size}.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    english_tests = [s.strip() for s in (TESTS / f"{size}_story_sentences.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    tests = {"english": english_tests, "conlang": [translate_passage(s, seed=SEED) for s in english_tests]}
    story = [sentence_pairs(p) for p in paragraphs]

    for direction, (source, target) in DIRECTIONS.items():
        blocks = ["\n".join(f"{LABELS[lang]}: {pair[lang]}" for lang in (source, target))
                  for pairs in story for pair in pairs]
        prompt = "\n\n".join([instructions(source, target), "=== Story, sentence by sentence ===",
                              "\n\n".join(blocks), test_header(target), numbered(tests[source])]) + "\n"
        key = "\n".join(f"{i}. {s}" for i, s in enumerate(tests[target], 1)) + "\n"
        (TESTS / f"{size}_llm_test_{direction}_prompt.txt").write_text(prompt, encoding="utf-8")
        (TESTS / f"{size}_llm_test_{direction}_answer_key.txt").write_text(key, encoding="utf-8")
        print(f"Wrote in llm_tests/: {size}_llm_test_{direction}_prompt.txt and {size}_llm_test_{direction}_answer_key.txt")


if __name__ == "__main__":
    make_tests(sys.argv[1] if len(sys.argv) > 1 else "250")
