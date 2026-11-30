"""
Build data/conlang_words.tsv: every conlang word in the stories and answer keys, with and without
the dashes that separate its root from its affixes ("telmizh", "tel-mi-zh"). The pipeline removes
the dashes when it writes a sentence, so they are captured just before that. segment.py uses the
file to list the known roots, and test_scoring.py to test the word splitter.

    .venv.nosync/bin/python scoring/make_reference_data.py

Run this again only if the pipeline, lexicon, stories or test sentences change. It stops with an
error if the pipeline no longer reproduces an answer key.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TESTS = ROOT / "llm_tests"
SIZES = ("250", "500", "1000")
KEY_SEED = 0  # the seed the answer keys were made with

sys.path.insert(0, str(ROOT))
import conlang_transformation_functions as pipeline  # noqa: E402


def translate(text, seed):
    """(written form, form with dashes) for one English text."""
    original, dashed = pipeline.render_sentence, []

    def capture(records):
        dashed.append(original(records))
        return dashed[-1]

    pipeline.render_sentence = capture
    try:
        written = pipeline.translate_passage(text, seed=seed)
    finally:
        pipeline.render_sentence = original
    return written, " ".join(dashed)


def words_of(dashed):
    for word in dashed.split():
        word = word.strip(".,;:!?\"“”'’()").lower()
        if word:
            yield word


def main():
    words = set()
    for size in SIZES:
        english = [s.strip() for s in (TESTS / f"{size}_story_sentences.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
        key_lines = (TESTS / f"{size}_llm_test_to_conlang_answer_key.txt").read_text(encoding="utf-8").splitlines()
        keys = [line.split(". ", 1)[1].strip() for line in key_lines if line.strip()]
        assert len(english) == len(keys), f"{size}: sentences and key differ in length"
        for number, (sentence, key) in enumerate(zip(english, keys), 1):
            written, dashed = translate(sentence, KEY_SEED)
            if written != key or dashed.replace("-", "") != key:
                raise SystemExit(f"{size} sentence {number}: the pipeline gives {written!r}, the key says {key!r}")
            words.update(words_of(dashed))
        story = (TESTS / f"story_{size}.txt").read_text(encoding="utf-8")
        words.update(words_of(translate(story, KEY_SEED)[1]))

    rows = ["written\twith_dashes"] + [f"{w.replace('-', '')}\t{w}" for w in sorted(words)]
    (HERE / "data/conlang_words.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(words)} conlang words")


if __name__ == "__main__":
    main()
