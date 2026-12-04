"""
Checks on the scorer.   .venv.nosync/bin/python scoring/test_scoring.py
"""

import metrics
import segment
from extract import extract
from test_sets import DIRECTIONS, HERE, load_test, words

SIZES = ("250", "500", "1000")


def check_perfect_answers():
    """The answer key scores perfectly against itself on every metric."""
    for direction in DIRECTIONS:
        for size in SIZES:
            test = load_test(direction, size)
            for key in test["key"]:
                for m, v in metrics.score_answer(key, key, test["target"]).items():
                    want = 0.0 if m in metrics.LOWER_IS_BETTER else 1.0
                    assert abs(v - want) < 1e-5, (direction, size, key, m, v)


def check_splitter():
    """Every conlang word in the stories and keys splits the way the pipeline built it."""
    for row in (HERE / "data/conlang_words.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        written, dashed = row.split("\t")
        assert segment.split_word(written) == segment.split_dashed(dashed), row


def check_metrics():
    assert metrics.word_error_rate(("a", "b", "c"), ("a", "c")) == 0.5
    assert metrics.word_error_rate(("x",) * 9, ("a",)) == 9.0  # not capped
    assert metrics.exact(("b", "a"), ("a", "b")) == 0.0 and metrics.jaccard(("b", "a"), ("a", "b")) == 1.0
    n = words
    assert metrics.root_f1(n("kel"), n("xeakelmiph")) == 1.0 and metrics.affix_f1(n("kel"), n("xeakelmiph")) == 0.0

    def pooled(*pairs):
        return metrics.pool([metrics.counts(a, k) for a, k in pairs])

    # Order ignores affixes and wrong words; affixes ignore order and wrong words.
    key = "Tismo oamis dokmozh tik."
    assert pooled((key, key)) == dict.fromkeys(metrics.POOLED_METRICS, 1.0)
    assert pooled(("tis mis dok tik", key))["word_order_tau"] == 1.0
    assert pooled(("tik dokmozh oamis tismo", key))["word_order_tau"] == -1.0
    assert pooled(("tik dokmozh oamis tismo", key))["affix_on_right_roots"] == 1.0
    assert abs(pooled(("oamis tismo dokmozh tik", key))["word_order_tau"] - 2 / 3) < 1e-9  # 5 of 6 pairs
    assert pooled(("tis mis dok tik", key))["affix_on_right_roots"] == 0.0
    part = pooled(("blorp tik tismi", key))  # tis and tik right, reversed, and -mi for -mo
    assert part["word_order_tau"] == -1.0 and part["word_order_coverage"] == 1 / 6
    assert part["affix_on_right_roots"] == 0.0 and part["affix_coverage"] == 1 / 3
    nothing = pooled(("", key))
    assert nothing["word_order_tau"] is None and nothing["word_order_coverage"] == 0.0
    # Pooled by pairs, not averaged over sentences: 6 right pairs and 1 wrong one.
    assert abs(pooled((key, key), ("tik tis", "tis tik"))["word_order_tau"] - 5 / 7) < 1e-9
    # Differences the conlang doesn't mark still count as errors.
    for answer, key in (("The river was cold.", "The river is cold."), ("She left.", "He left."), ("A man left.", "The man left.")):
        assert metrics.score_answer(answer, key, "english")["exact"] == 0.0


def check_english():
    """English roots are the conlang's, so untranslated words don't match, and forms are the words as written."""
    def pooled(answer, key):
        return metrics.pool([metrics.counts(answer, key, "english")])
    split = lambda t: metrics.split_words(tuple(words(t)), "english")
    assert split("went") == split("goes")[:0] + [("went", "rar")] and split("goes")[0][1] == "rar"
    assert [f for f, _ in split("The king's song in the village")] == ["king", "song", "village"]
    assert [r for _, r in split("He gave her a cup")][0] == [r for _, r in split("They gave her a cup")][0]
    assert split("rar")[0][1] != "rar"
    assert metrics.root_f1(tuple(words("The river is cold")), tuple(words("The river was cold")), "english") == 1.0
    same = pooled("The man saw the dogs.", "The man saw the dogs.")
    assert same["word_order_tau"] == 1.0 and same["form_on_right_roots"] == 1.0 and same["affix_on_right_roots"] is None
    assert pooled("The dog saw the man.", "The man saw the dogs.")["word_order_tau"] < 0
    assert pooled("The man saw the dog.", "The man saw the dogs.")["form_on_right_roots"] == 2 / 3
    her = pooled("He gave her a cup.", "He gave her a cup.")
    assert her["form_coverage"] == 1.0
    # into the conlang
    assert metrics.pool([metrics.counts("tis mis", "tismo mis")])["form_on_right_roots"] == 0.5


def reply(items):
    return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))


def check_extraction():
    test = load_test("to_conlang", "250")
    key, sources = test["key"], test["sources"]
    rules = ["**Word order:** SOV, verbs last"] * 15
    for name, text in {
        "plain list": reply(key),
        "source then answer": "\n".join(f"{i}. {s}\n   **{k}**" for i, (s, k) in enumerate(zip(sources, key), 1)),
        "arrow": reply(f"{s} -> {k}" for s, k in zip(sources, key)),
        "label": "\n".join(f"### {i}. {s}\n- rom = farmer\nTranslation: {k}" for i, (s, k) in enumerate(zip(sources, key), 1)),
        "last full list wins": reply(k.replace("a", "e") for k in key) + "\n\n### Final translations\n" + reply(key),
        "rules after the list": reply(key) + "\n\n## Rules\nTranslation: tel nis\n" + reply(rules),
        "rules before the list": reply(rules) + "\n\n## Translations\n" + reply(key),
        "notes": reply(f"{k} - Literal: house found farmer" for k in key),
        "bracketed notes": reply(f"{k} (Farmer house found)" for k in key),
        "unclear": reply(f"{k} [unclear: rom]" for k in key),
        "lead-in": reply(f"Better: {k}" for k in key),
    }.items():
        got = extract(text, test)[0]
        for k in range(15):
            assert words(got[k + 1]) == words(key[k]), (name, k + 1, got[k + 1], key[k])
    assert not any(extract("I can't do this.", test)[0].values())
    assert not any(extract("", test)[0].values())
    untranslated = extract(reply(sources), test)[0]
    assert not any(untranslated.values()), untranslated
    english = load_test("to_english", "250")
    assert extract(reply(["[Unclear] The man opened the door."] * 15), english)[0][5] == "The man opened the door."
    assert extract(reply(["[unclear]"] * 15), english)[0][5] == ""
    assert extract(reply(["He gave (her) a key."] * 15), english)[0][5] == "He gave her a key."


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("check_"):
            check()
            print("ok ", name)
