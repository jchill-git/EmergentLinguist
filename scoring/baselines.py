"""
What the three conlang skills score without learning the language. score.py adds these to
summary.csv as <metric>_baseline.

root_f1               every sentence answered with another test sentence's key (as in floors.csv)
word_order_tau        the right roots in the order of the English sentence. Roots with no English
                      word (the question word "soos") are left out.
affix_on_right_roots  the right roots, each written in the form it has most often in the story
                      (the first one seen, if tied)
"""

import sys
from collections import Counter, defaultdict

import metrics
import segment
from test_sets import HERE, TESTS, words

sys.path.insert(0, str(HERE.parent))
PRONOUNS = {"he", "him", "she", "her", "it", "they", "them"}


def english_order(source, key):
    """The key's roots in the order of the English sentence."""
    import conlang_transformation_functions as pipeline
    lexicon = pipeline.load_lexicon()
    left = Counter(s[1] for s in segment.split_sentence(tuple(words(key))))
    out = []
    for token in pipeline.nlp(source):
        text, lemma = token.text.lower(), token.lemma_.lower()
        options = [lexicon.get(lemma), lexicon.get(text), lexicon.get(pipeline.ORDINALS.get(text)), text,
                   "it" if text in PRONOUNS else None]
        root = next((r for r in options if r and left[r] > 0), None)
        if root:
            left[root] -= 1
            out.append(root)
    return " ".join(out)


def story_forms(size):
    """{root: the written form it has most often in the story}"""
    forms = defaultdict(Counter)
    for line in (TESTS / f"{size}_llm_test_to_conlang_prompt.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("Invented: "):
            for word in words(line[len("Invented: "):]):
                forms[segment.split_word(word)[1]][word] += 1
    return {root: counter.most_common(1)[0][0] for root, counter in forms.items()}


def baselines(test, floor):
    """{metric: baseline} for one to_conlang test. floor is the test's row of floors.csv."""
    forms = story_forms(test["size"])
    order, copied = [], []
    for source, key in zip(test["sources"], test["key"]):
        order.append(metrics.counts(english_order(source, key), key))
        roots = [s[1] for s in segment.split_sentence(tuple(words(key)))]
        copied.append(metrics.counts(" ".join(forms.get(r, r) for r in roots), key))
    return {"root_f1": floor["root_f1"], "word_order_tau": metrics.pool(order)["word_order_tau"],
            "affix_on_right_roots": metrics.pool(copied)["affix_on_right_roots"]}
