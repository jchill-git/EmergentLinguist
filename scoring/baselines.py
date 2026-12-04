"""
What the skills score without learning the language. score.py adds these to
summary.csv as <metric>_baseline.

root_f1               every sentence answered with another test sentence's key (as in floors.csv)
word_order_tau        the right roots in the order of the source sentence. Into the conlang, roots with no
                      English word (the question word "soos") are left out.
form_on_right_roots   the right roots, each written in the form it has most often in the story
                      (the first one seen, if tied)
affix_on_right_roots  the same (into the conlang only)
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


def conlang_order(source, roots):
    """The key's English roots, in the order of the conlang sentence, as (form, root) with no form."""
    left = Counter(roots)
    out = []
    for _, root, _ in segment.split_sentence(tuple(words(source))):
        if left[root] > 0:
            left[root] -= 1
            out.append((None, root))
    return out


def story_forms(size, target):
    """{root: the written form it has most often in the story}"""
    label = "English: " if target == "english" else "Invented: "
    forms = defaultdict(Counter)
    for line in (TESTS / f"{size}_llm_test_to_conlang_prompt.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith(label):
            text = tuple(words(line[len(label):]))
            if target == "english":
                for form, root in metrics.split_words(text, target):
                    forms[root][form] += 1
            else:
                for word in text:
                    forms[segment.split_word(word)[1]][word] += 1
    return {root: counter.most_common(1)[0][0] for root, counter in forms.items()}


def baselines(test, floor):
    """{metric: baseline} for one test. floor is the test's row of floors.csv."""
    target = test["target"]
    forms = story_forms(test["size"], target)
    order, copied = [], []
    for source, key in zip(test["sources"], test["key"]):
        roots = [r for _, r in metrics.split_words(tuple(words(key)), target)]
        if target == "conlang":
            order.append(metrics.counts(english_order(source, key), key))
            copied.append(metrics.counts(" ".join(forms.get(r, r) for r in roots), key))
        else:
            order.append(metrics.counts_from(conlang_order(source, roots), key))
            copied.append(metrics.counts_from([(forms.get(r), r) for r in roots], key))
    out = {"root_f1": floor["root_f1"], "word_order_tau": metrics.pool(order)["word_order_tau"],
           "form_on_right_roots": metrics.pool(copied)["form_on_right_roots"]}
    if target == "conlang":
        out["affix_on_right_roots"] = metrics.pool(copied)["affix_on_right_roots"]
    return out
