"""
The metrics. Each compares one answer with the answer key. 1 is best, except for word_error_rate,
where 0 is best. Nothing is adjusted for what the conlang can't express (tense, he/she/it, a/an,
passives ...), so a perfect score may be impossible, above all into English.

Both directions     jaccard          distinct words shared / distinct words in either (the first metric used)
                    chrf             overlap of 1-6 letter sequences; near-misses get part credit
                    exact            1 if the same words in the same order
                    word_error_rate  words to add, drop or swap / words in the key (can be over 1)
                    root_f1          right word roots, whatever their endings (into English: english.py)
Into the conlang    affix_f1         right endings and prefixes in the sentence, whatever word they are on
                    affix_on_right_roots  F1 of the affixes on the words whose root is right
Both, pooled        word_order_tau   are the right roots in the right order? Kendall's tau: 1 same order as the
                                     key, 0 random, -1 reversed. Only roots found once in both are compared.
                    form_on_right_roots   share of the words with the right root that are written exactly right
                    These two and affix_on_right_roots are worked out over a whole test at once, not sentence
                    by sentence, and cover only what the model got right: see their coverage (pool).
Into English        meaning          similarity of meaning, from a sentence-embedding model run locally

Capitals and punctuation are ignored (meaning uses the sentences as written).
"""

import os
from collections import Counter
from functools import cache
from itertools import combinations

import english
import segment
from test_sets import words

MEANING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CONLANG_METRICS = ("jaccard", "chrf", "exact", "word_error_rate", "root_f1", "affix_f1")
POOLED_METRICS = ("word_order_tau", "word_order_coverage", "form_on_right_roots", "form_coverage",
                  "affix_on_right_roots", "affix_coverage")  # the affix ones: conlang only
SHARED_COUNTS = ("order_same", "order_pairs", "order_pairs_key", "form_right", "form_words", "form_words_key")
AFFIX_COUNTS = ("affix_shared", "affix_given", "affix_key", "affix_words", "affix_words_key")  # conlang only
COUNTS = SHARED_COUNTS + AFFIX_COUNTS
ENGLISH_METRICS = ("jaccard", "chrf", "exact", "word_error_rate", "root_f1", "meaning")
LOWER_IS_BETTER = {"word_error_rate"}
MISSING = {"word_error_rate": 1.0}  # score of a missing answer; 0 for the rest


# --------------------------------------------------------------------------
# Metrics on words
# --------------------------------------------------------------------------

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a or b else 1.0


def exact(a, b):
    return float(a == b)


def word_error_rate(answer, reference):
    """Levenshtein distance on words / words in the reference."""
    row = list(range(len(reference) + 1))
    for i, word in enumerate(answer, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(reference, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1] / len(reference)


def _ngrams(text, n):
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def chrf(answer, reference, order=6, beta=2):
    """Sentence chrF2, as in sacreBLEU (letters only, no spaces): recall counts twice as much as
    precision, averaged over letter sequences of length 1-6 that both texts are long enough for."""
    a, r = "".join(answer), "".join(reference)
    precisions, recalls = [], []
    for n in range(1, order + 1):
        x, y = _ngrams(a, n), _ngrams(r, n)
        if not x or not y:
            continue
        shared = sum((x & y).values())
        precisions.append(shared / sum(x.values()))
        recalls.append(shared / sum(y.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0


# --------------------------------------------------------------------------
# Roots and affixes
# --------------------------------------------------------------------------

def f1(a, b):
    """F1 of two bags (Counters). Two empty bags match."""
    if not a and not b:
        return 1.0
    shared = sum((a & b).values())
    return 2 * shared / (sum(a.values()) + sum(b.values()))


def split_words(ws, target):
    """[(form, root)]: into the conlang the form is the split word, into English the word as written."""
    return english.split_sentence(ws) if target == "english" else [(s, s[1]) for s in segment.split_sentence(ws)]


def root_f1(answer, reference, target="conlang"):
    return f1(Counter(r for _, r in split_words(answer, target)), Counter(r for _, r in split_words(reference, target)))


def _affixes(splits):
    return Counter(affix for prefixes, _, suffixes in splits for affix in prefixes + suffixes)


def affix_f1(answer, reference):
    return f1(_affixes(segment.split_sentence(answer)), _affixes(segment.split_sentence(reference)))


def counts(answer, key, target="conlang"):
    """What one answer adds to the pooled metrics (see pool):
    order_pairs_key   pairs of roots that are each in the key once
    order_pairs       those pairs whose roots are also each in the answer once
    order_same        those pairs that come in the same order as in the key
    form_words_key    words of the key
    form_words        those words whose root is in the answer
    form_right        those words written exactly as in the key
    affix_words_key   words of the key that have affixes (affix_*: into the conlang only)
    affix_words       those words whose root is in the answer
    affix_key, affix_given, affix_shared   affixes on the words whose root is in both: in the key,
                      in the answer, in both. A root used twice is paired in order."""
    return counts_from(split_words(tuple(words(answer)), target), key, target)


def counts_from(given, key, target="english"):
    """counts, for an answer already split into [(form, root)]."""
    right = split_words(tuple(words(key)), target)
    n_given, n_right = Counter(r for _, r in given), Counter(r for _, r in right)
    place = {r: i for i, (_, r) in enumerate(given)}
    once = [r for _, r in right if n_right[r] == 1]
    pairs = [place[a] < place[b] for a, b in combinations([r for r in once if n_given[r] == 1], 2)]
    out = dict.fromkeys(COUNTS if target == "conlang" else SHARED_COUNTS, 0)
    out.update(order_same=sum(pairs), order_pairs=len(pairs), order_pairs_key=len(once) * (len(once) - 1) // 2,
               form_words_key=len(right))
    by_root = {}
    for form, root in given:
        by_root.setdefault(root, []).append(form)
    for form, root in right:
        theirs = _affixes([form]) if target == "conlang" else None
        if target == "conlang":
            out["affix_words_key"] += bool(theirs)
        if by_root.get(root):
            answered = by_root[root].pop(0)
            out["form_words"] += 1
            out["form_right"] += answered == form
            if target == "conlang":
                mine = _affixes([answered])
                out["affix_words"] += bool(theirs)
                out["affix_shared"] += sum((mine & theirs).values())
                out["affix_given"] += sum(mine.values())
                out["affix_key"] += sum(theirs.values())
    return out


def pool(all_counts):
    """The pooled metrics over many answers. A score with nothing to compare is blank (None)."""
    c = {name: sum(x.get(name) or 0 for x in all_counts) for name in COUNTS}
    affixes = c["affix_given"] + c["affix_key"]
    return {"word_order_tau": 2 * c["order_same"] / c["order_pairs"] - 1 if c["order_pairs"] else None,
            "word_order_coverage": c["order_pairs"] / c["order_pairs_key"],
            "form_on_right_roots": c["form_right"] / c["form_words"] if c["form_words"] else None,
            "form_coverage": c["form_words"] / c["form_words_key"],
            "affix_on_right_roots": 2 * c["affix_shared"] / affixes if affixes else None,
            "affix_coverage": c["affix_words"] / c["affix_words_key"] if c["affix_words_key"] else None}


WORD_METRICS = {"jaccard": jaccard, "chrf": chrf, "exact": exact, "word_error_rate": word_error_rate,
                "root_f1": root_f1, "affix_f1": affix_f1}


# --------------------------------------------------------------------------
# Meaning
# --------------------------------------------------------------------------

_vectors = {}


@cache
def _meaning_model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MEANING_MODEL, local_files_only=True, device="cpu")


def prepare_meaning(texts):
    """Embed many sentences at once. The model runs on this computer, from its cached copy."""
    todo = [t for t in dict.fromkeys(texts) if t and t not in _vectors]
    if not todo:
        return
    vectors = _meaning_model().encode(todo, batch_size=256, normalize_embeddings=True)
    for text, vector in zip(todo, vectors):
        _vectors[text] = vector


def meaning(answer, reference):
    prepare_meaning([answer, reference])
    return float(_vectors[answer] @ _vectors[reference])


# --------------------------------------------------------------------------
# One answer against the key
# --------------------------------------------------------------------------

def metric_names(target):
    return CONLANG_METRICS if target == "conlang" else ENGLISH_METRICS


def score_answer(answer, key, target):
    """{metric: score}"""
    names = metric_names(target)
    if not answer:
        return {m: MISSING.get(m, 0.0) for m in names}
    given, right = tuple(words(answer)), tuple(words(key))
    return {m: meaning(answer, key) if m == "meaning" else root_f1(given, right, target) if m == "root_f1"
            else WORD_METRICS[m](given, right) for m in names}
