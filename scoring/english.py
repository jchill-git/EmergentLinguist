"""
The roots of an English sentence, so that English answers can be scored on the same skills as conlang ones.

Each word is reduced to its dictionary form and then to its conlang word in lexicon.tsv: "went" -> go -> rar.
So a root means the same thing in both directions. he, she, it and they share one root, as in the conlang.
Words that aren't in the lexicon are their own root, marked ~ so an untranslated conlang word can't match. Left out: the words the conlang spells as affixes
(a, the, 's, of, in, at, on, to, into, from, with, and his, her ... before a noun).
"""

from functools import cache

from lemminflect import getAllLemmas

from segment import HERE

AFFIX_WORDS = {"a", "an", "the", "of", "in", "at", "on", "to", "into", "from", "with"}
POSSESSIVES = {"his", "her", "its", "their", "my", "our", "your"}
PRONOUNS = {"he", "him", "she", "it", "they", "them", "her"}
SAME_IN_BOTH = {"anna", "june", "louise", "maria", "olga", "inn"}  # the pipeline leaves these in English
ORDINALS = {"second": "two", "third": "three", "fourth": "four", "fifth": "five", "sixth": "six", "seventh": "seven",
            "eighth": "eight", "ninth": "nine", "tenth": "ten"}
CONTRACTIONS = {"can't": ("can", "not"), "won't": ("will", "not"), "cannot": ("can", "not")}
IRREGULAR = {"am": "be", "is": "be", "are": "be", "was": "be", "were": "be", "been": "be", "being": "be"}


@cache
def lexicon():
    rows = (HERE.parent / "lexicon.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return dict(row.split("\t")[:2] for row in rows if row)


@cache
def root(word):
    """went -> rar (the conlang for go). Prefers a dictionary form that is in the lexicon, then any other."""
    if word in PRONOUNS:
        return "it"
    if word in SAME_IN_BOTH:
        return word
    word = ORDINALS.get(word, word)
    options = [word, IRREGULAR.get(word)]
    found = getAllLemmas(word)
    options += [lemma for pos in ("VERB", "NOUN", "ADJ", "ADV", "AUX") for lemma in found.get(pos, ())]
    options = [o for o in options if o]
    known = [lexicon()[o] for o in options if o in lexicon()]
    return known[0] if known else "~" + (options[1] if len(options) > 1 else word)


def split_sentence(words):
    """[(form, root)] for each word that has a root. The form is the word as written, without 's."""
    expanded = []
    for w in words:
        if w in CONTRACTIONS:
            expanded += CONTRACTIONS[w]
        elif w.endswith("n't"):
            expanded += [w[:-3], "not"]
        else:
            expanded.append(w[:-2] if w.endswith("'s") else w)
    out = []
    for i, w in enumerate(expanded):
        following = expanded[i + 1] if i + 1 < len(expanded) else None
        # "her" is "him" before a/the/a preposition or at the end, otherwise possessive
        possessive = w in POSSESSIVES and not (w == "her" and (following is None or following in AFFIX_WORDS))
        if not (w in AFFIX_WORDS or possessive):
            out.append((w, root(w)))
    return out
