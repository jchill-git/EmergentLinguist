"""
Split a written conlang word into its root and affixes: "xeakelmiph" -> xea- kel -mi -ph.

A word is split so that what remains is a known root (a lexicon word, "it", a name ...). If no
split leaves a known root, the model invented or misspelled the word. Then any ending that
follows the conlang's order (the/-do/-erg, then one case ending) and the prefixes xea-, bhu-,
ia- and oa- are taken off, as long as at least 3 letters are left, and the rest counts as an
unknown root. The one-letter prefixes a-, i- and u- and the prefixes xa-, xu- and taka- are never
taken off an unknown root, since too many made-up words happen to start with them.
"""

from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent

POSSESSIVE = ("a", "xa", "u", "xu", "i")
CASES = ("qo", "zh", "ph", "ko", "co", "go")
BEFORE_CASE = ("mi", "mo", "do", "erg")
PREFIX_CHAINS = [()] + [(p,) for p in POSSESSIVE] + [("xea",)] + [(p, "xea") for p in POSSESSIVE] + [
    ("ia",), ("oa",), ("taka",), ("ia", "taka"), ("oa", "taka"), ("bhu",)]
SUFFIX_CHAINS = [()] + [(s,) for s in BEFORE_CASE] + [(c,) for c in CASES] + [
    (s, c) for s in BEFORE_CASE[:3] for c in CASES]
UNKNOWN_PREFIX_CHAINS = [(), ("xea",), ("ia",), ("oa",), ("bhu",)]
AFFIX_PREFIXES = {p for chain in PREFIX_CHAINS for p in chain}
AFFIX_SUFFIXES = {s for chain in SUFFIX_CHAINS for s in chain}


def split_dashed(word):
    """'xea-kel-mi-ph' -> (('xea-',), 'kel', ('-mi', '-ph'))"""
    pieces = word.lower().split("-")
    start, end = 0, len(pieces)
    while start < end - 1 and pieces[start] in AFFIX_PREFIXES:
        start += 1
    while end - 1 > start and pieces[end - 1] in AFFIX_SUFFIXES:
        end -= 1
    return tuple(p + "-" for p in pieces[:start]), "".join(pieces[start:end]), tuple("-" + p for p in pieces[end:])


@cache
def known_roots():
    lexicon = (HERE.parent / "lexicon.tsv").read_text(encoding="utf-8").splitlines()[1:]
    roots = {row.split("\t")[1] for row in lexicon if row} | {"it", "soos", "who", "what"}
    for row in (HERE / "data/conlang_words.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        roots.add(split_dashed(row.split("\t")[1])[1])
    return roots


def _splits(word, prefix_chains):
    for prefixes in prefix_chains:
        head = "".join(prefixes)
        if not word.startswith(head):
            continue
        for suffixes in SUFFIX_CHAINS:
            tail = "".join(suffixes)
            if not word.endswith(tail) or len(head) + len(tail) >= len(word):
                continue
            yield tuple(p + "-" for p in prefixes), word[len(head):len(word) - len(tail)], tuple("-" + s for s in suffixes)


@cache
def split_word(word):
    """(prefixes, root, suffixes) of a written word (dashes, if a model used them, are ignored)."""
    word = word.lower().replace("-", "")
    known = [s for s in _splits(word, PREFIX_CHAINS) if s[1] in known_roots()]
    if known:  # fewest affixes
        return min(known, key=lambda s: len(s[0]) + len(s[2]))
    unknown = [s for s in _splits(word, UNKNOWN_PREFIX_CHAINS) if len(s[1]) >= 3]
    if unknown:  # most letters taken off
        return min(unknown, key=lambda s: len(s[1]))
    return (), word, ()


def split_sentence(words):
    return [split_word(w) for w in words]
