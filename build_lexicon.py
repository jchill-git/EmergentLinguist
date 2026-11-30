"""
Build lexicon.tsv: one made-up conlang word for every English word in the story
lemma lists. translate_words() in conlang_transformation_functions.py reads it.

    python build_lexicon.py

The same LEXICON_SEED always gives the same words. Run it again only when the
lemma lists change or you want a new vocabulary; the file is the answer key.

How the words are made
----------------------
1. Sounds. Every syllable is a consonant + vowel, sometimes with a consonant at
   the end (ONSETS, VOWELS, CODAS). One-syllable words always end in a
   consonant, so no word is shorter than 3 letters.
2. Length. Common words get short words, as in real languages: the most common
   quarter of the lemmas get 1 syllable, the middle half 2, and the rarest
   quarter 3. "Common" means how often the word gets translated when the
   stories go through the pipeline, so "the" (always an affix) counts 0.
3. Rules. A made-up word is thrown out and drawn again if it
   - is a real English word (ENGLISH_DICTIONARY) or one of the lemmas,
   - looks like the English word it stands for ("kin" for "king"),
   - starts with a prefix or ends with an ending of the conlang, since dashes
     are removed at the end and the reader must be able to split "xeakelmomi",
   - is the conlang's own word "it" or "soos", or the "who"/"what" of "who-do",
   - is one letter away from a word already made, so one typo can't turn one
     word into another (3-letter words only need to differ from each other).
4. Each lemma takes the first word drawn for it that passes, so the pairing of
   English and conlang words is random and one-to-one.

Words covered: every word made of letters in LEMMA_LISTS, except "it" (already
a conlang word). Ordinals keep their number ("second" -> "taka-two"), so the
numbers of the listed ordinals are added: two, four, six.
"""

import random
import re
from collections import Counter
from pathlib import Path

import conlang_transformation_functions as c

HERE = Path(__file__).resolve().parent
TESTS = HERE / "llm_tests"  # story lemma lists and stories
LEMMA_LISTS = ("1000_story_lemma_list.txt", "500_story_lemma_list.txt", "250_story_lemma_list.txt")
STORIES = ("story_1000.txt", "story_500.txt", "story_250.txt")  # for counting how common words are
LEXICON_SEED = 0
ENGLISH_DICTIONARY = Path("/usr/share/dict/words")  # ships with macOS

# Sounds, with weights: more common sounds come up more often.
ONSETS = {"b": 3, "d": 4, "f": 2, "g": 3, "h": 2, "k": 5, "l": 5, "m": 5, "n": 5,
          "p": 3, "r": 5, "s": 5, "t": 5, "v": 2, "w": 2, "y": 2, "z": 1}
VOWELS = {"a": 6, "e": 4, "i": 4, "o": 4, "u": 2}
CODAS = {"k": 2, "l": 3, "m": 2, "n": 4, "r": 3, "s": 3, "t": 2}
CODA_CHANCE = 0.35  # a syllable that may end in a consonant does so this often

# The most common quarter of the words get 1 syllable, the next half 2, the rest 3.
SYLLABLES_BY_RANK = ((0.25, 1), (0.75, 2), (1.0, 3))

# Ends a conlang word could be confused with. "-arg" (110A) isn't in the code yet.
PREFIXES = c._AFFIX_PREFIXES
SUFFIXES = c._AFFIX_SUFFIXES | {"arg"}
OWN_WORDS = {c.PRONOUN, c.QUESTION_PARTICLE, "who", "what"}


# --------------------------------------------------------------------------
# Which English words, and how common each one is
# --------------------------------------------------------------------------

def lexicon_words():
    """Every word in the lemma lists (letters only, lowercase), plus the numbers
    of the listed ordinals. Leaves out "it", which is already a conlang word."""
    words = set()
    for name in LEMMA_LISTS:
        for line in (TESTS / name).read_text(encoding="utf-8").splitlines():
            word = line.strip().lower()
            if re.fullmatch(r"[a-z]+", word):
                words.add(word)
    words |= {c.ORDINALS[w] for w in words if w in c.ORDINALS}
    return sorted(words - {c.PRONOUN})


def word_counts():
    """How often each word gets translated when the stories go through the
    pipeline. Words the morphology always turns into affixes ("the", "his") count
    0, so they don't use up the short words."""
    counts = Counter()
    real_translate_word = c.translate_word

    def count(lemma):  # stands in for the lexicon lookup while counting
        counts[lemma] += 1
        return lemma

    c.translate_word = count
    try:
        for name in STORIES:
            c.translate_passage((TESTS / name).read_text(encoding="utf-8"), seed=0)
    finally:
        c.translate_word = real_translate_word
    return counts


def syllable_counts(words, counts):
    """Number of syllables for each word, fewer for more common words."""
    ranked = sorted(words, key=lambda w: (-counts[w], w))
    syllables = {}
    for rank, word in enumerate(ranked):
        share = (rank + 1) / len(ranked)
        syllables[word] = next(n for limit, n in SYLLABLES_BY_RANK if share <= limit)
    return syllables


# --------------------------------------------------------------------------
# Making words
# --------------------------------------------------------------------------

def _pick(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def make_word(rng, n_syllables):
    """A random word: consonant + vowel syllables, some ending in a consonant.
    A one-syllable word always ends in one."""
    syllables = []
    for i in range(n_syllables):
        syllable = _pick(rng, ONSETS) + _pick(rng, VOWELS)
        if n_syllables == 1 or rng.random() < CODA_CHANCE:
            syllable += _pick(rng, CODAS)
        syllables.append(syllable)
    return "".join(syllables)


def edit_distance(a, b):
    """Fewest letters to add, remove or change to turn a into b."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def looks_like(word, english):
    """True if a made-up word is too close to the English word it stands for."""
    return edit_distance(word, english) < 3 or word[:2] == english[:2]


def min_distance(a, b):
    """How many letters two made-up words must differ by: 2, or 1 between two
    3-letter words (there aren't enough of those otherwise, and real languages
    are full of pairs like "bat" / "cat")."""
    return 1 if len(a) == len(b) == 3 else 2


def problem(word, english, taken, banned):
    """Why a made-up word can't stand for `english`, or None if it can."""
    if word in banned:
        return "English word"
    if word in OWN_WORDS:
        return "conlang word"
    if any(word.startswith(p) for p in PREFIXES) or any(word.endswith(s) for s in SUFFIXES):
        return "looks like an affix"
    if looks_like(word, english):
        return "looks like its English word"
    if any(edit_distance(word, other) < min_distance(word, other) for other in taken):
        return "too close to another word"
    return None


def build_lexicon(seed=LEXICON_SEED):
    """Map every lexicon word to its own made-up word: {english: conlang}."""
    rng = random.Random(seed)
    words = lexicon_words()
    syllables = syllable_counts(words, word_counts())
    banned = set(words)
    banned |= {w.strip().lower() for w in ENGLISH_DICTIONARY.read_text(encoding="utf-8").splitlines()}

    lexicon = {}
    for english in sorted(words, key=lambda w: (syllables[w], w)):  # shortest first
        for _ in range(100_000):
            word = make_word(rng, syllables[english])
            if problem(word, english, lexicon.values(), banned) is None:
                lexicon[english] = word
                break
        else:
            raise RuntimeError(f"No word found for {english!r}: loosen the rules or add sounds")
    return lexicon


def write_lexicon(lexicon, path=HERE / c.LEXICON_FILE):
    rows = ["english\tconlang"] + [f"{e}\t{lexicon[e]}" for e in sorted(lexicon)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    lexicon = build_lexicon()
    write_lexicon(lexicon)
    print(f"Wrote {len(lexicon)} words to {c.LEXICON_FILE}")
