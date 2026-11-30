"""
Find a model's translation of each test sentence in its reply.

1. Find the numbered lists that run 1, 2, 3 ... to the last sentence. Lists of grammar rules are
   left out (see _is_translation_list). If a reply has several full lists, the LAST one is used:
   models that rethink their answers repeat the whole list at the end. Loose corrections outside
   a full list are not used.
2. In each sentence's part of that list, collect the possible answers, best first: a labelled
   answer ("Translation: ..."; the last label wins), the last arrow ("<source> -> <answer>"), the
   last line that is only a bold answer, the numbered line without the source sentence, then the
   lines below it.
3. Clean each one (notes, brackets, alternatives and reasoning are cut off), and take the first
   that is in the right language. If there is none the answer is missing ("").
"""

import re

from test_sets import words

# Answer labels: "Translation:", "English:", "Invented:" ... at the start of a line, or
# "... translates to:" / "... the translation is:" anywhere in it.
LABEL = re.compile(r"(^\s*[-•\d.)\s]*((best|better|final|revised|refined|corrected)(\s+(translation|guess|reading|answer))?"
                   r"|translation(\s+of\s+sentence\s+#?\d+)?|english|invented|conlang|sentence|answer|result"
                   r"|so(\s+likely)?|let's\s+guess|more\s+likely(\s+intended)?)|translates\s+to|translation\s+is)\s*:", re.I)
LABEL_NAMES = r"invented|english|conlang|translation|source|answer|better|best|final|revised|refined|corrected|more literally"
ALTERNATIVE = re.compile(r"\s+/\s+|(?i:[.,;]?\s+(?:alternatively|or more naturally|more naturally|or simply|or more simply)\b)")
QUOTED = re.compile(r"[\"“`]([^\"”`]+)[\"”`]")  # "...", “...” or `...`
ARROW = re.compile(r"-->|->|→|=>")
PARENS = re.compile(r"\(([^()]+)\)")
EMPHASIS = re.compile(r"(?<![*_])[*_]{1,2}([^*_]+)[*_]{1,2}(?![*_])")  # *...* or **...**
# A line that is only a bold answer (and maybe a bracketed note): "**Tismo tik.** (River is.)"
BOLD_LINE = re.compile(r"^\s*\*\*([^*]+[.?!])\*\*\s*(\([^()]*\)[.]?)?\s*$")
# Word notes such as "* **tismo:** river" or "- adosik = brother" (a bullet is followed by a space,
# which tells it apart from a bold label such as "**Invented:** ...").
GLOSS = re.compile(r"^\s*[*\-•]\s+[*_`]*[^\s:*_`]+[*_`]*\s*[:=]")
NUMBERED = re.compile(r"^\s*[#*>\s]*(\d{1,3})[.)]")
RULE_HEADER = re.compile(r"^\s*[#*>\s]*\d{1,3}[.)](?!\s*\**\s*(?:" + LABEL_NAMES + r")\b)\s*\**[^:*.!?\n]{2,50}(:\**|\**:)\s", re.I)
SECTION_BREAK = re.compile(r"^\s*(#{1,6}\s|-{3,}\s*$|\*{3,}\s*$|={3,}|```)|^\s*\**\s*(rules|grammar|notes|language rules|grammatical)\b|^\W*self-correction\s+on\b", re.I)
# Where a translation stops and the model's remarks begin.
REMARK = re.compile(r"""
      (?:(?<=[.!?;,])\s+|\s+[-–—(\[]+\s*)(?:more\s+)?(?:literal(?:ly)?|lit\.)\s*[:,]?\s.*   # "- Literal: ..."
    | (?:(?<=[.!?])\s+|\s+[-–—(\[]+\s*)(?:note|explanation|assuming|context)\b[^.]{0,40}:.*
    | (?<=[.!?])\s+(?:self-)?correction\b.*
    | (?<=[.!?])\s+(?:or|wait|actually|but\s+wait|hmm|let's|let\s+us|maybe|perhaps|alternatively)\b.*
    | (?<=[.!?])\s+[-–—]\s+.*                                  # "Tismo tik. - river is"
    | \s+\((?!.*\)).*                                           # a bracket that is never closed
    """, re.I | re.X)
UNCLEAR = re.compile(r"\[(?:unclear|note|literal|lit|uncertain|unknown|untranslat|repetition|\?)[^\]]*\]?", re.I)
OPTIONAL = re.compile(r"\((?!or\b|note|lit|i\.e)([a-z']+(?:\s[a-z']+)?)\)(?=\s+[a-z])")  # "gave (her) a cup"
# Not a translation: "king = semmi" is a word note, and "X? No." is a draft the model rejected.
NOT_AN_ANSWER = re.compile(r"=|\?\s+No\b|^Story\s+\d")


def plain(text):
    return re.sub(r"[*_`#>]", "", text).strip()


def unbold(text):
    """Remove bold/italic/heading marks but keep quotes and `backticks`."""
    return re.sub(r"[*_#>]", "", text)


def without_source(line, source, source_words=frozenset()):
    """'<source sentence> - <answer>' -> '<answer>', when the left side is mostly the source
    sentence, or mostly words of the source language (the model quoted another sentence)."""
    for sep in (" - ", " – ", " — ", "→", "->", ": "):
        if sep in line:
            left, right = line.split(sep, 1)
            left_words = set(words(left))
            if left_words and (len(left_words & set(words(source))) >= 0.5 * len(left_words)
                               or len(left_words & source_words) >= 0.6 * len(left_words)):
                return right
    return line


LEAD_IN = re.compile(r"^(?:(?:better|best|final|revised|refined|corrected)(?:\s+(?:translation|guess|reading|answer))?|more\s+literal(?:ly)?"
                     r"|literal(?:ly)?|more\s+likely(?:\s+intended)?|let's\s+(?:try|use|go\s+with)|translation|answer)\s*:\s*", re.I)


def tidy(text, source_words=frozenset()):
    text = re.sub(r"^\s*\d{1,3}[.)]\s*", "", plain(text))  # "1. The father ..." under a label
    for marker in ("translates to", "->", "→"):
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    text = LEAD_IN.sub("", text.strip())  # "Better: The girl ..."
    text = ALTERNATIVE.split(text, maxsplit=1)[0]
    text = UNCLEAR.sub("", text)
    # One or two bracketed words inside a sentence are part of it, unless they are source words.
    text = OPTIONAL.sub(lambda m: "" if set(words(m[1])) & source_words else m[1], text)
    text = re.sub(r"\(.*?\)", "", text)
    text = REMARK.split(text, maxsplit=1)[0]
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?<=[.?!])\s+[.,;)]+$", "", text)  # "... laro? ." after a bracket was cut
    return text.lstrip("-–—•").strip().strip("\"“”'‘’:").strip()


# --------------------------------------------------------------------------
# Which list
# --------------------------------------------------------------------------

def numbered_lists(lines, n_sentences):
    """Numbered lists as {number: line index}, at most one for each place a list ends.
    When a rules list ("1. Word order ...") runs into the translations below it, both seem to
    end in the same place; the one that starts later is the real list."""
    by_end = {}
    for first, line in enumerate(lines):
        m = NUMBERED.match(line)
        if not (m and int(m.group(1)) == 1):
            continue
        starts, want = {}, 1
        for i in range(first, len(lines)):
            m = NUMBERED.match(lines[i])
            if m and int(m.group(1)) == want:
                starts[want] = i
                want += 1
                if want > n_sentences:
                    break
        by_end[(len(starts), starts[len(starts)])] = starts
    return sorted(by_end.values(), key=lambda s: s[1])


def block_of(lines, starts, number):
    """The lines for one sentence. The last one stops at the next heading."""
    if number + 1 in starts:
        return lines[starts[number]:starts[number + 1]]
    block = lines[starts[number]:starts[number] + 15]
    for i, line in enumerate(block[1:], 1):
        if SECTION_BREAK.match(line) and any(plain(x) for x in block[:i]):
            return block[:i]
    return block


def _overlap(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / len(a | b) if a and b else 0.0


def _is_translation_list(lines, starts, test, answers, earlier):
    """False for a list of grammar rules: most items look like "**Word order:** ...", or the items
    neither restate the test sentences nor resemble the answers already found."""
    numbers = list(starts)
    restated = sum(len(set(words(test["sources"][k - 1])) & set(words(" ".join(block_of(lines, starts, k)))))
                   >= 0.8 * len(set(words(test["sources"][k - 1]))) for k in numbers) / len(numbers)
    headers = sum(bool(RULE_HEADER.match(lines[starts[k]])) for k in numbers) / len(numbers)
    if restated >= 0.5:
        return True
    if headers >= 0.4:
        return False
    if earlier:
        return sum(_overlap(answers[k], earlier[k]) for k in numbers) / len(numbers) >= 0.1
    return True


# --------------------------------------------------------------------------
# Which answer
# --------------------------------------------------------------------------

def candidates(block, source, source_words):
    """Possible answers in one sentence's block, best first. Quotes are read before
    formatting is removed, since some models put the answer in `backticks`."""
    out = []
    # 1. answer labels ("Translation:", "English:", "Invented:" ...); the last one is the final answer
    labels = [i for i, l in enumerate(block) if LABEL.search(plain(l))]
    for i in reversed(labels):
        raw = LABEL.split(unbold(block[i]), maxsplit=1)[-1]
        if not plain(raw):  # the answer is on a following line, after any lead-in ending in ":"
            raw = next((x for x in block[i + 1:i + 6] if plain(x) and not plain(x).endswith(":")), "")
        out += QUOTED.findall(PARENS.sub("", raw)) + [plain(raw)]
    # 2. the last line with an arrow ("<source> -> <answer>", "--> <answer>"), unless it is a
    #    one-word note such as "tik -> is"
    arrows = [l for l in block if ARROW.search(l) and len(words(ARROW.split(plain(l))[0])) != 1]
    if arrows:
        right = ARROW.split(arrows[-1])[-1]
        out += QUOTED.findall(PARENS.sub("", right)) + [plain(right)]
    # 3. bold lines below the numbered line, last first: a model that rethinks its answer repeats it
    bold = [m[1] for m in map(BOLD_LINE.match, block[1:]) if m]
    out += bold[::-1]
    # 4. the numbered line itself: quoted pieces, the line without the source sentence,
    #    then anything in brackets ("1. <conlang> (English)")
    #    ("1. **<source>** *<answer>*" puts the answer in italics)
    header = re.sub(r"^\s*[#>\s]*\**\s*\d{1,3}[.)]\s*", "", block[0])
    bare = PARENS.sub("", header)
    out += QUOTED.findall(bare) + EMPHASIS.findall(bare)
    out += [without_source(plain(header), source, source_words).replace(source, " ")] + PARENS.findall(header)
    # 5. the next lines, then the rest of the block from the end up, but not word notes
    #    such as "* **tismo:** river" or "- The girl = buka"
    rest = [x for x in block[1:] if plain(x) and not GLOSS.match(x)]
    out += [without_source(plain(x), source, source_words) for x in rest[:3] + rest[3:][::-1]]
    return out


def answers_from(lines, starts, test):
    answers = {}
    for k in range(1, len(test["key"]) + 1):
        answers[k] = ""
        if k not in starts:
            continue
        good = []
        for raw in candidates(block_of(lines, starts, k), test["sources"][k - 1], test["source_words"]):
            answer = tidy(raw, test["source_words"])
            ws = words(answer)
            if (ws and not NOT_AN_ANSWER.search(answer)
                    and sum(w in test["source_words"] for w in ws) / len(ws) < 0.6):
                good.append(answer)
        # A single word is a fragment, so it is used only if there is nothing longer.
        answers[k] = next((a for a in good if len(words(a)) > 1), good[0] if good else "")
    return answers


def extract(reply, test):
    """({sentence number: translation}, number of translation lists found, text of each block)."""
    lines, n = reply.splitlines(), len(test["key"])
    lists = numbered_lists(lines, n)
    longest = max((len(s) for s in lists), default=0)
    best, blocks, found = {k: "" for k in range(1, n + 1)}, {}, 0
    for starts in (s for s in lists if len(s) == longest):
        answers = answers_from(lines, starts, test)
        if not _is_translation_list(lines, starts, test, answers, best if found else None):
            continue
        # A later list replaces the answers, unless it gives clearly fewer of them.
        if sum(map(bool, answers.values())) >= 0.9 * sum(map(bool, best.values())):
            best = {k: answers[k] or best[k] for k in answers}  # gaps keep the earlier answer
            blocks = {k: "\n".join(block_of(lines, starts, k)) for k in starts}
            found += 1
    return best, found, blocks
