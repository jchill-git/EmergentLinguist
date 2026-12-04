# Scoring

Everything that scores the model replies is in this folder. It reads the replies in `results/` and the tests in `llm_tests/`, changes neither, and makes no API calls.

```
.venv.nosync/bin/python scoring/score.py          # scores everything, writes scoring/output/
.venv.nosync/bin/python scoring/test_scoring.py   # checks the scorer
```

## The three skills (into the conlang)

Each measures one skill and ignores the other two.

| Skill | Column | What it measures | Baseline |
|---|---|---|---|
| Roots | `root_f1` | Right word roots, whatever their endings and order. | Another test sentence's key. |
| Word order | `word_order_tau` | Kendall's tau: of the pairs of right roots, are they in the same order as in the key? 1 = all the same, 0 = random, -1 = all reversed. Only roots found once in both are compared. | The right roots in the order of the English sentence. |
| Word form | `form_on_right_roots` | Of the key's words whose root is right, the share written exactly as in the key. Also scored into English. | The right roots, each in its most common form in the story. |
| Grammar | `affix_on_right_roots` | F1 of the prefixes and endings on the words whose root is right. | The right roots, each in its most common form in the story. |

**Into English:** roots, word order and word form are scored too, on the same roots: each English word is reduced to its dictionary form and then to its conlang word (`english.py`). Words the conlang spells as affixes (a, the, 's, of, in ..., and his/her before a noun) are left out, and he, she, it and they share a root. Where the conlang leaves the answer open (tense, he/she/it, active or passive), word form and word order can lose points for it. Word order's baseline is the right roots in the order of the source sentence. Grammar is not scored into English.

Word order, word form and grammar are pooled: all pairs (or affixes) of a test count together, instead of averaging sentence scores. In `summary.csv` they are pooled over all the runs of a setting, and `_min` and `_max` are single runs. A score with nothing to compare is blank.

**Read them with their coverage and baseline.** Both cover only the roots a model got right. `word_order_coverage` is the share of the key's root pairs that could be compared, and `affix_coverage` the share of the key's words with affixes whose root was right. Don't rank models with low coverage: what is left is a small, easy part of the test. The `_baseline` columns show what each skill scores without learning it. The raw counts for every answer are in `answers.csv` (explained in `metrics.py`, `counts`).

## Other metrics

Each answer is compared with the answer key and the scores are averaged over the sentences. 1 is a perfect score and higher is better, except for word error rate (0 is perfect).

| Column | Direction | What it measures |
|---|---|---|
| `jaccard` | both | Distinct words shared / distinct words in either. Ignores word order. The metric used before. |
| `chrf` | both | Overlap of letter sequences (1-6 letters), so near-misses get part credit (`kelmi` for `xeakelmiph`). Same as sacreBLEU's sentence chrF2. |
| `exact` | both | 1 if every word is right and in the right order. |
| `word_error_rate` | both | Words to add, drop or swap / words in the key. **Lower is better**; can be over 1. |
| `affix_f1` | to conlang | Right prefixes and endings in the sentence, whatever word they are on. Partly measures vocabulary; for grammar use `affix_on_right_roots`. |
| `meaning` | to English | Similarity of meaning, from a sentence-embedding model (all-MiniLM-L6-v2) that runs on this computer from its cached copy. Can overrate sentences on the same topic. |

Compare these (and `root_f1`) with `floors.csv`: the score for answering every sentence with a different test sentence's correct answer. The floor is high for `affix_f1` (about 0.3), because common endings match by chance.

## How answers are found (`extract.py`)

- Models number their answers, so the reply is searched for a full numbered list. If there are several, the **last** is used: the model's final answer. Lists of grammar rules are skipped.
- Within a sentence, the last labelled, arrowed or bold answer is used. Notes (`Literal: ...`, `[unclear: fak]`, bracketed remarks, "Wait, ...") are cut off. One or two bracketed words inside a sentence ("gave (her) a key") are kept.
- A missing answer scores 0 (1 for word error rate) and is counted in `missing` and `missing_rate`. An answer that is only "[unclear]", or that is still in the source language, counts as missing.

Known limit: when a model changes its mind partway through a paragraph, its earlier wording may be used. In two hand checks, 98 of 100 answers (before two fixes that came from that check) and 59 of 60 (all from Gemma 4B and Qwen with thinking off, the hardest to read) were the model's final answer. `output/review.csv` has 100 answers to check next to the text they came from.

## No adjustments

The metrics are not adjusted for what the conlang can't express. Each sentence has one right answer, the key. Capitals and punctuation are ignored, and nothing else (`meaning` compares the sentences as written). So 100% can be out of reach: into English, the conlang doesn't show tense, he/she/it, a/an, or active against passive, and into the conlang the clause order of a causative sentence is random. These limits are the same for every model.

## Roots and affixes (`segment.py`)

The written conlang has no dashes, so words are split by finding the affixes that leave a known root. This recovers all 460 words in the stories and keys exactly. If no split leaves a known root, the word is made up or misspelled: the longest well-formed affixes are taken off and the rest is an unknown root.

## Figures

```
.venv.nosync/bin/python scoring/plots/make_all.py                          # every figure, 1000-word story
.venv.nosync/bin/python scoring/plots/fig1_model_size.py --size 500        # one figure, another story (figures 1, 2, 4)
```

Run `score.py` first. Each figure is saved to `output/figures/` as PNG, PDF and a CSV of the numbers drawn. Needs `matplotlib`.

| Figure | What it shows |
|---|---|
| `fig1_model_size_total`, `fig1_model_size_total_linear` | Scores by total parameters, with a log-scaled and a linear x-axis. The linear version is into the conlang only: chrF and the three skills. Gemma and Qwen only: GPT sizes aren't published. The log-scaled version has a row for each direction, with the same four metrics: chrF, roots, word order and exact word form. Sizes are in `plots/model_sizes.csv`. |
| `fig2_thinking` | Roots, word order and exact word form with thinking off and on, with a row for each direction. Bold changes have a 95% interval that leaves out 0; with 36 comparisons, one or two can do so by chance. |
| `fig3_story_size` | Overall score (chrF) by story size, in both directions. Each size is a different story with different test sentences. |
| `fig4_directions` | chrF into English against chrF into the conlang. Label positions are set by hand for the 1000-word story. |

Figures 1, 3 and 4 show models without thinking: thinking off, or no thinking mode (Gemma). Figure 2 compares the two modes. GPT-4.1 is left out of every figure. Only the settings with five runs are drawn (temperature 1, or GPT-5.4's default). The 95% intervals come from resampling the test sentences, so they show how much a score depends on which sentences were tested, not on which runs came up.

## Files

| File | What it is |
|---|---|
| `score.py` | Runs everything. |
| `extract.py`, `test_sets.py`, `segment.py`, `metrics.py`, `baselines.py` | Finding answers, loading tests, splitting words, the metrics, the baselines. |
| `plots/` | The figure scripts; `common.py` has the data, the intervals and the look. |
| `make_reference_data.py` | Rebuilds `data/conlang_words.tsv`. Run it if the pipeline, lexicon or tests change; it stops if the pipeline no longer gives the answer keys. |
| `output/summary.csv` | One row per direction, size, model, thinking mode and temperature: score, lowest and highest run for each metric, and the baselines. |
| `output/scores.csv` | One row per call. `pilot` marks the 20 pilot replies. |
| `output/answers.csv` | Every answer with its scores. |
| `output/floors.csv`, `output/review.csv` | Floors; answers to check by hand. |
| `old/` | The first scorer and its output (144 calls, Jaccard only), kept for reference. The script no longer runs from here. |

Temperature 0 has one run, temperature 1 and the GPT-5.4 default have five, so they are separate rows.
