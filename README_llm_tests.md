# LLM translation tests

Can a model learn the conlang from a parallel story? Each test shows a story in both languages, one sentence pair at a time, then asks the model to translate new sentences. There are two directions:

| Direction | Story shown as | Test sentences in | Answer key |
|---|---|---|---|
| `to_english` | conlang, English, conlang, English ... | the conlang | the original English |
| `to_conlang` | English, conlang, English, conlang ... | English | their conlang translation |

In both, the language being translated from comes first in each pair.

## Running the tests

```
python make_llm_test.py 250       # and 500, 1000: writes both directions' prompts and answer keys
python run_llm_tests.py --dry-run # lists the calls it would send
python run_llm_tests.py           # sends them; replies go to results/<direction>/<size>/
.venv.nosync/bin/python scoring/score.py   # scores every reply; writes scoring/output/
```

`run_llm_tests.py` needs `OPENROUTER_API_KEY` in `.env`. By default it runs both directions and every test size (250, 500, 1000) on every model, once at temperature 0 and five times at temperature 1 (seeds 0-4). Repeat runs at temperature 0 give (nearly) the same reply, so one is enough. Gemma 3 4B, 12B, 27B and GPT-4.1 don't think: 144 calls. Qwen3.5 35B, 122B and 397B run with thinking on and off: 216 calls. `--directions`, `--sizes`, `--models`, `--temperatures`, `--trials` and `--thinking` run a subset.

A call that already has a reply file is skipped, so a stopped run can be started again. Failed calls are not resent unless `--retries` is given, because a call that times out may still be billed. Qwen files are named `<model>_think-<on|off>_t<temperature>_seed<seed>.json`. Twenty of them (1000 story, seed 0, marked `"pilot": true`) come from a pilot with a 64,000 output-token cap, and no explicit thinking budget when thinking was on; one was cut off at exactly 32,000 thinking tokens. `results/pilot_thinking_budget_4000/` holds three replies from a test of the thinking budget; they are not part of the suite.

| File | What it is |
|---|---|
| `make_llm_test.py` | Builds `<size>_llm_test_<direction>_prompt.txt` and `_answer_key.txt` from `story_<size>.txt` and `<size>_story_sentences.txt`, all in `llm_tests/`. |
| `run_llm_tests.py` | Sends the prompts through OpenRouter and saves each reply with its settings, provider, tokens and cost. |
| `scoring/` | Everything that scores the replies, and the scores. See `scoring/README.md`. |

## Choices, and why

These come from pilot runs on Gemma 3 27B translating into English (3 trials per setting):

- **Sentence pairs.** This roughly doubled the score compared with showing the whole story in one language and then the whole story in the other (Jaccard 0.39 against 0.22 on the 1000 test). The pilots showed English first in each pair; the tests now put the language being translated from first.
- **All test sentences in one call.** One call per sentence scored a little higher (0.44 against 0.39) but cost about 30 times as much, because the story is sent again for every sentence.
- **No word-by-word instructions.** Asking the model to give the meaning of each word before translating didn't help, with or without sentence pairs.
- **Pinned providers.** OpenRouter can serve an open model from several companies, some with compressed copies of the model. DeepInfra runs all the Gemma models here (4B and 12B at full precision, 27B at fp8, the best any provider offers) and OpenAI runs GPT-4.1, with no fallback.
- **16,000 output tokens.** Complete replies so far were under 5,000 tokens, but Gemma at temperature 0 sometimes repeats itself until it hits the limit. The translations come before the repetition, so they still count.

## Reading the scores

See `scoring/README.md` for the metrics, how answers are found, and why 100% may be out of reach.
