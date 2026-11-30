# Model calls

540 calls: 2 directions × 3 story sizes × models, thinking modes and runs below. Every call is saved in `results/` with its settings, provider, token counts, cost and full response.

## Setup

- **Access:** OpenRouter chat completions API, 27 Nov 2026 (Gemma 3, GPT-4.1) and 29 Nov 2026 (Qwen3.5, GPT-5.4). Provider pinned, no fallback to other providers.
- **Prompt:** one user message, no system prompt, no tools. It holds the story as sentence pairs (source language first), then all test sentences. The same prompt goes to every model.
- **Story sizes (pairs shown / sentences tested):** 250: 25 / 15; 500: 53 / 30; 1000: 96 / 60.
- **Directions:** conlang to English and English to conlang. Conlang translations use a fixed seed (0).
- **Sampling:** only the temperature, seed and output cap below were set, plus the thinking settings where listed. Everything else is the provider's default.
- **Seeds:** temperature 0: 1 run (seed 0). Temperature 1: 5 runs (seeds 0-4). Repeatability under the same seed was not tested.

## Models

| Model (OpenRouter ID) | Host | Precision | Temperature | Thinking | Output cap (tokens) | Runs per test |
|---|---|---|---|---|---|---|
| google/gemma-3-4b-it | DeepInfra | bf16 | 0, 1 | not available | 16,000 | 1 + 5 |
| google/gemma-3-12b-it | DeepInfra | bf16 | 0, 1 | not available | 16,000 | 1 + 5 |
| google/gemma-3-27b-it | DeepInfra | fp8 | 0, 1 | not available | 16,000 | 1 + 5 |
| openai/gpt-4.1 | OpenAI | not published | 0, 1 | not available | 16,000 | 1 + 5 |
| qwen/qwen3.5-35b-a3b | Alibaba | not published | 0, 1 | on / off | 48,000 / 16,000 | 1 + 5 per mode |
| qwen/qwen3.5-122b-a10b | Alibaba | not published | 0, 1 | on / off | 48,000 / 16,000 | 1 + 5 per mode |
| qwen/qwen3.5-397b-a17b | Alibaba | not published | 0, 1 | on / off | 48,000 / 16,000 | 1 + 5 per mode |
| openai/gpt-5.4-nano | OpenAI (flex) | not published | not accepted | on / off | 48,000 / 16,000 | 5 per mode |
| openai/gpt-5.4-mini | OpenAI (flex) | not published | not accepted | on / off | 48,000 / 16,000 | 5 per mode |
| openai/gpt-5.4 | OpenAI (flex) | not published | not accepted | on / off | 48,000 / 16,000 | 5 per mode |

- **Thinking settings:** Qwen: on = 32,000-token thinking budget, off = reasoning disabled. GPT-5.4: on = effort `medium`, off = effort `none`. GPT-5.4 takes an effort level, not a token budget. The output cap includes thinking tokens.
- **Dated versions OpenRouter listed on 29 Nov 2026:** gpt-4.1-2025-04-14; gpt-5.4-20260305; gpt-5.4-mini-20260317 and gpt-5.4-nano-20260317; qwen3.5-35b-a3b-20260224, qwen3.5-122b-a10b-20260224 and qwen3.5-397b-a17b-20260216. None listed for Gemma.
- **GPT-5.4:** no temperature was sent; runs differ by seed (0-4) only.

## Deviations

- **Prompt layout chosen on test data:** sentence pairs were picked in Gemma 27B pilots into English on the 1000 story, using the same test sentences.
- **Pilot replies in the Qwen results:** 20 calls (1000 story, seed 0; marked `"pilot": true`) had a 64,000 output cap and, with thinking on, no explicit budget. One 35B thinking-on call stopped thinking at exactly 32,000 tokens; one 35B thinking-off reply (42,726 tokens) exceeded the later 16,000 cap.
- **Refused calls:** some Qwen 397B calls were refused as rate-limited (HTTP 429) and resent unchanged until each succeeded. One resent call was cancelled before its reply was received, then sent again later.
- **Hit the output cap (7 of 540):** GPT-4.1, temperature 0, 500 story (both directions); Gemma 27B, temperature 0, 500 to English; Gemma 4B, temperature 1, 1000 to English (seeds 3 and 4); Qwen 35B thinking off, to conlang (250, temperature 0; 1000, temperature 1, seed 4).
- **Used the whole thinking budget:** Qwen 35B (1000 to conlang, the pilot call above) and Qwen 122B (500 to English), both at temperature 0. Both still answered.
- **Service tier:** GPT-5.4 used OpenAI's flex tier. DeepInfra served 5 Gemma 4B calls on its priority tier.
- **Thinking off is not a no-reasoning condition for Qwen:** its replies often work through the problem in the written answer (mean output 5,000-10,200 tokens by model, against 640-1,010 for GPT-5.4 off).

## Cost and tokens

| Model | Calls | Cost (USD) | Mean output tokens (including thinking) |
|---|---|---|---|
| Gemma 3 4B / 12B / 27B | 36 each | 0.01 / 0.01 / 0.02 | 2,421 / 1,710 / 1,404 |
| GPT-4.1 | 36 | 1.11 | 3,556 |
| Qwen3.5 35B on / off | 36 / 36 | 0.90 / 0.49 | 18,931 / 10,161 |
| Qwen3.5 122B on / off | 36 / 36 | 1.30 / 0.51 | 17,041 / 6,426 |
| Qwen3.5 397B on / off | 36 / 36 | 1.55 / 0.46 | 17,942 / 5,005 |
| GPT-5.4 nano on / off | 30 / 30 | 0.35 / 0.02 | 18,545 / 1,007 |
| GPT-5.4 mini on / off | 30 / 30 | 1.46 / 0.05 | 21,441 / 641 |
| GPT-5.4 on / off | 30 / 30 | 4.42 / 0.21 | 19,474 / 758 |

Total: $12.88 for the 540 calls, excluding earlier pilots and the Qwen thinking-budget test. Prompts are 1,113-4,643 tokens.
