"""
Send the LLM test prompts to the models through OpenRouter and save every reply.

    python run_llm_tests.py                      # everything: both directions, all sizes, models, temperatures
    python run_llm_tests.py --directions to_conlang --sizes 250 --models gemma-3-27b-it --temperatures 1
    python run_llm_tests.py --dry-run            # list the calls without sending them

Needs OPENROUTER_API_KEY in .env (or in the environment), and the prompts from
make_llm_test.py. Replies go to results/<direction>/<size>/<model>_t<temperature>_seed<seed>.json
with the settings, provider, token counts and cost. A call whose file already
exists is skipped, so an interrupted run picks up where it stopped; delete a file
to run that call again. Score the replies with scoring/score.py.

Settings, from the pilot runs:
- Each call is one user message holding the whole prompt (Gemma 3 has no system role).
- Providers are pinned, so a model is always served the same way: DeepInfra runs the
  Gemma models (4B and 12B at full precision, 27B at fp8, the best any provider
  offers), OpenAI runs GPT-4.1. No fallback to other providers.
- The Gemma 3 models and GPT-4.1 take no reasoning setting on OpenRouter. The Qwen3.5 models
  (Alibaba) run with thinking on (a budget of 32,000 thinking tokens, 48,000 output tokens in all)
  and off (16,000 output tokens); those files are named <model>_think-<on|off>_t<...>_seed<...>.json.
- The GPT-5.4 models run with thinking on (effort medium, 48,000 output tokens) and off (effort none,
  16,000). They take no temperature, so they run once per seed and are saved as t"default". They use
  OpenAI's half-price flex tier; max_price (dollars per million tokens) refuses any dearer endpoint.
- A failed call is not sent again unless --retries is given, since a call that times out may still be
  billed. Run the script again to send only the missing calls. After a failure, that model waits a
  minute before its next call; after 3 failures in a row it stops.
- Temperature 0 runs once: repeat runs give (nearly) the same reply. Above 0, trial k
  uses seed k (0-4), so the trials differ from each other but can be repeated.
- MAX_TOKENS leaves room: the longest complete reply in the pilots was about 5,000
  tokens, and Gemma at temperature 0 sometimes repeats itself until the cap.
"""

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
TESTS = HERE / "llm_tests"  # stories, sentences, prompts and answer keys
RESULTS = HERE / "results"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = {  # OpenRouter model id -> provider routing
    "google/gemma-3-4b-it": {"order": ["deepinfra"], "quantizations": ["bf16"]},
    "google/gemma-3-12b-it": {"order": ["deepinfra"], "quantizations": ["bf16"]},
    "google/gemma-3-27b-it": {"order": ["deepinfra"], "quantizations": ["fp8"]},
    "openai/gpt-4.1": {"order": ["openai"]},
    "qwen/qwen3.5-35b-a3b": {"order": ["alibaba"]},
    "qwen/qwen3.5-122b-a10b": {"order": ["alibaba"]},
    "qwen/qwen3.5-397b-a17b": {"order": ["alibaba"]},
    "openai/gpt-5.4-nano": {"order": ["openai/flex"], "max_price": {"prompt": 0.12, "completion": 0.75}},
    "openai/gpt-5.4-mini": {"order": ["openai/flex"], "max_price": {"prompt": 0.45, "completion": 2.7}},
    "openai/gpt-5.4": {"order": ["openai/flex"], "max_price": {"prompt": 1.5, "completion": 9}},
}
THINKING_SETTINGS = {  # model id prefix -> settings with thinking on and off
    "qwen/": {"on": {"max_tokens": 48000, "reasoning": {"max_tokens": 32000}},
              "off": {"max_tokens": 16000, "reasoning": {"enabled": False}}},
    "openai/gpt-5.4": {"on": {"max_tokens": 48000, "reasoning": {"effort": "medium"}},
                       "off": {"max_tokens": 16000, "reasoning": {"effort": "none"}}},
}
NO_TEMPERATURE = ("openai/gpt-5.4",)  # model id prefixes
DIRECTIONS = ("to_english", "to_conlang")
SIZES = ("250", "500", "1000")
TEMPERATURES = (0, 1)
TRIALS = 5
MAX_TOKENS = 16000
PARALLEL_CALLS = {"qwen/qwen3.5-397b-a17b": 1}  # per model; Alibaba refused some 397B calls at 2 at once
DEFAULT_PARALLEL_CALLS = 4
TIMEOUT = 3600  # seconds; long thinking replies take many minutes
FAILURE_PAUSE, MAX_FAILURES = 60, 3


def api_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = HERE / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("OPENROUTER_API_KEY is not set: add it to .env")


def thinking_settings(model):
    """{"on": {...}, "off": {...}} for a model that can think, {} for one that can't."""
    return next((v for prefix, v in THINKING_SETTINGS.items() if model.startswith(prefix)), {})


def short(model):
    return model.split("/", 1)[1]


def prompt_path(direction, size):
    return TESTS / f"{size}_llm_test_{direction}_prompt.txt"


def result_path(direction, size, model, temperature, seed, thinking=None):
    mode = f"_think-{thinking}" if thinking else ""
    return RESULTS / direction / size / f"{short(model)}{mode}_t{temperature}_seed{seed}.json"


def run_one(key, retries, direction, size, model, temperature, seed, thinking=None):
    """Send one prompt and save the reply. Returns (succeeded, message)."""
    prompt = prompt_path(direction, size).read_text(encoding="utf-8")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "provider": {**MODELS[model], "allow_fallbacks": False, "require_parameters": True},
        **thinking_settings(model).get(thinking, {}),
    }
    if temperature != "default":
        body["temperature"] = temperature
    error = None
    for attempt in range(retries + 1):
        start = time.time()
        try:
            r = requests.post(API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=TIMEOUT)
            reply = r.json()
        except (requests.RequestException, ValueError) as e:
            error = str(e)
        else:
            if r.status_code == 200 and reply.get("choices"):
                record = {
                    "direction": direction, "size": size, "model": model, "temperature": temperature, "seed": seed,
                    "thinking": thinking,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "settings": {k: v for k, v in body.items() if k != "messages"},
                    "provider": reply.get("provider"),
                    "finish_reason": reply["choices"][0].get("finish_reason"),
                    "usage": reply.get("usage"),
                    "cost_usd": (reply.get("usage") or {}).get("cost"),
                    "seconds": round(time.time() - start, 1),
                    "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "reply": reply["choices"][0]["message"]["content"],
                    "response": reply,
                }
                path = result_path(direction, size, model, temperature, seed, thinking)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                return True, (f"{path.relative_to(HERE)}: {record['finish_reason']}, "
                              f"{record['usage']['completion_tokens']} tokens, ${record['cost_usd'] or 0:.5f}")
            error = f"HTTP {r.status_code}: {reply.get('error')}"
        if attempt < retries:
            time.sleep(5 * 2 ** attempt)
    mode = f" think-{thinking}" if thinking else ""
    return False, f"FAILED {direction} {size} {model}{mode} t{temperature} seed{seed}: {error}"


def run_model(key, retries, model, jobs):
    """Send one model's calls, a few at a time, pausing after a failure and stopping after
    MAX_FAILURES in a row (so a refused model doesn't burn through its whole list)."""
    lock, queue, failures = threading.Lock(), list(jobs), 0

    def worker():
        nonlocal failures
        while True:
            with lock:
                if not queue or failures >= MAX_FAILURES:
                    return
                job = queue.pop(0)
            ok, message = run_one(key, retries, *job)
            print(message, flush=True)
            with lock:
                failures = 0 if ok else failures + 1
            if not ok:
                time.sleep(FAILURE_PAUSE)

    workers = [threading.Thread(target=worker) for _ in range(PARALLEL_CALLS.get(model, DEFAULT_PARALLEL_CALLS))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if queue:
        print(f"STOPPED {short(model)} after {MAX_FAILURES} failures in a row: {len(queue)} calls not sent", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directions", nargs="+", default=DIRECTIONS, choices=DIRECTIONS)
    parser.add_argument("--sizes", nargs="+", default=SIZES)
    parser.add_argument("--models", nargs="+", default=[short(m) for m in MODELS],
                        help="short names, e.g. gemma-3-27b-it gpt-4.1")
    parser.add_argument("--temperatures", nargs="+", type=float, default=TEMPERATURES)
    parser.add_argument("--trials", type=int, default=TRIALS,
                        help="trials per setting above temperature 0 (temperature 0 always runs once)")
    parser.add_argument("--thinking", nargs="+", default=("on", "off"), choices=("on", "off"),
                        help="thinking modes for the Qwen and GPT-5.4 models")
    parser.add_argument("--retries", type=int, default=0, help="times to resend a failed call (default 0)")
    parser.add_argument("--dry-run", action="store_true", help="list the calls that would be sent")
    args = parser.parse_args()

    models = [m for m in MODELS if short(m) in args.models]
    unknown = set(args.models) - {short(m) for m in models}
    if unknown:
        raise SystemExit(f"unknown model(s): {', '.join(sorted(unknown))}")
    temperatures = [int(t) if float(t).is_integer() else t for t in args.temperatures]
    for direction in args.directions:
        for size in args.sizes:
            if not prompt_path(direction, size).exists():
                raise SystemExit(f"{prompt_path(direction, size).name} is missing: run python make_llm_test.py {size}")

    # Temperature 0 gives (nearly) the same reply every time, so it runs once.
    jobs = [(direction, size, model, t, seed, thinking) for direction in args.directions for size in args.sizes
            for model in models for thinking in (args.thinking if thinking_settings(model) else [None])
            for t in (["default"] if model.startswith(NO_TEMPERATURE) else temperatures) for seed in range(1 if t == 0 else args.trials)]
    todo = [j for j in jobs if not result_path(*j).exists()]
    print(f"{len(jobs)} calls planned, {len(jobs) - len(todo)} already done, {len(todo)} to send")
    if args.dry_run:
        for job in todo:
            print("  would send:", *job)
        return

    key = api_key()
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        for future in as_completed([pool.submit(run_model, key, args.retries, m, [j for j in todo if j[2] == m])
                                    for m in models]):
            future.result()


if __name__ == "__main__":
    main()
