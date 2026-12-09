import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# API keys: kept OUTSIDE the project folder, in C:\Users\<you>\.tooklit_secrets\.env,
# so they never get committed and tools that can read the project folder can't see them.
load_dotenv(Path.home() / ".tooklit_secrets" / ".env")
load_dotenv()          # fallback: a .env in the project folder, if one still exists

# ===== THE SWITCH =====
# Default is ollama. Override for one run without editing this file, e.g. in PowerShell:
#   $env:LLM_PROVIDER = "cerebras"; python run_baseline.py
PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")     # "ollama", "groq" or "cerebras"
# ======================

OLLAMA_MODEL = "qwen3.5:9b"
# Thinking mode for the local model: off by default (fast, what all results so far used).
# Turn on for one run in PowerShell:  $env:OLLAMA_THINK = "1"
OLLAMA_THINK = os.environ.get("OLLAMA_THINK", "0") == "1"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BIG_MODEL = "openai/gpt-oss-120b"
CEREBRAS_MODEL = os.environ.get("CEREBRAS_MODEL", "gpt-oss-120b")

# OpenAI-compatible hosted providers: base URL, API-key variable, default model
HOSTED = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", GROQ_MODEL),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", CEREBRAS_MODEL),
}


def _chat_ollama(messages, model, temperature, max_tokens):
    import ollama
    resp = ollama.chat(
        model=model,
        messages=messages,
        think=OLLAMA_THINK,
        options={
            "temperature": temperature,
            # thinking needs far more room: it counts toward both limits
            "num_ctx": 12288 if OLLAMA_THINK else 8192,
            "num_predict": max(max_tokens, 8000) if OLLAMA_THINK else max_tokens,
            "seed": 0,
        },
    )
    thought = len(getattr(resp.message, "thinking", None) or "")
    print(f"[ollama] done: {resp.done_reason} | in: {resp.prompt_eval_count} "
          f"| out: {resp.eval_count} tokens" + (f" | thinking: {thought} chars" if OLLAMA_THINK else ""))
    return resp.message.content


def _client(provider):
    from openai import OpenAI
    base_url, key_var, _ = HOSTED[provider]
    key = os.environ.get(key_var)
    if not key:
        raise RuntimeError(f"{key_var} is missing: add it to your .env file")
    return OpenAI(base_url=base_url, api_key=key)


def _chat_hosted(provider, messages, model, temperature, max_tokens):
    from openai import BadRequestError, RateLimitError
    client = _client(provider)
    extra = {"reasoning_effort": "low"}            # gpt-oss: don't think for thousands of tokens
    for wait in [0, 15, 30, 60, 60, 120]:          # free tiers have tight per-minute limits
        if wait:
            print(f"[{provider}] rate limited, waiting {wait}s...")
            time.sleep(wait)
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, **extra,
            )
            print(f"[{provider}] done: {resp.choices[0].finish_reason} "
                  f"| tokens: {resp.usage.total_tokens}")
            return resp.choices[0].message.content
        except RateLimitError:
            continue
        except BadRequestError as e:
            if extra and "reasoning" in str(e).lower():
                extra = {}                          # provider doesn't accept the setting
                continue
            raise
    raise RuntimeError(f"[{provider}] still rate limited after retries")


def chat(messages, model=None, temperature=0.0, max_tokens=4000):
    if PROVIDER == "ollama":
        return _chat_ollama(messages, model or OLLAMA_MODEL, temperature, max_tokens)
    return _chat_hosted(PROVIDER, messages, model or HOSTED[PROVIDER][2], temperature, max_tokens)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "models":     # python llm.py models
        if PROVIDER == "ollama":
            print("Run: ollama list")
        else:
            for m in _client(PROVIDER).models.list().data:
                print(m.id)
    else:
        print(f"Provider: {PROVIDER}")
        print(chat([{"role": "user", "content": "Say hi in 3 words."}]))
