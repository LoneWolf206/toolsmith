import os
import time

from dotenv import load_dotenv

load_dotenv()

# ===== THE SWITCH =====
PROVIDER = "ollama"          # "ollama" or "groq"
# ======================

OLLAMA_MODEL = "qwen3.5:9b"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_BIG_MODEL = "openai/gpt-oss-120b"


def _chat_ollama(messages, model, temperature, max_tokens):
    import ollama
    resp = ollama.chat(
        model=model,
        messages=messages,
        think=False,
        options={
            "temperature": temperature,
            "num_ctx": 8192,          # context window: prompt + history + answer
            "num_predict": max_tokens,
            "seed": 0,
        },
    )
    print(f"[ollama] done: {resp.done_reason} | in: {resp.prompt_eval_count} "
          f"| out: {resp.eval_count} tokens")
    return resp.message.content


def _chat_groq(messages, model, temperature, max_tokens):
    from openai import OpenAI, RateLimitError
    client = OpenAI(base_url="https://api.groq.com/openai/v1",
                    api_key=os.environ.get("GROQ_API_KEY"))
    for wait in [0, 30, 60]:
        if wait:
            print(f"Rate limited, waiting {wait}s...")
            time.sleep(wait)
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, reasoning_effort="low",
            )
            print(f"[groq] done: {resp.choices[0].finish_reason} "
                  f"| tokens: {resp.usage.total_tokens}")
            return resp.choices[0].message.content
        except RateLimitError:
            continue
    raise RuntimeError("Still rate limited after retries")


def chat(messages, model=None, temperature=0.0, max_tokens=4000):
    if PROVIDER == "ollama":
        return _chat_ollama(messages, model or OLLAMA_MODEL, temperature, max_tokens)
    return _chat_groq(messages, model or GROQ_MODEL, temperature, max_tokens)


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Say hi in 3 words."}]))