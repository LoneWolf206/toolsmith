import re
from pathlib import Path

import pandas as pd

from llm import chat

LOG_DIR = Path("logs")


def describe_df(df, n_sample=8, n_values=12):
    lines = [f"Shape: {df.shape[0]} rows x {df.shape[1]} columns", ""]
    for col in df.columns:
        s = df[col]
        lines.append(f"Column '{col}' | dtype={s.dtype} | "
                     f"nulls={s.isna().sum()} | unique={s.nunique()}")
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            vc = s.value_counts()
            if len(vc) <= n_values:
                lines.append(f"  all values: {[repr(v) for v in vc.index]}")
            else:
                lines.append(f"  most common: {[repr(v) for v in vc.head(n_values // 2).index]}")
                lines.append(f"  least common: {[repr(v) for v in vc.tail(n_values // 2).index]}")
    lines.append("")
    lines.append("Random sample rows:")
    lines.append(df.sample(n_sample, random_state=0).to_string())
    return "\n".join(lines)


SYSTEM = """You are an expert data cleaner. You will see a summary of a messy pandas DataFrame.
Write a Python function `clean(df)` that returns a cleaned DataFrame.

Rules:
- Return the SAME number of rows, in the SAME order, with the SAME columns. Never drop rows.
- Do not modify values that are already correct.
- Date columns must become pandas datetime64.
- Values that are really missing must become NaN.
- Use only pandas, numpy and the Python standard library.
- Keep the code concise (under 80 lines).
- Put reusable logic in separate TOP-LEVEL helper functions (not nested inside clean), each with a
  one-line docstring. Write helpers to be general (take a Series or value, not hardcoded column names),
  so they could be reused on other datasets.
- Values in the summary are shown using Python repr(); quotes and Timestamp(...) are display only, not part of the data.
- Reply with exactly one ```python code block containing the imports, helpers and clean(). No explanation."""


def extract_code(reply):
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply or "", re.DOTALL)
    return match.group(1) if match else ""


def save_log(run_name, attempt, reply, err):
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{run_name}_attempt{attempt}.txt"
    path.write_text(f"=== REPLY ===\n{reply}\n\n=== ERROR ===\n{err}\n", encoding="utf-8")


def run_agent(messy, run_name="run", max_attempts=3, library=None, return_code=False):
    """Ask for code, run it, feed errors back.
    Returns (out_df, attempts_used, error), plus the final code if return_code=True."""
    from sandbox import run_code

    lib_text = library.prompt_block() if library else ""
    lib_source = library.all_source() if library else ""

    intro = f"Environment: pandas {pd.__version__}\n\n"
    if lib_text:
        intro += lib_text + "\n\n"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": intro + describe_df(messy)},
    ]
    err, code = None, ""
    for attempt in range(1, max_attempts + 1):
        reply = chat(messages)
        code = extract_code(reply)

        if not code:
            err = "No complete ```python code block found (reply may have been cut off)."
            feedback = ("Your reply did not contain a complete ```python code block. "
                        "It was probably too long and got cut off. "
                        "Write SHORTER code and reply with only the code block.")
        else:
            out, err = run_code(code, messy, lib_source)
            if not err:
                save_log(run_name, attempt, reply, "none")
                return (out, attempt, None, code) if return_code else (out, attempt, None)
            feedback = (f"Your code failed with this error:\n{err[-1500:]}\n"
                        "Fix it and reply with the full corrected code.")

        save_log(run_name, attempt, reply, err)
        print(f"Attempt {attempt} failed: {err[-300:]}\n")
        short_reply = f"```python\n{code}```" if code else "(reply was cut off)"
        messages.append({"role": "assistant", "content": short_reply})
        messages.append({"role": "user", "content": feedback})

    return (None, max_attempts, err, code) if return_code else (None, max_attempts, err)