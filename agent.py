import re

import pandas as pd

from llm import chat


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
- Use only pandas and numpy.
- Values in the summary are shown using Python repr(); quotes and Timestamp(...) are display only, not part of the data.
- Reply with exactly one ```python code block containing the function and its imports. No explanation."""


def extract_code(reply):
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply or "", re.DOTALL)
    return match.group(1) if match else ""


def run_agent(messy, max_attempts=3):
    """Ask for code, run it, feed errors back. Returns (out_df, attempts_used, error)."""
    from sandbox import run_code

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Environment: pandas {pd.__version__}\n\n" + describe_df(messy)},
    ]
    err = None
    for attempt in range(1, max_attempts + 1):
        reply = chat(messages)
        code = extract_code(reply)
        out, err = run_code(code, messy)
        if not err:
            return out, attempt, None
        print(f"Attempt {attempt} failed:\n{err[-500:]}\n")
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user",
                         "content": f"Your code failed with this error:\n{err}\n"
                                    "Fix it and reply with the full corrected code."})
    return None, max_attempts, err


if __name__ == "__main__":
    from corrupt import load_clean, make_task
    from score import build_expected, score

    clean_df = load_clean()
    plan = [("dates", "Order Date", 0.2),
            ("category_typos", "City", 0.2),
            ("missing_sentinel", "Sales", 0.1)]
    messy, manifests = make_task(clean_df, plan, seed=42)

    out, attempts, err = run_agent(messy)
    if err:
        print("All attempts failed.")
    else:
        expected = build_expected(clean_df, manifests)
        print(f"Succeeded on attempt {attempts}:", score(expected, out, manifests))