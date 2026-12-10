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


def explain_error(err):
    """Turn cryptic failures into messages a small model can act on."""
    if err.strip() == "timeout":
        return ("Your code was too slow and was stopped after 60 seconds. The data has about "
                "10,000 rows, so avoid calling expensive functions once per row. Compute each "
                "result once per UNIQUE value (e.g. build a dict from series.unique()) and then "
                "apply it with series.map(that_dict).")
    if "KeyError: 'clean'" in err:
        return ("Your code did not define a top-level function named exactly clean(df). "
                "Your main function must be called clean and take the DataFrame as its argument.")
    return err[-1500:]


def run_agent(messy, run_name="run", max_attempts=3, library=None, return_code=False,
              extra_system="", refine_fn=None, refine_rounds=0, return_all_codes=False):
    """Ask for code, run it, feed errors back.
    Returns (out_df, attempts_used, error), plus the final code if return_code=True.

    Training-only extras (the test setup never uses them):
      extra_system     text appended to the system prompt
      refine_fn        refine_fn(out_df) -> (score, feedback_text) using the answer key
      refine_rounds    after a success, show the feedback and ask for an improved version
      return_all_codes also return every successful code version (for helper extraction)
    """
    from sandbox import run_code

    lib_text = library.prompt_block() if library else ""
    lib_source = library.all_source() if library else ""

    intro = f"Environment: pandas {pd.__version__}\n\n"
    if lib_text:
        intro += lib_text + "\n\n"
    messages = [
        {"role": "system", "content": SYSTEM + extra_system},
        {"role": "user", "content": intro + describe_df(messy)},
    ]

    def result(out, attempt, err, code, all_codes):
        r = (out, attempt, err)
        if return_code:
            r += (code,)
        if return_all_codes:
            r += (all_codes,)
        return r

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
                all_codes = [code]
                if refine_fn and refine_rounds > 0:
                    out, code, all_codes = _refine(messages, code, out, messy, lib_source,
                                                   refine_fn, refine_rounds, run_name)
                return result(out, attempt, None, code, all_codes)
            feedback = (f"Your code failed with this error:\n{explain_error(err)}\n"
                        "Fix it and reply with the full corrected code.")

        save_log(run_name, attempt, reply, err)
        print(f"Attempt {attempt} failed: {err[-300:]}\n")
        short_reply = f"```python\n{code}```" if code else "(reply was cut off)"
        messages.append({"role": "assistant", "content": short_reply})
        messages.append({"role": "user", "content": feedback})

    return result(None, max_attempts, err, code, [])


def _refine(messages, code, out, messy, lib_source, refine_fn, rounds, run_name):
    """Training only: show the score, ask for a better version, keep the best one."""
    from sandbox import run_code
    best_out, best_code = out, code
    best_score, _ = refine_fn(out)
    all_codes = [code]
    messages = messages + [{"role": "assistant", "content": f"```python\n{code}```"}]
    current_out = out
    for r in range(1, rounds + 1):
        _, fb = refine_fn(current_out)
        messages.append({"role": "user", "content": fb})
        reply = chat(messages)
        new_code = extract_code(reply)
        if not new_code:
            break
        new_out, err = run_code(new_code, messy, lib_source)
        save_log(run_name, f"refine{r}", reply, err or "none")
        messages.append({"role": "assistant", "content": f"```python\n{new_code}```"})
        if err:
            print(f"   refine {r}: code failed")
            messages.append({"role": "user", "content": f"That version failed with:\n{explain_error(err)[-800:]}"})
            continue
        all_codes.append(new_code)
        current_out = new_out
        new_score, _ = refine_fn(new_out)
        print(f"   refine {r}: score {best_score:.3f} -> {new_score:.3f}")
        if new_score > best_score:
            best_out, best_code, best_score = new_out, new_code, new_score
    return best_out, best_code, all_codes
