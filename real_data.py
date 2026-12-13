"""Real-error benchmarks (Raha/Baran): load, split, make tasks, score.

Each dataset is one dirty table plus its hand-cleaned version. To get many paired test
tasks (like the 60 Superstore tasks), the rows are split once into a TRAIN half and a
TEST half, and each task is a random sample of rows from one half.

    task seed s, split "test"  -> rng(s) picks ROWS_PER_TASK rows from the test half
    task seed s, split "train" -> same, from the train half (for training a library)

Scoring compares the agent's output with clean.csv cell by cell:
    repair = share of erroneous cells (dirty != clean) that now match clean
    damage = share of correct cells (dirty == clean) that no longer match clean
Values are compared as text, except that numbers are compared as numbers
('12' == 12.0 == '12.0') and every kind of missing (NaN, None, '') counts as the same.
Some datasets write missing as a word (Hospital uses 'empty' in both dirty and clean, and it
is never part of an error), so that word also counts as missing for that dataset.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data") / "real"
ROWS_PER_TASK = {"hospital": 300, "beers": 400}
SPLIT_SEED = 0
MISSING_TOKENS = {"hospital": {"empty"}}     # dataset's own word for a missing value

# Same for baseline and library runs. The Superstore prompt asks for datetime64 and NaN;
# these files were loaded as plain text, so we say so.
REAL_NOTE = """

IMPORTANT, this dataset overrides two rules above:
- Every column was loaded as TEXT (strings). Do NOT convert columns to datetime64, and do NOT
  turn placeholders for missing values into NaN; keep them exactly as they appear.
- Fix only values that are wrong. Keep correct values EXACTLY as they are
  (same case, same spelling, same number format, same symbols like %).
- Be careful with blanket replacements across all columns: a fix must not change correct values."""


def load_pair(name):
    """Return (dirty, clean) as all-string DataFrames with the dirty file's column names."""
    dirty = pd.read_csv(DATA / name / "dirty.csv", dtype=str, keep_default_na=False)
    clean = pd.read_csv(DATA / name / "clean.csv", dtype=str, keep_default_na=False)
    assert dirty.shape == clean.shape, f"{name}: dirty {dirty.shape} vs clean {clean.shape}"
    clean.columns = dirty.columns            # the two files name columns differently
    return dirty, clean


def split_rows(n_rows):
    """Fixed 50/50 split of row positions into train and test."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_rows)
    half = n_rows // 2
    return {"train": np.sort(perm[:half]), "test": np.sort(perm[half:])}


def make_real_task(name, seed, split="test", dirty=None, clean=None):
    """Return (messy_df, clean_df) for one task: a row sample from one half, original order."""
    if dirty is None:
        dirty, clean = load_pair(name)
    pool = split_rows(len(dirty))[split]
    k = min(ROWS_PER_TASK.get(name, 300), len(pool))
    rows = np.sort(np.random.default_rng(10_000 + seed).choice(pool, size=k, replace=False))
    return (dirty.iloc[rows].reset_index(drop=True),
            clean.iloc[rows].reset_index(drop=True))


def _norm(v, missing=()):
    """Turn a cell into a comparable form: '' for missing, a float for numbers, else text."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    s = str(v)
    if s == "" or s in missing:
        return ""
    try:
        f = float(s)
        if math.isfinite(f) and s.strip() == s:   # '12', '0.05' (not ' 12' or 'nan')
            return f
    except ValueError:
        pass
    return s


def cells_equal(a, b, missing=()):
    x, y = _norm(a, missing), _norm(b, missing)
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    return type(x) is type(y) and x == y


def score_real(messy, clean, out, missing=()):
    """Repair and damage of `out` against `clean`. A wrong shape counts as total damage.
    `missing`: extra words that mean "missing" in this dataset (see MISSING_TOKENS)."""
    err = messy.values != clean.values
    res = {"n_errors": int(err.sum())}
    if out is None or out.shape != messy.shape:
        res.update(repair_rate=0.0, damage_rate=1.0, repair_by_col={})
        return res
    ov, cv = out.values, clean.values
    ok = np.array([[cells_equal(ov[i, j], cv[i, j], missing) for j in range(cv.shape[1])]
                   for i in range(cv.shape[0])])
    res["repair_rate"] = float(ok[err].mean()) if err.any() else 1.0
    res["damage_rate"] = float((~ok[~err]).mean()) if (~err).any() else 0.0
    res["repair_by_col"] = {str(c): round(float(ok[:, j][err[:, j]].mean()), 3)
                            for j, c in enumerate(messy.columns) if err[:, j].any()}
    return res


if __name__ == "__main__":
    # Sanity checks: doing nothing repairs 0%, returning the answer repairs 100%.
    for name in ROWS_PER_TASK:
        d, c = load_pair(name)
        sp = split_rows(len(d))
        m, cl = make_real_task(name, 0, dirty=d, clean=c)
        miss = MISSING_TOKENS.get(name, ())
        nothing, perfect = score_real(m, cl, m.copy(), miss), score_real(m, cl, cl.copy(), miss)
        as_nan = score_real(m, cl, m.replace(list(miss) or ["@@none@@"], float("nan")), miss)
        print(f"{name}: {d.shape}, train/test rows {len(sp['train'])}/{len(sp['test'])}, "
              f"task 0 has {nothing['n_errors']} errors | do-nothing repair="
              f"{nothing['repair_rate']:.2f} damage={nothing['damage_rate']:.3f} | "
              f"perfect repair={perfect['repair_rate']:.2f} damage={perfect['damage_rate']:.3f} | "
              f"do-nothing with missing words as NaN: damage={as_nan['damage_rate']:.3f}")
        print("   errors per column:", {k: int(v) for k, v in
                                        zip(m.columns, (m.values != cl.values).sum(0)) if v})
