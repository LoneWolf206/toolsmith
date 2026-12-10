import shutil
from pathlib import Path

import pandas as pd

from agent import run_agent
from corrupt import load_clean, make_task
from library import Library, extract_helpers
from run_baseline import make_plan
from score import build_expected, same, score
from curator import Curator, build_pool
from verify import build_val_set, evaluate_helper

RESULTS = Path("results")

# Training-only addition to the system prompt (test runs never see this).
TRAINING_ADDENDUM = """

TRAINING MODE (extra rules for this task):
- Implement EVERY cleaning step as its own general top-level helper function with a one-line
  docstring, and make clean(df) mostly just call those helpers.
- Helpers must work on any dataset: take a pandas Series or a single value, and never hard-code
  column names or lists of specific misspelled/invalid values.
- If an already-loaded helper does a step well, call it; write new helpers for what it misses."""


# Training-only environment documentation: says what EXISTS, not what to use it for.
STDLIB_DOCS = """

Python standard library modules available in this environment (no install needed):
- re: regular expressions (pattern matching, search and replace)
- difflib: compare strings and sequences; get_close_matches(word, possibilities) returns the
  most similar strings from a list
- collections: Counter (count how often each value occurs), defaultdict
- datetime: parse, format and do arithmetic on dates and times
- statistics: median, mode, stdev and other summary statistics
- unicodedata: Unicode character information and normalisation
- math: numeric helpers"""


def make_feedback(clean_df, manifests):
    """Training-only score feedback built from the answer key. Returns fn(out) -> (score, text)."""
    expected = build_expected(clean_df, manifests)

    def feedback(out):
        s = score(expected, out, manifests)
        lines = ["Your cleaning on this TRAINING task was scored against the true data.",
                 "Fraction of corrupted cells now correct, per column:"]
        for m in manifests:
            col, rows = m["col"], m["rows"]
            exp_col, out_col = expected[col].tolist(), out[col].tolist()
            wrong = [r for r in rows if not same(exp_col[r], out_col[r])]
            fixed = 1 - len(wrong) / len(rows) if rows else 1.0
            examples = list(dict.fromkeys(repr(out_col[r]) for r in wrong))[:6]
            line = f"- {col}: {fixed:.0%} fixed"
            if examples:
                line += f"; values still wrong include: {', '.join(examples)}"
            lines.append(line)
        lines.append(f"Correct cells you damaged: {s['damage_rate']:.2%}")
        lines.append("Improve the weakest columns. Think about what GENERAL strategy would fix these "
                     "remaining errors on ANY dataset, implement it as general top-level helpers "
                     "(no hard-coded column names or specific values), and reply with the full "
                     "improved code.")
        return s["repair_rate"] - 5 * s["damage_rate"], "\n".join(lines)
    return feedback



def main(train_seeds=range(100, 140), lib_path="library_store", reset=True,
         log_name="train_log.csv", curated=False, pressure=False, refine_rounds=0,
         stdlib_docs=False):
    """curated=False: original verifier (beat doing nothing).
       curated=True:  v2 curator (beat the library, zero damage, champion vs challenger)."""
    if reset and Path(lib_path).exists():
        shutil.rmtree(lib_path)
    lib = Library(lib_path)
    clean_df = load_clean()
    val_set = build_val_set(clean_df)
    curator = Curator(lib, build_pool(clean_df)) if curated else None
    RESULTS.mkdir(exist_ok=True)
    rows = []

    for seed in train_seeds:
        plan = make_plan(seed)
        messy, manifests = make_task(clean_df, plan, seed=seed)
        print(f"\n=== Train task {seed}: {plan} | library size: {len(lib.tools)}")
        try:
            out, attempts, err, code, all_codes = run_agent(
                messy, run_name=f"{Path(lib_path).name}_train{seed}", library=lib,
                return_code=True, return_all_codes=True,
                extra_system=(TRAINING_ADDENDUM if pressure else "")
                             + (STDLIB_DOCS if stdlib_docs else ""),
                refine_fn=make_feedback(clean_df, manifests) if refine_rounds else None,
                refine_rounds=refine_rounds)
        except Exception as e:
            out, attempts, err, code, all_codes = None, 0, f"agent crashed: {e}", "", []

        row = {"seed": seed, "success": err is None, "attempts": attempts,
               "library_size_before": len(lib.tools)}
        added, rejected, skipped = [], [], []

        if err is None:
            s = score(build_expected(clean_df, manifests), out, manifests)
            row["repair_rate"], row["damage_rate"] = s["repair_rate"], s["damage_rate"]
            helpers = []
            for c in all_codes or [code]:             # every successful version, oldest first
                try:
                    helpers += extract_helpers(c)
                except SyntaxError:
                    pass
            seen = set()                               # identical copies get ONE chance, not several
            helpers = [h for h in helpers
                       if (h["name"], h["source"]) not in seen and not seen.add((h["name"], h["source"]))]
            print(f"   found {len(helpers)} helpers: {[h['name'] for h in helpers]}")
            for h in helpers:
                if curator:
                    d = curator.consider(h, origin_task=seed)
                    (added if d in ("added", "replaced") else rejected).append(f"{h['name']}:{d}")
                    continue
                if h["name"] in lib.tools:
                    skipped.append(h["name"])           # same name already in library
                    continue
                ok, good = evaluate_helper(h, lib.all_source(), val_set)
                if ok:
                    lib.add(h["name"], h["sig"], h["source"], h["doc"], origin_task=seed)
                    added.append(h["name"])
                    print(f"   + ADDED {h['name']}: {good}")
                else:
                    rejected.append(h["name"])
                    print(f"   - rejected {h['name']} (no validation column improved safely)")
        else:
            row["repair_rate"], row["damage_rate"] = 0.0, None
            print("   task failed, nothing to learn")

        row["added"] = ",".join(added)
        row["rejected"] = ",".join(rejected)
        row["skipped_existing"] = ",".join(skipped)
        row["n_helpers_written"] = len(helpers) if err is None else 0
        rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS / log_name, index=False)
        print(f"-> repair={row['repair_rate']:.3f} damage={row['damage_rate']}")

    print("\n===== FINAL LIBRARY =====")
    for t in lib.tools.values():
        state = "RETIRED " if t.get("retired") else ""
        print(f"- {state}{t['sig']}  (from task {t['origin_task']}): {t['doc']}")


if __name__ == "__main__":
    main()