import shutil
from pathlib import Path

import pandas as pd

from agent import run_agent
from corrupt import load_clean, make_task
from library import Library, extract_helpers
from run_baseline import make_plan
from score import build_expected, score
from curator import Curator, build_pool
from verify import build_val_set, evaluate_helper

RESULTS = Path("results")


def main(train_seeds=range(100, 140), lib_path="library_store", reset=True,
         log_name="train_log.csv", curated=False):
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
            out, attempts, err, code = run_agent(messy, run_name=f"{Path(lib_path).name}_train{seed}",
                                                 library=lib, return_code=True)
        except Exception as e:
            out, attempts, err, code = None, 0, f"agent crashed: {e}", ""

        row = {"seed": seed, "success": err is None, "attempts": attempts,
               "library_size_before": len(lib.tools)}
        added, rejected, skipped = [], [], []

        if err is None:
            s = score(build_expected(clean_df, manifests), out, manifests)
            row["repair_rate"], row["damage_rate"] = s["repair_rate"], s["damage_rate"]
            try:
                helpers = extract_helpers(code)
            except SyntaxError:
                helpers = []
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
        rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS / log_name, index=False)
        print(f"-> repair={row['repair_rate']:.3f} damage={row['damage_rate']}")

    print("\n===== FINAL LIBRARY =====")
    for t in lib.tools.values():
        state = "RETIRED " if t.get("retired") else ""
        print(f"- {state}{t['sig']}  (from task {t['origin_task']}): {t['doc']}")


if __name__ == "__main__":
    main()