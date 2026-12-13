"""Run the agent on real-error tasks (see real_data.py) and save one row per task."""
import time
from pathlib import Path

import pandas as pd

from agent import run_agent
from library import Library
from real_data import REAL_NOTE, load_pair, make_real_task, score_real
from run_baseline import tool_usage

RESULTS = Path("results")


def run_real(dataset, out_name, library_path=None, n_tasks=30, start=0, split="test"):
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / out_name
    dirty, clean = load_pair(dataset)
    lib = Library(library_path) if library_path else None
    if lib:
        print(f"Using FROZEN library with {len(lib.active())} active tools: {list(lib.active())}")
    rows = []
    for seed in range(start, start + n_tasks):
        messy, cl = make_real_task(dataset, seed, split, dirty, clean)
        print(f"\n=== {dataset} task {seed} ({split}): {len(messy)} rows")
        t0 = time.time()
        try:
            out, attempts, err, code = run_agent(
                messy, run_name=f"{Path(out_name).stem}_task{seed}", library=lib,
                return_code=True, extra_system=REAL_NOTE)
        except Exception as e:
            out, attempts, err, code = None, 0, f"agent crashed: {e}", ""
        elapsed = time.time() - t0

        s = score_real(messy, cl, None if err else out)
        used, redefined = tool_usage(code, lib.tools if lib else {})
        row = {"task": seed, "dataset": dataset, "success": err is None, "attempts": attempts,
               "seconds": round(elapsed, 1), "tools_used": ",".join(used),
               "tools_redefined": ",".join(redefined), "n_errors": s["n_errors"],
               "repair_rate": s["repair_rate"],
               "damage_rate": None if err else s["damage_rate"],
               "repair_by_col": str(s["repair_by_col"])}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"-> repair={row['repair_rate']:.3f} damage={row['damage_rate']} "
              f"used={used} ({elapsed:.0f}s)")
        if err:
            print(f"   error: {str(err)[-300:]}")

    df = pd.DataFrame(rows)
    print(f"\n===== {out_name} =====")
    print(f"tasks: {len(df)} | success: {df.success.mean():.0%} | "
          f"repair: {df.repair_rate.mean():.3f} | damage: {df.damage_rate.mean():.4f} | "
          f"avg time: {df.seconds.mean():.0f}s")
    return df
