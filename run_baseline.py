import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agent import run_agent
from corrupt import load_clean, make_task
from library import Library
from score import build_expected, score

RESULTS = Path("results")
CTYPES = ["dates", "category_typos", "missing_sentinel"]

TARGETS = {
    "dates": ["Order Date", "Ship Date"],
    "category_typos": ["City", "State", "Sub-Category"],
    "missing_sentinel": ["Sales"],
}
SEVERITIES = [0.05, 0.2, 0.5]


def make_plan(seed):
    rng = np.random.default_rng(1000 + seed)
    n = rng.integers(2, 4)
    chosen = rng.choice(CTYPES, size=n, replace=False)
    plan = []
    for ctype in chosen:
        col = rng.choice(TARGETS[ctype])
        sev = float(rng.choice(SEVERITIES))
        plan.append((str(ctype), str(col), sev))
    return plan


def tool_usage(code, tool_names):
    """Which library tools the code actually references, and which it tried to redefine."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return [], []
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    referenced = {n.id for n in ast.walk(tree)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    used = sorted(t for t in tool_names if t in referenced)
    redefined = sorted(t for t in tool_names if t in defined)
    return used, redefined


def main(n_tasks=20, out_name="baseline.csv", library_path=None, start=0):
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / out_name
    clean_df = load_clean()
    lib = Library(library_path) if library_path else None
    if lib:
        print(f"Using FROZEN library with {len(lib.tools)} tools: {list(lib.tools)}")
    rows = []

    for seed in range(start, start + n_tasks):
        plan = make_plan(seed)
        messy, manifests = make_task(clean_df, plan, seed=seed)
        print(f"\n=== Task {seed}: {plan}")

        t0 = time.time()
        try:
            out, attempts, err, code = run_agent(messy, run_name=f"{Path(out_name).stem}_task{seed}",
                                                 library=lib, return_code=True)
        except Exception as e:
            out, attempts, err, code = None, 0, f"agent crashed: {e}", ""
        elapsed = time.time() - t0

        used, redefined = tool_usage(code, lib.tools if lib else {})
        row = {"task": seed, "plan": str(plan), "success": err is None,
               "attempts": attempts, "seconds": round(elapsed, 1),
               "tools_used": ",".join(used), "tools_redefined": ",".join(redefined)}
        if err:
            row["repair_rate"], row["damage_rate"] = 0.0, None
            by_type = {m["type"]: 0.0 for m in manifests}
        else:
            s = score(build_expected(clean_df, manifests), out, manifests)
            row["repair_rate"], row["damage_rate"] = s["repair_rate"], s["damage_rate"]
            by_type = s["repair_by_type"]
        for t in CTYPES:
            row[f"repair_{t}"] = by_type.get(t)

        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"-> repair={row['repair_rate']:.3f} damage={row['damage_rate']} "
              f"by_type={by_type} used={used} redefined={redefined} ({elapsed:.0f}s)")

    df = pd.DataFrame(rows)
    print("\n===== SUMMARY =====")
    print(f"tasks: {len(df)} | success: {df.success.mean():.0%}")
    print(f"repair: {df.repair_rate.mean():.3f} ± {df.repair_rate.std():.3f}")
    print(f"damage: {df.damage_rate.mean():.3f} (successful runs only)")
    for t in CTYPES:
        print(f"  repair_{t}: {df[f'repair_{t}'].mean():.3f}")
    print(f"avg attempts: {df.attempts.mean():.2f} | avg time: {df.seconds.mean():.0f}s")
    if lib:
        print(f"tasks using ≥1 library tool: {(df.tools_used.fillna('') != '').mean():.0%}")
        print(f"tasks redefining ≥1 tool:    {(df.tools_redefined.fillna('') != '').mean():.0%}")


if __name__ == "__main__":
    # tasks 0-19 already done; add tasks 20-59 for both setups (test seeds never overlap
    # training 100-139 or validation 500+)
    main(start=20, n_tasks=40, out_name="baseline_v2_more.csv")
    main(start=20, n_tasks=40, out_name="with_library_v2_more.csv", library_path="library_store")
