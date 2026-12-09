import time
from pathlib import Path

import numpy as np
import pandas as pd

from agent import run_agent
from corrupt import load_clean, make_task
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


def main(n_tasks=3, out_name="sanity.csv"):
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / out_name
    clean_df = load_clean()
    rows = []

    for seed in range(n_tasks):
        plan = make_plan(seed)
        messy, manifests = make_task(clean_df, plan, seed=seed)
        print(f"\n=== Task {seed}: {plan}")

        t0 = time.time()
        try:
            out, attempts, err = run_agent(messy, run_name=f"task{seed}")
        except Exception as e:
            out, attempts, err = None, 0, f"agent crashed: {e}"
        elapsed = time.time() - t0

        row = {"task": seed, "plan": str(plan), "success": err is None,
               "attempts": attempts, "seconds": round(elapsed, 1)}
        if err:
            row["repair_rate"], row["damage_rate"] = 0.0, None
            by_type = {m["type"]: 0.0 for m in manifests}
        else:
            s = score(build_expected(clean_df, manifests), out, manifests)
            row["repair_rate"], row["damage_rate"] = s["repair_rate"], s["damage_rate"]
            by_type = s["repair_by_type"]
        for t in CTYPES:
            row[f"repair_{t}"] = by_type.get(t)          # empty if task didn't use it

        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"-> repair={row['repair_rate']:.3f} damage={row['damage_rate']} "
              f"by_type={by_type} ({elapsed:.0f}s)")

    df = pd.DataFrame(rows)
    print("\n===== SUMMARY =====")
    print(f"tasks: {len(df)} | success: {df.success.mean():.0%}")
    print(f"repair: {df.repair_rate.mean():.3f} ± {df.repair_rate.std():.3f}")
    print(f"damage: {df.damage_rate.mean():.3f} (successful runs only)")
    for t in CTYPES:
        print(f"  repair_{t}: {df[f'repair_{t}'].mean():.3f}")
    print(f"avg attempts: {df.attempts.mean():.2f} | avg time: {df.seconds.mean():.0f}s")


if __name__ == "__main__":
    main(n_tasks=20, out_name="baseline_v2.csv")