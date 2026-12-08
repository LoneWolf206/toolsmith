import time
from pathlib import Path

import numpy as np
import pandas as pd

from agent import run_agent
from corrupt import load_clean, make_task
from score import build_expected, score

RESULTS = Path("results")

# which columns each corruption type is allowed to hit
TARGETS = {
    "dates": ["Order Date", "Ship Date"],
    "category_typos": ["City", "State", "Sub-Category"],
    "missing_sentinel": ["Sales"],
}
SEVERITIES = [0.05, 0.2, 0.5]


def make_plan(seed):
    """Random but reproducible mix of 2-3 corruptions for one task."""
    rng = np.random.default_rng(1000 + seed)
    types = list(TARGETS)
    n = rng.integers(2, 4)                       # 2 or 3 corruptions
    chosen = rng.choice(types, size=n, replace=False)
    plan = []
    for ctype in chosen:
        col = rng.choice(TARGETS[ctype])
        sev = float(rng.choice(SEVERITIES))
        plan.append((str(ctype), str(col), sev))
    return plan


def main(n_tasks=20, out_name="baseline.csv"):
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
        except Exception as e:                    # e.g. Ollama crashed
            out, attempts, err = None, 0, f"agent crashed: {e}"
        elapsed = time.time() - t0

        if err:
            repair, damage = 0.0, None
        else:
            s = score(build_expected(clean_df, manifests), out, manifests)
            repair, damage = s["repair_rate"], s["damage_rate"]

        row = {"task": seed, "plan": str(plan), "success": err is None,
               "attempts": attempts, "repair_rate": repair,
               "damage_rate": damage, "seconds": round(elapsed, 1)}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)   # save after every task
        print(f"-> repair={repair:.3f} damage={damage} attempts={attempts} ({elapsed:.0f}s)")

    df = pd.DataFrame(rows)
    print("\n===== SUMMARY =====")
    print(f"tasks: {len(df)} | success: {df.success.mean():.0%}")
    print(f"repair: {df.repair_rate.mean():.3f} ± {df.repair_rate.std():.3f}")
    print(f"damage: {df.damage_rate.mean():.3f} (successful runs only)")
    print(f"avg attempts: {df.attempts.mean():.2f} | avg time: {df.seconds.mean():.0f}s")


if __name__ == "__main__":
    main()