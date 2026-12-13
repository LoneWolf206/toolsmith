"""Paired comparison: baseline vs library on the SAME test tasks."""
import math
import sys

import pandas as pd


def load(*names):
    return pd.concat([pd.read_csv(f"results/{n}") for n in names], ignore_index=True)


# usage: python compare.py [base1.csv,base2.csv] [lib1.csv,lib2.csv]
base_files = sys.argv[1].split(",") if len(sys.argv) > 1 else ["baseline_v2.csv", "baseline_v2_more.csv"]
lib_files = sys.argv[2].split(",") if len(sys.argv) > 2 else ["with_library_v2.csv", "with_library_v2_more.csv"]
print(f"baseline: {base_files}\nlibrary:  {lib_files}")
base = load(*base_files)
lib = load(*lib_files)
m = base.merge(lib, on="task", suffixes=("_base", "_lib"))
n = len(m)

print(f"Paired test tasks: {n}\n")
print(f"{'metric':<26}{'baseline':>10}{'library':>10}{'diff':>9}")
for col in ["repair_rate", "repair_dates", "repair_category_typos", "repair_missing_sentinel"]:
    if f"{col}_base" not in m or f"{col}_lib" not in m:   # real-data results have no per-type columns
        continue
    both = m[[f"{col}_base", f"{col}_lib"]].dropna()
    b, l = both[f"{col}_base"].mean(), both[f"{col}_lib"].mean()
    print(f"{col:<26}{b:>10.3f}{l:>10.3f}{l - b:>+9.3f}   (n={len(both)})")
print(f"{'damage_rate':<26}{m.damage_rate_base.mean():>10.4f}{m.damage_rate_lib.mean():>10.4f}")
print(f"{'success':<26}{m.success_base.mean():>10.0%}{m.success_lib.mean():>10.0%}")

diff = m.repair_rate_lib - m.repair_rate_base
mean, se = diff.mean(), diff.std() / math.sqrt(n)
lo, hi = mean - 1.96 * se, mean + 1.96 * se
wins, losses = (diff > 0.02).sum(), (diff < -0.02).sum()
print(f"\nRepair difference (library - baseline): {mean:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"Per task: {wins} wins, {losses} losses, {n - wins - losses} ties (|diff| <= 0.02)")

if lo > 0:
    print("VERDICT: library helps (the 95% CI is entirely above 0)")
elif hi < 0:
    print("VERDICT: library hurts (the 95% CI is entirely below 0)")
else:
    print("VERDICT: inconclusive (the 95% CI includes 0)")
