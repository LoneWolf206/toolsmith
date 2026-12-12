"""Dec 13 experiment: does fixing the name-collision bug in the curator fix the merge?

H lost G's State skill: F already had a tool called clean_state, G's clean_state was
better on State but worse on City, so the champion-vs-challenger rule threw it away.
The curator now admits such a challenger under a new name (clean_state_v2).

H2 = F + G merged with the fixed curator. Same 60 test tasks as everything else.
Progress and comparisons go to results/h2_log.txt
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LOG = Path("results") / "h2_log.txt"


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name, fn):
    log(f"START {name}")
    t0 = time.time()
    try:
        fn()
        log(f"DONE  {name} ({(time.time() - t0) / 60:.0f} min)")
    except Exception:
        log(f"FAILED {name}:\n{traceback.format_exc()}")


def merge_h2():
    from merge_libraries import merge
    merge(["library_store_f", "library_store_g"], out="library_store_h2")


def test_h2():
    from run_baseline import main
    main(start=0, n_tasks=60, out_name="with_library_h2.csv", library_path="library_store_h2")


def summary():
    base = "baseline_v2.csv,baseline_v2_more.csv"
    pairs = [(base, "with_library_h2.csv"),
             ("with_library_h.csv", "with_library_h2.csv"),
             ("with_library_g.csv", "with_library_h2.csv")]
    for a, b in pairs:
        if not all((Path("results") / f).exists() for f in (a.split(",") + [b])):
            continue
        r = subprocess.run([sys.executable, "compare.py", a, b], capture_output=True, text=True)
        log(f"===== {b} vs {a} =====\n{r.stdout}{r.stderr}")


if __name__ == "__main__":
    log("=" * 60 + "\nH2 RUN STARTED")
    step("merge H2 = F + G (fixed curator)", merge_h2)
    step("test H2", test_h2)
    step("summary", summary)
    log("ALL DONE")
