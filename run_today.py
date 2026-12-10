"""Dec 10 experiment: does knowing what the environment offers help the agent discover tools?

G = trained exactly like E (tasks 100-139, curator v2, pressure, 2 feedback rounds)
    PLUS training-only standard-library documentation (re, difflib, collections, ...).
    E vs G isolates the effect of the documentation. The test prompt is unchanged.
H = F + G merged through the curator.
Progress and comparisons go to results/today_log.txt
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LOG = Path("results") / "today_log.txt"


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


def train_g():
    from train_library import main as train
    train(train_seeds=range(100, 140), lib_path="library_store_g", log_name="train_log_g.csv",
          curated=True, pressure=True, refine_rounds=2, stdlib_docs=True)


def test(lib, out):
    from run_baseline import main
    main(start=0, n_tasks=60, out_name=out, library_path=lib)


def merge_h():
    from merge_libraries import merge
    merge(["library_store_f", "library_store_g"], out="library_store_h")


def summary():
    base = "baseline_v2.csv,baseline_v2_more.csv"
    pairs = [(base, "with_library_g.csv"), ("with_library_e.csv", "with_library_g.csv"),
             (base, "with_library_h.csv"), ("with_library_f.csv", "with_library_h.csv")]
    for a, b in pairs:
        if not all((Path("results") / f).exists() for f in (a.split(",") + [b])):
            continue
        r = subprocess.run([sys.executable, "compare.py", a, b], capture_output=True, text=True)
        log(f"===== {b} vs {a} =====\n{r.stdout}{r.stderr}")


if __name__ == "__main__":
    log("=" * 60 + "\nTODAY'S RUN STARTED")
    step("train G (E + stdlib docs)", train_g)
    step("test G", lambda: test("library_store_g", "with_library_g.csv"))
    step("merge H = F + G", merge_h)
    step("test H", lambda: test("library_store_h", "with_library_h.csv"))
    step("summary", summary)
    log("ALL DONE")
