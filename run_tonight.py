"""Overnight batch, Dec 10. Each step is independent: if one crashes, the rest still run.

E = fresh library trained on A's tasks (100-139) with:
      curator v2 + adapter + TRAINING PRESSURE (must write general helpers)
      + SCORE FEEDBACK (2 improvement rounds per task, training only)
    -> tested on the 60 test tasks (test prompt unchanged, so still comparable)
F = A + B + E merged through the curator -> tested
T = thinking mode, no library, 20 test tasks (only started if there is time)
Progress and a final comparison are written to results/tonight_log.txt
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LOG = Path("results") / "tonight_log.txt"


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


def train_e():
    from train_library import main as train
    train(train_seeds=range(100, 140), lib_path="library_store_e", log_name="train_log_e.csv",
          curated=True, pressure=True, refine_rounds=2)


def test(lib, out):
    from run_baseline import main
    main(start=0, n_tasks=60, out_name=out, library_path=lib)


def merge_f():
    from merge_libraries import merge
    merge(["library_store", "library_store_b", "library_store_e"], out="library_store_f")


def thinking():
    import llm
    llm.OLLAMA_THINK = True
    from run_baseline import main
    main(start=0, n_tasks=20, out_name="think_nolib.csv")


def summary():
    base = "baseline_v2.csv,baseline_v2_more.csv"
    for lib in ["with_library_c.csv", "with_library_e.csv", "with_library_f.csv", "think_nolib.csv"]:
        if not (Path("results") / lib).exists():
            continue
        r = subprocess.run([sys.executable, "compare.py", base, lib], capture_output=True, text=True)
        log(f"===== {lib} vs baseline =====\n{r.stdout}{r.stderr}")


if __name__ == "__main__":
    log("=" * 60 + "\nTONIGHT'S RUN STARTED")
    step("train E (pressure + feedback)", train_e)
    step("test E", lambda: test("library_store_e", "with_library_e.csv"))
    step("merge F = A + B + E", merge_f)
    step("test F", lambda: test("library_store_f", "with_library_f.csv"))
    if datetime.now().hour < 5:                  # thinking is slow: only start if before 5 am
        step("thinking baseline (20 tasks)", thinking)
    else:
        log("SKIPPED thinking baseline (not enough time before morning)")
    step("summary", summary)
    log("ALL DONE")
