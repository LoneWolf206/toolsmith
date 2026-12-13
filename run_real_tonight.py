"""Dec 13 night: first real-error results (about 1.5-2 hours).

For Hospital and Beers, on the same 30 test tasks each:
  baseline  = plain agent, no library
  frozen H2 = the Superstore library H2, frozen (do Superstore's tools carry over as-is?)
Training a fresh library on real data (cold start / warm start) comes next.
Progress and comparisons go to results/real_log.txt
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LOG = Path("results") / "real_log.txt"
N_TASKS = 30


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


def check_env():
    import ollama  # noqa: F401  (fails here if the venv is not active)
    ollama.list()  # fails here if Ollama is not running


def run(dataset, out, lib=None):
    from run_real import run_real
    run_real(dataset, out, library_path=lib, n_tasks=N_TASKS)


def summary():
    for ds in ["hospital", "beers"]:
        a, b = f"real_{ds}_baseline.csv", f"real_{ds}_h2frozen.csv"
        if not all((Path("results") / f).exists() for f in (a, b)):
            continue
        r = subprocess.run([sys.executable, "compare.py", a, b], capture_output=True, text=True)
        log(f"===== {ds}: frozen H2 vs baseline =====\n{r.stdout}{r.stderr}")


if __name__ == "__main__":
    check_env()          # stop immediately instead of writing zero scores
    log("=" * 60 + "\nREAL-DATA RUN STARTED")
    step("hospital baseline", lambda: run("hospital", "real_hospital_baseline.csv"))
    step("hospital frozen H2", lambda: run("hospital", "real_hospital_h2frozen.csv",
                                           "library_store_h2"))
    step("beers baseline", lambda: run("beers", "real_beers_baseline.csv"))
    step("beers frozen H2", lambda: run("beers", "real_beers_h2frozen.csv", "library_store_h2"))
    step("summary", summary)
    log("ALL DONE")
