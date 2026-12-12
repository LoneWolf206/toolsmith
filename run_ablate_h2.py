"""Dec 13: memorisation check on H2 (about 50 minutes).

Builds two copies of H2 with parts of clean_state_v2 removed (see ablate_h2.py), tests both
on the same 60 tasks, and compares them with H2. Results go to results/ablate_log.txt
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LOG = Path("results") / "ablate_log.txt"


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


def make_variants():
    from ablate_h2 import make_variant
    make_variant("library_store_h2_notypos", drop_typos=True, drop_states=False)
    make_variant("library_store_h2_nostates", drop_typos=True, drop_states=True)


def test(lib, out):
    from run_baseline import main
    main(start=0, n_tasks=60, out_name=out, library_path=lib)


def summary():
    pairs = [("with_library_h2.csv", "with_library_h2_notypos.csv"),
             ("with_library_h2.csv", "with_library_h2_nostates.csv")]
    for a, b in pairs:
        if not all((Path("results") / f).exists() for f in (a, b)):
            continue
        r = subprocess.run([sys.executable, "compare.py", a, b], capture_output=True, text=True)
        log(f"===== {b} vs {a} =====\n{r.stdout}{r.stderr}")


if __name__ == "__main__":
    check_env()          # stop immediately instead of writing 60 zero scores
    log("=" * 60 + "\nABLATION RUN STARTED")
    step("make variants", make_variants)
    step("test H2 without typo list", lambda: test("library_store_h2_notypos",
                                                   "with_library_h2_notypos.csv"))
    step("test H2 without typo list or state names", lambda: test("library_store_h2_nostates",
                                                                  "with_library_h2_nostates.csv"))
    step("summary", summary)
    log("ALL DONE")
