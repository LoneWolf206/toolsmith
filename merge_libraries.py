"""Build a combined library by feeding every tool from existing libraries, oldest first,
through the v2 curator. No model calls: this only re-verifies tools that already exist."""
import json
import shutil
import sys
from pathlib import Path

from corrupt import load_clean
from curator import Curator, build_pool
from library import Library


def merge(sources, out="library_store_c", seed=0):
    if Path(out).exists():
        shutil.rmtree(out)
    lib = Library(out)
    cur = Curator(lib, build_pool(load_clean()), seed=seed)
    decisions = []
    for src in sources:
        tools = json.loads((Path(src) / "index.json").read_text(encoding="utf-8"))
        for name, t in tools.items():
            origin = f"{Path(src).name}:{t['origin_task']}"
            print(f"\n[{origin}] considering {name}")
            d = cur.consider({"name": name, "sig": t["sig"], "doc": t["doc"],
                              "source": t["source"]}, origin)
            decisions.append((origin, name, d))
    print("\n===== MERGED LIBRARY =====")
    for n, t in lib.tools.items():
        state = "RETIRED" if t.get("retired") else "active "
        print(f"[{state}] {t['sig']}  (from {t['origin_task']}): {t['doc']}")
    return lib, decisions


if __name__ == "__main__":
    merge(sys.argv[1:] or ["library_store", "library_store_b"])
