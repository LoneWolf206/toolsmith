"""Verifier v2: a new tool must beat what the library can ALREADY do.

- Validation pool: 30 tasks (5 per corruption/column, mixed severities), seeds 500-529.
- Every tool is run on all 30 pool tasks in ONE subprocess (fast).
- Utility of a tool on a task = its repair rate on that column, or -1 if it damages
  ANY clean cell there (zero-damage rule).
- Decisions use a fresh random sample of 12 pool tasks, so tools can't win by fitting
  one fixed set.

Rules:
  new name   -> admit if it beats the library's current best by >= MARGIN on >= MIN_WINS
                sampled tasks. Aliases and duplicates tie, so they are rejected.
                After admitting, retire existing tools it dominates on the full pool.
  same name  -> champion vs challenger: replace only if it beats the champion by
                >= MARGIN on >= MIN_WINS sampled tasks and is not worse on any of them.
                If it loses that contest but still beats the library's current best
                (e.g. it is a specialist for a different column), it is admitted under a
                new name (clean_state -> clean_state_v2) instead of being thrown away.
"""
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from corrupt import make_task
from score import build_expected, same

SPECS = [("dates", "Order Date"), ("dates", "Ship Date"),
         ("category_typos", "City"), ("category_typos", "State"),
         ("category_typos", "Sub-Category"), ("missing_sentinel", "Sales")]
SEVERITIES = [0.05, 0.2, 0.5, 0.2, 0.5]
MARGIN = 0.05
MIN_WINS = 2
SAMPLE_SIZE = 12

RUNNER = '''
import pickle, sys
import pandas as pd
ns = {}
exec(open("library_code.py", encoding="utf-8").read(), ns)
exec(open("tool.py", encoding="utf-8").read(), ns)      # candidate defined LAST
fn = ns[sys.argv[1]]
jobs = pickle.load(open("jobs.pkl", "rb"))
outs = []
for s in jobs:
    try:
        try:
            out = fn(s.copy())
            if not isinstance(out, pd.Series) or len(out) != len(s):
                raise TypeError("not a Series")
        except Exception:
            out = s.map(fn)                               # maybe it works on single values
        outs.append(list(out))
    except Exception:
        outs.append(None)                                 # tool crashed on this task
pickle.dump(outs, open("outs.pkl", "wb"))
'''


def build_pool(clean_df, per_spec=5):
    pool, i = [], 0
    for ctype, col in SPECS:
        for k in range(per_spec):
            messy, man = make_task(clean_df, [(ctype, col, SEVERITIES[k % len(SEVERITIES)])],
                                   seed=500 + i)
            pool.append({"id": i, "ctype": ctype, "col": col, "messy": messy,
                         "rows": set(man[0]["rows"]),
                         "expected": build_expected(clean_df, man)[col].tolist()})
            i += 1
    return pool


def run_tool(name, tool_source, library_source, pool, timeout=180):
    """Run one tool on every pool column in a single subprocess. Returns list of outputs."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "library_code.py").write_text(library_source, encoding="utf-8")
        (d / "tool.py").write_text(tool_source or "", encoding="utf-8")
        (d / "runner.py").write_text(RUNNER, encoding="utf-8")
        with open(d / "jobs.pkl", "wb") as f:
            pickle.dump([t["messy"][t["col"]] for t in pool], f)
        try:
            r = subprocess.run([sys.executable, "runner.py", name], cwd=d,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return [None] * len(pool)
        if r.returncode != 0:
            return [None] * len(pool)
        with open(d / "outs.pkl", "rb") as f:
            return pickle.load(f)


def utilities(outputs, pool):
    """Per pool task: repair rate on that column, or -1 if any clean cell was damaged."""
    us = []
    for out, t in zip(outputs, pool):
        if out is None or len(out) != len(t["expected"]):
            us.append(-1.0)
            continue
        fixed = damaged = 0
        for r, (e, f) in enumerate(zip(t["expected"], out)):
            try:
                ok = bool(same(e, f))
            except Exception:          # tool returned something odd (e.g. a Series per cell)
                ok = False
            if r in t["rows"]:
                fixed += ok
            elif not ok:
                damaged += 1
        us.append(-1.0 if damaged else fixed / len(t["rows"]))
    return np.array(us)


def annotate(doc, u, pool):
    """Rewrite a tool's description from evidence: where it helps, and where it damages."""
    base = doc.split(" [Verified")[0]
    helped = sorted({t["col"] for t, x in zip(pool, u) if x >= MARGIN})
    ctypes = {t["ctype"] for t, x in zip(pool, u) if x >= MARGIN}
    harmed = sorted({t["col"] for t, x in zip(pool, u)
                     if x < 0 and t["ctype"] in ctypes} - set(helped))
    note = f" [Verified on columns like: {', '.join(helped)}.]" if helped else ""
    if harmed:
        note += f" [Damages {', '.join(harmed)}: do NOT use there.]"
    return base + note


def rename_tool(source, sig, old, new):
    """Rename a tool everywhere in its own source (definition and recursive calls)."""
    pat = rf"\b{re.escape(old)}\b"
    return re.sub(pat, new, source), re.sub(pat, new, sig)


class Curator:
    def __init__(self, library, pool, seed=0, verbose=True):
        self.lib, self.pool, self.verbose = library, pool, verbose
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.refresh()

    def refresh(self):
        """Re-measure every library tool (needed after any replacement: tools call each other)."""
        src = self.lib.all_source()
        self.cache = {n: utilities(run_tool(n, "", src, self.pool), self.pool)
                      for n in self.lib.tools}
        for n, t in self.lib.tools.items():              # keep descriptions evidence-based
            t["doc"] = annotate(t["doc"], self.cache[n], self.pool)
        self.lib.save()

    def best_existing(self):
        active = [self.cache[n] for n in self.lib.active()]
        if not active:
            return np.zeros(len(self.pool))
        return np.maximum(0.0, np.max(active, axis=0))     # 0 = "do nothing"

    def _sample(self):
        return self.rng.choice(len(self.pool), size=SAMPLE_SIZE, replace=False)

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def consider(self, cand, origin_task):
        """cand: dict with name, sig, doc, source. Returns 'added', 'replaced' or a rejection reason."""
        name = cand["name"]
        u = utilities(run_tool(name, cand["source"], self.lib.all_source(), self.pool), self.pool)
        S = self._sample()

        if name in self.lib.tools:                             # champion vs challenger
            champ = self.cache[name]
            wins = int(np.sum(u[S] >= champ[S] + MARGIN))
            worse = int(np.sum(u[S] < champ[S] - 0.01))
            if wins >= MIN_WINS and worse == 0:
                self.lib.replace(name, cand["sig"], cand["source"], cand["doc"], origin_task)
                self.refresh()
                self._log(f"   ^ REPLACED {name}: beat champion on {wins}/{SAMPLE_SIZE} sampled tasks")
                return "replaced"
            self._log(f"   - kept champion {name} (challenger wins={wins}, worse={worse})")
            # The challenger may still be a useful specialist: try it under a new name.
            k = 2
            while f"{name}_v{k}" in self.lib.tools:
                k += 1
            new = f"{name}_v{k}"
            source, sig = rename_tool(cand["source"], cand["sig"], name, new)
            cand = {**cand, "name": new, "source": source, "sig": sig}
            name = new
            u = utilities(run_tool(name, source, self.lib.all_source(), self.pool), self.pool)

        best = self.best_existing()
        wins = int(np.sum(u[S] >= best[S] + MARGIN))
        if wins < MIN_WINS:
            self._log(f"   - rejected {name}: adds nothing new (wins={wins}/{SAMPLE_SIZE})")
            return "no_gain"

        self.lib.add(name, cand["sig"], cand["source"], annotate(cand["doc"], u, self.pool),
                     origin_task)
        self.cache[name] = u
        self._log(f"   + ADDED {name}: beats current best on {wins}/{SAMPLE_SIZE} sampled tasks")

        for other in list(self.lib.active()):                 # retire dominated tools
            if other == name:
                continue
            o = self.cache[other]
            helps = o >= MARGIN
            if helps.any() and np.all(u[helps] >= o[helps]) and np.any(u[helps] > o[helps]):
                self.lib.retire(other)
                self._log(f"   x retired {other} (dominated by {name})")
        return "added"
