import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

RUNNER = '''
import pickle
df = pickle.load(open("in.pkl", "rb"))
ns = {}
exec(open("solution.py", encoding="utf-8").read(), ns)       # the model's code first
exec(open("library_code.py", encoding="utf-8").read(), ns)   # then library tools: verified
                                                             # versions overwrite any rewrites
out = ns["clean"](df.copy())
pickle.dump(out, open("out.pkl", "wb"))
'''


def run_code(code, df, library_source="", timeout=60):
    """Run model-written code in a separate process. Returns (result_df, error)."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "library_code.py").write_text(library_source, encoding="utf-8")
        (d / "solution.py").write_text(code, encoding="utf-8")
        (d / "runner.py").write_text(RUNNER, encoding="utf-8")
        df.to_pickle(d / "in.pkl")
        try:
            r = subprocess.run(
                [sys.executable, "runner.py"],
                cwd=d, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return None, "timeout"
        if r.returncode != 0:
            return None, r.stderr[-2000:]
        return pd.read_pickle(d / "out.pkl"), None