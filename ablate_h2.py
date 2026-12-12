"""Memorisation check on H2's clean_state_v2.

H2           = as trained
H2_notypos   = the hardcoded typo dictionary removed (keeps the list of 50 US state names)
H2_nostates  = typo dictionary AND state-name list removed (only strips whitespace)
"""
import json
import re
import shutil
from pathlib import Path

SRC = "library_store_h2"


def make_variant(out, drop_typos, drop_states):
    if Path(out).exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    p = Path(out) / "index.json"
    tools = json.loads(p.read_text(encoding="utf-8"))
    src = tools["clean_state_v2"]["source"]
    if drop_typos:
        src, n = re.subn(r"corrections = \{.*?\n        \}", "corrections = {}", src, flags=re.S)
        assert n == 1, "typo dictionary not found"
    if drop_states:
        src, n = re.subn(r"known_states = \{.*?\n        \}", "known_states = set()", src, flags=re.S)
        assert n == 1, "state list not found"
    tools["clean_state_v2"]["source"] = src
    p.write_text(json.dumps(tools, indent=2), encoding="utf-8")


if __name__ == "__main__":
    make_variant("library_store_h2_notypos", drop_typos=True, drop_states=False)
    make_variant("library_store_h2_nostates", drop_typos=True, drop_states=True)
    print("made library_store_h2_notypos and library_store_h2_nostates")
