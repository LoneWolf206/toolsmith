import ast
import json
from pathlib import Path

HEADER = "import re\nimport numpy as np\nimport pandas as pd\n\n"

# Appended after the tools. Wraps each one so the model can call it either way:
#   parse_date(df["Order Date"])  or  df["Order Date"].map(parse_date)  or  parse_date("03/04/2017")
ADAPTER = """

def _adapt_tool(fn):
    import functools
    import pandas as _pd

    @functools.wraps(fn)
    def wrapper(x, *args, **kwargs):
        if isinstance(x, _pd.Series):                      # whole column passed in
            try:
                out = fn(x, *args, **kwargs)
                if isinstance(out, _pd.Series) and len(out) == len(x):
                    return out
            except Exception:
                pass
            return x.map(lambda v: fn(v, *args, **kwargs))   # tool works on single values
        try:                                                 # single value passed in
            return fn(x, *args, **kwargs)
        except Exception:
            return fn(_pd.Series([x]), *args, **kwargs).iloc[0]   # tool works on columns
    wrapper._adapted = True
    return wrapper


for _name in {names}:
    _f = globals().get(_name)
    if callable(_f) and not getattr(_f, "_adapted", False):
        globals()[_name] = _adapt_tool(_f)
"""


class Library:
    """A folder of reusable helper functions the agent has written."""

    def __init__(self, path="library_store"):
        self.dir = Path(path)
        self.dir.mkdir(exist_ok=True)
        self.index_path = self.dir / "index.json"
        if self.index_path.exists():
            self.tools = json.loads(self.index_path.read_text(encoding="utf-8"))
        else:
            self.tools = {}

    def save(self):
        self.index_path.write_text(json.dumps(self.tools, indent=2), encoding="utf-8")

    def add(self, name, sig, source, doc, origin_task):
        if name in self.tools:
            return False
        self.tools[name] = {"sig": sig, "doc": doc, "source": source,
                            "origin_task": origin_task, "uses": 0,
                            "retired": False, "history": []}
        self.save()
        return True

    def replace(self, name, sig, source, doc, origin_task):
        """Swap in a better version under the same name; keep the old one in history."""
        old = self.tools[name]
        history = old.get("history", []) + [{"source": old["source"], "doc": old["doc"],
                                             "origin_task": old["origin_task"]}]
        self.tools[name] = {"sig": sig, "doc": doc, "source": source,
                            "origin_task": origin_task, "uses": old.get("uses", 0),
                            "retired": False, "history": history}
        self.save()

    def retire(self, name):
        """Hide a tool from the prompt. Its code stays loaded so tools that call it still work."""
        self.tools[name]["retired"] = True
        self.save()

    def active(self):
        return {n: t for n, t in self.tools.items() if not t.get("retired", False)}

    def prompt_block(self):
        if not self.active():
            return ""
        lines = ["These helper functions are ALREADY LOADED in the environment. Call them directly by name.",
                 "Do NOT include their definitions in your reply; any redefinition is ignored and",
                 "the loaded version is used instead. Only write NEW helpers in your reply.",
                 "Every helper accepts EITHER a single value OR a whole pandas Series (column).",
                 "Available helpers:"]
        for t in self.active().values():
            lines.append(f"- {t['sig']}: {t['doc']}")
        return "\n".join(lines)

    def all_source(self):
        """All tool code, then an adapter so every tool accepts a single value OR a whole column."""
        names = list(self.tools)
        return (HEADER + "\n\n".join(t["source"] for t in self.tools.values())
                + ADAPTER.format(names=names))


def extract_helpers(code):
    """Find top-level functions other than clean(), keeping the file's imports."""
    tree = ast.parse(code)
    imports = "\n".join(ast.get_source_segment(code, n) for n in tree.body
                        if isinstance(n, (ast.Import, ast.ImportFrom)))
    helpers = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "clean":
            src = ast.get_source_segment(code, node)
            helpers.append({
                "name": node.name,
                "sig": f"{node.name}({ast.unparse(node.args)})",
                "doc": ast.get_docstring(node) or "(no description)",
                "source": (imports + "\n\n" + src) if imports else src,
            })
    return helpers