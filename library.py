import ast
import json
from pathlib import Path

HEADER = "import re\nimport numpy as np\nimport pandas as pd\n\n"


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
            return False                       # never overwrite an existing tool
        self.tools[name] = {"sig": sig, "doc": doc, "source": source,
                            "origin_task": origin_task, "uses": 0}
        self.save()
        return True

    def prompt_block(self):
        """The text shown to the model listing available tools."""
        if not self.tools:
            return ""
        lines = ["Helper functions ALREADY DEFINED for you (call them, do not redefine them):"]
        for t in self.tools.values():
            lines.append(f"- {t['sig']}: {t['doc']}")
        return "\n".join(lines)

    def all_source(self):
        """All tool code, to load into the sandbox before the model's code."""
        return HEADER + "\n\n".join(t["source"] for t in self.tools.values())


def extract_helpers(code):
    """Find top-level functions other than clean() in model-written code."""
    tree = ast.parse(code)
    helpers = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "clean":
            helpers.append({
                "name": node.name,
                "sig": f"{node.name}({ast.unparse(node.args)})",
                "doc": ast.get_docstring(node) or "(no description)",
                "source": ast.get_source_segment(code, node),
            })
    return helpers


if __name__ == "__main__":
    fake_model_code = '''
import pandas as pd

def strip_and_title(series):
    """Strip whitespace and fix case in a text column."""
    return series.map(lambda v: v.strip().title() if isinstance(v, str) else v)

def clean(df):
    df["City"] = strip_and_title(df["City"])
    return df
'''
    helpers = extract_helpers(fake_model_code)
    print("Found helpers:", [h["name"] for h in helpers])

    lib = Library("library_test")
    for h in helpers:
        lib.add(h["name"], h["sig"], h["source"], h["doc"], origin_task="manual_test")
    print(lib.prompt_block())
    print("----- source loaded into sandbox -----")
    print(lib.all_source())