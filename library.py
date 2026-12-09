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
            return False
        self.tools[name] = {"sig": sig, "doc": doc, "source": source,
                            "origin_task": origin_task, "uses": 0}
        self.save()
        return True

    def prompt_block(self):
        if not self.tools:
            return ""
        lines = ["These helper functions are ALREADY LOADED in the environment. Call them directly by name.",
                 "Do NOT include their definitions in your reply; any redefinition is ignored and",
                 "the loaded version is used instead. Only write NEW helpers in your reply.",
                 "Available helpers:"]
        for t in self.tools.values():
            lines.append(f"- {t['sig']}: {t['doc']}")
        return "\n".join(lines)

    def all_source(self):
        return HEADER + "\n\n".join(t["source"] for t in self.tools.values())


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