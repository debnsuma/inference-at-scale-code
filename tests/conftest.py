"""Each chapter folder is self-contained, so two chapters may each have a `model.py` or a
`tiny_gpt.py`. Before a test file is imported, forget the modules that came from chapter
folders, so every test file gets the helper modules of its own chapter."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def from_a_chapter(path):
    folder = Path(path)
    return folder.parent == ROOT and re.match(r"\d\d-", folder.name) is not None


def pytest_collectstart(collector):
    if type(collector).__name__ != "Module":
        return
    for name, module in list(sys.modules.items()):
        source = getattr(module, "__file__", None)
        if source and from_a_chapter(Path(source).parent):
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if not (p and from_a_chapter(p))]
