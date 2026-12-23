"""Rules about the project itself."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from g1_office_vln_vla import build_notebook

ROOT = Path(build_notebook.__file__).parent


@pytest.mark.skipif(not build_notebook.NOTEBOOK.exists(), reason="running inside the notebook")
@pytest.mark.parametrize("notebook", build_notebook.NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_matches_the_source(notebook):
    assert build_notebook.stale_files(notebook) == [], "run: python -m g1_office_vln_vla.build_notebook"


@pytest.mark.skipif(not build_notebook.NOTEBOOK.exists(), reason="running inside the notebook")
@pytest.mark.parametrize("notebook", build_notebook.NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_cells_are_valid_python(notebook):
    for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and not src.startswith("%%"):
            ast.parse(re.sub(r"^(\s*)!.*$", r"\1pass", src, flags=re.M))


def test_only_the_benchmark_uses_v1():
    users = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py") if "baselines.v1" in p.read_text(encoding="utf-8") and "v1" not in p.parts]
    assert sorted(users) == ["benchmark.py", "tests/test_baseline_v1.py", "tests/test_project.py"]
