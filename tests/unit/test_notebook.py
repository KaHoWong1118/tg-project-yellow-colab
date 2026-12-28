"""Audit tests for notebooks/colab_launcher.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent.parent.parent / "notebooks" / "colab_launcher.ipynb"


def test_notebook_structure_and_syntax():
    assert NB_PATH.exists()
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        assert src.strip(), f"Code cell {idx} is empty"
        # No raw IPython shell magics that silently ignore errors.
        for line in src.splitlines():
            assert not line.lstrip().startswith("!"), f"Cell {idx} uses raw '!' magic: {line}"
        compile(src, f"<colab_cell_{idx}>", "exec")


def test_notebook_defaults_avoid_mobile_drive_popup():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell2 = "".join(nb["cells"][2]["source"])
    assert "USE_DRIVE = False" in cell2
    assert "falling back to temporary Colab storage" in cell2
