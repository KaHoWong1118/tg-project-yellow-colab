"""Audit tests for notebooks/colab_launcher.ipynb."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
NB_PATH = ROOT / "notebooks" / "colab_launcher.ipynb"
BUILDER_PATH = ROOT / "scripts" / "build_notebook.py"


def test_notebook_structure_and_syntax():
    assert NB_PATH.exists()
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        assert src.strip(), f"Code cell {idx} is empty"
        for line in src.splitlines():
            assert not line.lstrip().startswith("!"), f"Cell {idx} uses raw '!' magic: {line}"
        compile(src, f"<colab_cell_{idx}>", "exec")


def test_notebook_drive_enabled_with_safe_fallback():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell2 = "".join(nb["cells"][2]["source"])
    assert "USE_DRIVE = True" in cell2
    assert "falling back to temporary Colab storage" in cell2


def test_notebook_cells_self_contained_and_clean_stop():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell3 = "".join(nb["cells"][3]["source"])
    cell4 = "".join(nb["cells"][4]["source"])
    cell5 = "".join(nb["cells"][5]["source"])
    cell6 = "".join(nb["cells"][6]["source"])

    assert "import os" in cell3
    assert "import os" in cell4
    assert "comfy.terminate()" in cell5
    assert "interrupted = True" in cell6
    assert "if not interrupted and rc != 0:" in cell6
    assert "@yellow_collab_bot" not in cell6


def test_notebook_sanitizes_multiline_token_in_cell1_and_cell6():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell1 = "".join(nb["cells"][1]["source"])
    cell6 = "".join(nb["cells"][6]["source"])
    for label, src in (("cell1", cell1), ("cell6", cell6)):
        assert "token_lines" in src, f"{label} missing multiline token sanitizer"
        assert 'replace("\\r", "\\n").splitlines()' in src, f"{label} missing CRLF split"


def test_notebook_supports_cpu_fallback():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell1 = "".join(nb["cells"][1]["source"])
    cell2 = "".join(nb["cells"][2]["source"])
    cell3 = "".join(nb["cells"][3]["source"])
    cell4 = "".join(nb["cells"][4]["source"])
    cell5 = "".join(nb["cells"][5]["source"])
    cell6 = "".join(nb["cells"][6]["source"])

    assert "USE_CPU = True" in cell1
    assert "FileNotFoundError" in cell1
    assert "No GPU found." not in cell1 or "raise RuntimeError(\"No GPU found" not in cell1
    assert 'os.path.ismount("/content/drive")' in cell2
    assert "credential propagation" in cell2
    assert "comfy_aimdo.control" in cell3
    assert "comfy_aimdo.control" in cell5
    assert "KeyboardInterrupt" in cell5
    assert 'v1-5-pruned-emaonly-fp16.safetensors' in cell4 and "USE_CPU" in cell4
    assert '"--cpu"' in cell5
    assert 'JOB_TIMEOUT' in cell6 and '"1800"' in cell6
    assert '"512"' in cell6
    assert "_get_secret_safe" in cell6


def test_notebook_matches_builder_script():
    before = NB_PATH.read_text(encoding="utf-8")
    subprocess.run([sys.executable, str(BUILDER_PATH)], check=True)
    after = NB_PATH.read_text(encoding="utf-8")
    assert after == before
