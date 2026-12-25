#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Validate notebooks/quickstart.ipynb structure and Python cell syntax."""

import json
import pathlib

import pytest

_NOTEBOOK_PATH = (
    pathlib.Path(__file__).resolve().parent.parent.parent
    / "notebooks"
    / "quickstart.ipynb"
)


def _strip_notebook_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append("pass" if line.startswith((" ", "\t")) else "")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


@pytest.mark.unit
def test_quickstart_notebook_valid_nbformat_and_syntax():
    assert _NOTEBOOK_PATH.is_file(), f"Missing {_NOTEBOOK_PATH}"
    data = json.loads(_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert isinstance(data.get("cells"), list) and len(data["cells"]) >= 4

    code_cells = [cell for cell in data["cells"] if cell["cell_type"] == "code"]
    assert code_cells, "Notebook should contain at least one code cell"

    seen_ids = set()
    for idx, cell in enumerate(data["cells"]):
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id, f"Cell {idx} missing id"
        assert cell_id not in seen_ids, f"Duplicate cell id {cell_id}"
        seen_ids.add(cell_id)

    for idx, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        cleaned = _strip_notebook_magics(source)
        compile(cleaned, f"{_NOTEBOOK_PATH.name}#cell-{idx}", "exec")
