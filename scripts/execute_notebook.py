"""Execute the project notebook with progress messages and save its outputs."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "fruit_price_eda.ipynb"


def main() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)

    def on_cell_start(cell, cell_index, **_):
        if cell.get("cell_type") == "code":
            preview = "".join(cell.get("source", "")).strip().splitlines()
            label = preview[0][:90] if preview else "<empty>"
            print(f"START cell {cell_index:02d}: {label}", flush=True)

    def on_cell_complete(cell, cell_index, **_):
        if cell.get("cell_type") == "code":
            print(f"DONE  cell {cell_index:02d}", flush=True)
            nbformat.write(notebook, NOTEBOOK)

    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        on_cell_start=on_cell_start,
        on_cell_complete=on_cell_complete,
    )
    client.execute(cwd=str(ROOT))
    nbformat.write(notebook, NOTEBOOK)
    print(f"Executed and saved: {NOTEBOOK}", flush=True)


if __name__ == "__main__":
    main()
