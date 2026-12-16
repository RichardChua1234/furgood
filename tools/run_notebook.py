"""Execute the notebook's code cells in order and report any failure.

A notebook that has never been run is a promise, not a deliverable. This runs every code cell of
notebook/furgood_fur_good.ipynb exactly as written, in one shared namespace, and prints the output.
"""
from __future__ import annotations

import json
import pathlib
import sys
import traceback

NB = pathlib.Path("/opt/data/kaggle-aifurgood/notebook/furgood_fur_good.ipynb")
ns: dict = {"__name__": "__main__"}
cells = json.loads(NB.read_text())["cells"]
n_ok = 0
for i, c in enumerate(cells, 1):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "\n" not in src and len(c["source"]) > 1:      # tolerate un-terminated source lists
        src = "\n".join(c["source"])
    print(f"\n{'='*78}\nCELL {i}\n{'='*78}")
    try:
        exec(compile(src, f"<cell {i}>", "exec"), ns)
        n_ok += 1
    except Exception:
        print(f"!! CELL {i} FAILED")
        traceback.print_exc()
        sys.exit(1)
print(f"\n{'='*78}\nALL {n_ok} CODE CELLS EXECUTED CLEAN\n{'='*78}")
