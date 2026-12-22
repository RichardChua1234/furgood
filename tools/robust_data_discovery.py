"""Second pass at data discovery: stop guessing the mount path, walk it and log the layout.

The v2 run showed the runtime mounts everything at /kaggle/input/competitions, not /kaggle/input/<slug>.
This replaces the two fixed glob depths with a bounded walk that (a) finds any CSV that is genuinely the
Pawpularity table, and (b) prints the directory tree it saw, so the log records the real layout.
"""
from __future__ import annotations

import json
import pathlib
import re

NB = pathlib.Path("/opt/data/kaggle-aifurgood/notebook/furgood_fur_good.ipynb")
nb = json.loads(NB.read_text())

NEW_BLOCK = '''# locate the permitted starter data. The runtime mount layout differs from the documented one
# (/kaggle/input/competitions), so walk the input tree, keep the CSVs that really are the Pawpularity
# table, and print the layout we saw so a future mismatch is visible in the log rather than silent.
def _looks_like_pawpularity(p):
    try:
        cols = pd.read_csv(p, nrows=1).columns.tolist()
    except Exception:
        return False
    return "Pawpularity" in cols and "Subject Focus" in cols

def find_pawpularity(verbose=True):
    import os
    seen_dirs, cands = [], []
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        depth = len(pathlib.Path(dirpath).relative_to("/kaggle/input").parts)
        if depth <= 3:
            seen_dirs.append(dirpath)
        for f in filenames:
            if f.lower().endswith(".csv"):
                cands.append(pathlib.Path(dirpath) / f)
        if depth >= 4:
            dirnames[:] = []          # do not descend into image folders
    if verbose:
        print(f"input tree ({len(seen_dirs)} dirs):", seen_dirs[:25])
        print(f"csv files seen: {len(cands)}")
    for p in cands:
        if _looks_like_pawpularity(p):
            return p.parent
    for cand in ["data/raw/petfinder-pawpularity-score"]:
        p = pathlib.Path(cand) / "train.csv"
        if p.exists() and _looks_like_pawpularity(p):
            return p.parent
    return None

PAWP = find_pawpularity()
'''

changed = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if "find_pawpularity" in src:
        head = src[:src.index("# locate the permitted starter data")]
        m = re.search(r"^PAWP = find_pawpularity\(\)$", src, re.M)
        assert m is not None, "PAWP assignment not found"
        tail = src[m.end():]
        cell["source"] = [l + "\n" for l in
                          (head.rstrip("\n") + "\n\n" + NEW_BLOCK.rstrip("\n") + tail).split("\n")]
        changed += 1

assert changed == 1, f"expected 1 cell rewritten, got {changed}"
NB.write_text(json.dumps(nb, indent=1))
print("rewrote the discovery block; first 12 lines of the cell now:")
for c in nb["cells"]:
    s = "".join(c["source"])
    if "find_pawpularity" in s:
        print("\n".join(s.split("\n")[:4]))
        break
