"""Page through the hackathon's data listing to find where the Pawpularity photos live.

The first page is entirely petfinder-adoption-prediction/*; the notebook needs to know the exact mount
path it should look for, so this walks the paginated listing and reports the top-level directories.
"""
from __future__ import annotations

import csv
import io
import pathlib
import re
import subprocess
import sys
from collections import Counter

PY = subprocess.run(["bash", "-lc", "ls -d /opt/hermes/tools/python-3.14*/bin/python3 | head -1"],
                    capture_output=True, text=True).stdout.strip()
TOP: Counter[str] = Counter()
token = None
all_names: list[str] = []

for page in range(6):
    cmd = [PY, "-m", "kaggle", "competitions", "files", "petfinder-ai-fur-good",
           "--page-size", "200", "--csv"]
    if token:
        cmd += ["--page-token", token]
    env = {"PYTHONPATH": "/opt/data/pylibs", "HOME": "/opt/data/home", "PATH": "/usr/bin:/bin"}
    tok = None
    for line in pathlib.Path("/opt/data/.env").read_text().splitlines():
        if line.startswith("KAGGLE_API_TOKEN="):
            tok = line.split("=", 1)[1].strip().strip('"').strip("'")
    if tok:
        env["KAGGLE_API_TOKEN"] = tok
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    m = re.search(r"Next Page Token = (\S+)", out)
    token = m.group(1) if m else None
    body = out.split("\n", 1)[1] if out.startswith("Next Page Token") else out
    rows = list(csv.reader(io.StringIO(body)))
    names = [r[0] for r in rows[1:] if r and r[0] != "name"]
    all_names.extend(names)
    for n in names:
        TOP[n.split("/")[0]] += 1
    print(f"page {page + 1}: {len(names)} files, top dirs so far: {dict(TOP)}")
    if not token:
        print("  (no more pages)")
        break

print(f"\ntotal files seen: {len(all_names)}")
paw = [n for n in all_names if "pawpularity" in n.lower()]
print(f"pawpularity-related entries: {len(paw)}")
for n in paw[:5]:
    print("   ", n)
pathlib.Path("/opt/data/cache/scratch/comp_file_names.txt").write_text("\n".join(all_names))
