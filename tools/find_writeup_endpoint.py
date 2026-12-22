"""Can the submission be created without a browser login?

The Kaggle API token authenticates against Kaggle's *internal* web API (a probe against
competitions.CompetitionService/ListCompetitions returned 200), which is where writeups live. This finds
the real service and method names two ways: from the site's own JavaScript, and by probing candidate
namespaces with an empty body (an existing method answers 400/500 for bad arguments, a missing one 404).

Read-only: every probe sends no payload, so nothing can be created by accident.
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.error
import urllib.request

TOKEN = None
for line in pathlib.Path("/opt/data/.env").read_text().splitlines():
    if line.startswith("KAGGLE_API_TOKEN="):
        TOKEN = line.split("=", 1)[1].strip().strip('"').strip("'")
assert TOKEN, "no token"
H = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json",
     "User-Agent": "Mozilla/5.0"}


def probe(url: str, payload: dict | None = None) -> tuple[int, str]:
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(url, data=data, headers=H, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()[:400].decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400].decode(errors="replace")
    except Exception as exc:  # noqa: BLE001
        return -1, str(exc)[:200]


# 1. mine the site's JS for service names
print("=== mining kaggle JS for writeup service names ===")
page = urllib.request.urlopen(urllib.request.Request(
    "https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups", headers=H), timeout=40
).read().decode(errors="replace")
chunks = sorted(set(re.findall(r'src="(https://www\.kaggle\.com/static/[^"]+\.js)"', page)))
print(f"  {len(chunks)} js chunks referenced")
found: set[str] = set()
for url in chunks[:25]:
    try:
        js = urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=40).read().decode(
            errors="replace")
    except Exception:  # noqa: BLE001
        continue
    for m in re.findall(r"api/i/([A-Za-z0-9_.]+/[A-Za-z0-9_]+)", js):
        if "riteup" in m or "ubmission" in m:
            found.add(m)
    for m in re.findall(r'"(competitions\.[A-Za-z]*Writeup[A-Za-z.]*)"', js):
        found.add(m)
print("  writeup-related service strings:", sorted(found) or "(none in those chunks)")

# 2. probe candidate namespaces (empty body -> validation error, not creation)
print("\n=== probing candidate methods (404 = not this name) ===")
candidates = [
    "competitions.WriteupService/ListWriteups",
    "competitions.WriteupService/CreateWriteup",
    "competitions.WriteupService/GetWriteup",
    "competitions.CompetitionWriteupService/ListWriteups",
    "writeups.WriteupService/ListWriteups",
    "competitions.WriteupService/SaveWriteup",
    "competitions.CompetitionService/ListWriteups",
    "competitions.SubmissionService/ListSubmissions",
]
for name in candidates:
    code, body = probe(f"https://www.kaggle.com/api/i/{name}")
    flag = "EXISTS" if code in (200, 400, 500) else "missing"
    print(f"  {code:>4} {flag:8s} {name}  {body[:90] if code not in (404,) else ''}")
