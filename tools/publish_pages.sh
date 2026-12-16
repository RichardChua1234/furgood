#!/usr/bin/env bash
# Publish the static build to GitHub Pages.
#
# The site/ directory is the single source of truth; this syncs it to docs/ (which GitHub Pages serves
# from the main branch) and pushes. The build is fully static: scoring happens in the visitor's browser
# against the same exported model JSON the FastAPI service uses, and the ledger lives in localStorage.
# `tools/compare_backends.py` proves the two backends return identical verdicts.
set -euo pipefail

REPO=/opt/data/kaggle-aifurgood
cd "$REPO"

git add -A
if ! git diff --cached --quiet; then
  git commit -q -m "Fur Good: two interchangeable backends + validated Photo Coach

- site/api.js: browser-side evaluator for the claim/ask/checkout/ledger endpoints using the
  same exported model JSON as app/server.py; falls back automatically when no API is present
- tools/compare_backends.py: sends identical inputs down both paths and diffs the verdicts
- photo coach: measurements validated against controlled ground truth, advice only from
  measurements that passed (see README; centre_brightness dropped for measuring nothing)"
fi

rm -rf docs
mkdir -p docs
cp -r site/. docs/
# Pages should not try to render the Jekyll pipeline over these files
touch docs/.nojekyll

git add -A docs
if ! git diff --cached --quiet; then
  git commit -q -m "Publish the static build to GitHub Pages (docs/)"
fi
git push -q origin main
echo "pushed."

# enable Pages from main:/docs (idempotent: an existing config returns 409 and is fine)
if ! gh api repos/RichardChua1234/furgood/pages >/dev/null 2>&1; then
  gh api -X POST repos/RichardChua1234/furgood/pages \
    -f 'source[branch]=main' -f 'source[path]=/docs' >/dev/null && echo "Pages enabled."
else
  echo "Pages already configured."
fi
gh api repos/RichardChua1234/furgood/pages --jq '{url: .html_url, status: .status, branch: .source.branch, path: .source.path}'
