#!/bin/sh
# Rebuild the v1.5 look preview page into ./page (index.html + img-*.js).
# Run from anywhere inside the xstars repo: sh poc/v1.5-preview/make.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(git -C "$HERE" rev-parse --show-toplevel)
PY=${PYTHON:-$ROOT/.venv/bin/python}
cd "$HERE"
# The prototype imports XSTARS 1.4.0 (stats, CCK-8 fit, palettes), not the current package.
if [ ! -d v14/xstars ]; then mkdir -p v14 && git -C "$ROOT" archive 41b0a78 xstars | tar -x -C v14; fi
mkdir -p out page
"$PY" current.py   # v1.4 "before" figures: out/cur_*.png
"$PY" stress.py    # v1.4 long names, CJK, 8 groups: out/st_*.png
"$PY" batch.py     # every style x size x palette x frame: page/img-*.js
"$PY" build.py     # page/index.html
echo "Open $HERE/page/index.html"
