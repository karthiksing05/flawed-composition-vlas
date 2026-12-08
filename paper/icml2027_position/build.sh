#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
~/flash/miniconda3/envs/tex/bin/tectonic --keep-logs main.tex
echo "[build] Built paper/icml2027_position/main.pdf ($(ls -lh main.pdf | awk '{print $5}'))"
grep -E 'Warning.*(undefined|multiply)' main.log | sort -u | head -20 || true
