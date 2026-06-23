#!/usr/bin/env bash
# One-command tour of the system on the lexical backend (no downloads, a few seconds).
# Run from the project root: bash scripts/run_demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

echo "############################################################"
echo "# 1. Ask a single grounded question"
echo "############################################################"
python3 -m groundedrag.cli ask "Who founded information theory?"

echo
echo "############################################################"
echo "# 2. Run the full quality harness over the sample QA set"
echo "############################################################"
python3 -m groundedrag.cli eval --config config/default.yaml --out runs/eval_report.json

echo
echo "############################################################"
echo "# 3. The headline case study: same accuracy, different grounding"
echo "############################################################"
python3 -m groundedrag.cli casestudy --config config/default.yaml
