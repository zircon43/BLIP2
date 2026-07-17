#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/reproduce.sh
scripts/python.sh scripts/refine_rank.py
scripts/python.sh scripts/make_final_report.py
scripts/python.sh scripts/verify_complete.py
