#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/python.sh -m pytest -q --junitxml=results/tests.xml
scripts/python.sh scripts/download_assets.py --images 160
scripts/python.sh scripts/extract_features.py --device cuda --batch-size 4
scripts/python.sh scripts/run_experiments.py --device cuda
scripts/python.sh scripts/make_report.py
scripts/python.sh scripts/verify_artifacts.py
