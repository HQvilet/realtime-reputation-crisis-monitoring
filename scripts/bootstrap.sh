#!/usr/bin/env bash
set -euo pipefail

echo "[bootstrap] Creating Python virtual environment..."
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "[bootstrap] Environment ready."
