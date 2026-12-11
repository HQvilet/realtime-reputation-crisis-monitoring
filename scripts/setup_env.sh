#!/usr/bin/env bash
set -euo pipefail

if [ ! -f .env ]; then
  cp .env.example .env
fi

echo "[setup_env] Environment initialized from .env.example"
