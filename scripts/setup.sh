#!/usr/bin/env bash
# TradeOS source install on macOS and Linux (spec 9.1). NOT RUN: the build host is Windows.
#   ./scripts/setup.sh          # then:  .venv/bin/tradeos ui
#   ./scripts/setup.sh --skip-web
set -euo pipefail
cd "$(dirname "$0")/.."
skip_web=0; [ "${1:-}" = "--skip-web" ] && skip_web=1

command -v python3 >/dev/null || { echo "python3 not found: install Python 3.11 or newer" >&2; exit 1; }
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || { echo "Python 3.11 or newer is required" >&2; exit 1; }

echo "[1/5] Python environment"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e ".[dev]"

if [ "$skip_web" = 0 ]; then
  echo "[2/5] Web app (npm install, build)"
  command -v npm >/dev/null || { echo "npm not found: install Node.js LTS or use --skip-web" >&2; exit 1; }
  (cd web && { [ -f package-lock.json ] && npm ci --no-audit --no-fund || npm install --no-audit --no-fund; } && npm run build)
else
  echo "[2/5] Web app skipped"
fi

echo "[3/5] Data folders and instruments"
.venv/bin/tradeos init

echo "[4/5] Keys file"
[ -f .env ] || { cp .env.example .env; echo "created .env (no key is required for the demo)"; }

echo "[5/5] Offline demo check"
.venv/bin/tradeos demo

echo; echo "Done. Start the app with:  .venv/bin/tradeos ui"
