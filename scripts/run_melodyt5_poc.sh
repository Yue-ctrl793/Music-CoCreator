#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv-melodyt5"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "MelodyT5 POC is not set up. Run ./scripts/setup_melodyt5_poc.sh first."
  exit 1
fi

cd "$PROJECT_ROOT"
exec "$VENV_DIR/bin/python" -m streamlit run "$PROJECT_ROOT/pocs/melodyt5/app.py" "$@"
