#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POC_ROOT="$PROJECT_ROOT/pocs/melodyt5"
VENV_DIR="$PROJECT_ROOT/.venv-melodyt5"
VENDOR_PARENT="$POC_ROOT/vendor"
VENDOR_DIR="$VENDOR_PARENT/melodyt5"
WEIGHTS_DIR="$POC_ROOT/weights"
ARCHIVE_PATH="$VENDOR_PARENT/melodyt5-main.zip"

if command -v python >/dev/null 2>&1 && python -c 'import torch' >/dev/null 2>&1; then
  BASE_PYTHON="$(command -v python)"
else
  BASE_PYTHON="$(command -v python3)"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]] || \
  ! "$VENV_DIR/bin/python" -c 'import torch' >/dev/null 2>&1; then
  "$BASE_PYTHON" -m venv --clear --system-site-packages "$VENV_DIR"
fi
if ! "$VENV_DIR/bin/python" -c \
  'import torch, transformers, unidecode, music21, mido, streamlit, huggingface_hub, openai' >/dev/null 2>&1; then
  "$VENV_DIR/bin/python" -m pip install -r "$POC_ROOT/requirements.txt"
fi

mkdir -p "$VENDOR_PARENT" "$WEIGHTS_DIR"
if [[ ! -f "$VENDOR_DIR/utils.py" ]]; then
  curl -L --fail --retry 3 \
    https://codeload.github.com/sanderwood/melodyt5/zip/refs/heads/main \
    -o "$ARCHIVE_PATH"
  unzip -q -o "$ARCHIVE_PATH" -d "$VENDOR_PARENT"
  mv "$VENDOR_PARENT/melodyt5-main" "$VENDOR_DIR"
  rm "$ARCHIVE_PATH"
fi

if [[ ! -f "$VENDOR_DIR/random_model/config.json" ]]; then
  "$VENV_DIR/bin/python" "$POC_ROOT/create_random_model.py" "$VENDOR_DIR"
fi

WEIGHTS_BYTES=0
if [[ -f "$WEIGHTS_DIR/weights.pth" ]]; then
  WEIGHTS_BYTES="$(stat -f%z "$WEIGHTS_DIR/weights.pth")"
fi
if (( WEIGHTS_BYTES < 1000000000 )); then
  echo "Downloading the official MelodyT5 checkpoint (about 1.36 GB)..."
  "$VENV_DIR/bin/python" "$POC_ROOT/download_weights.py" "$WEIGHTS_DIR"
fi

echo "MelodyT5 POC is ready. Run ./scripts/run_melodyt5_poc.sh"
