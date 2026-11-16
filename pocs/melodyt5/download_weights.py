"""Resumable Hugging Face download for the official MelodyT5 checkpoint."""

from __future__ import annotations

from pathlib import Path
import sys

from huggingface_hub import hf_hub_download


MINIMUM_EXPECTED_BYTES = 1_000_000_000


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: download_weights.py WEIGHTS_DIR")
    weights_dir = Path(sys.argv[1]).resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = Path(
        hf_hub_download(
            repo_id="sander-wood/melodyt5",
            filename="weights.pth",
            local_dir=weights_dir,
        )
    )
    if path.stat().st_size < MINIMUM_EXPECTED_BYTES:
        raise RuntimeError(
            f"Downloaded checkpoint is unexpectedly small: {path.stat().st_size} bytes"
        )
    print(path)


if __name__ == "__main__":
    main()
