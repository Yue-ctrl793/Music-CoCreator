"""Create the local GPT-2 shell required by MelodyT5's shared-weight setup."""

from __future__ import annotations

from pathlib import Path
import sys

from transformers import GPT2Config, GPT2Model


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: create_random_model.py VENDOR_DIR")
    vendor_dir = Path(sys.argv[1]).resolve()
    config = GPT2Config(
        num_hidden_layers=9,
        max_length=256,
        max_position_embeddings=256,
        vocab_size=1,
    )
    GPT2Model(config).save_pretrained(vendor_dir / "random_model")


if __name__ == "__main__":
    main()
