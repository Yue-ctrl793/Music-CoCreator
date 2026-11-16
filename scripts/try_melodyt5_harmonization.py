#!/usr/bin/env python3
"""Run MelodyT5's harmonization task without starting Streamlit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pocs.melodyt5.harmonization_adapter import (  # noqa: E402
    MelodyT5HarmonizationAdapter,
    MelodyT5HarmonizationError,
)
from src.study.seed_editor import cells_to_material, parse_number_notation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and rerank chord progressions with MelodyT5 harmonization."
    )
    parser.add_argument("--notation", default="2354|1351", help="Two-bar number notation seed.")
    parser.add_argument("--key", default="C major", help="Key such as 'C major' or 'A minor'.")
    parser.add_argument("--chords-per-bar", type=int, choices=(1, 2), default=2)
    parser.add_argument("--closing", action="store_true", help="Include cadence in reranking.")
    args = parser.parse_args()

    cells, onsets = parse_number_notation(
        args.notation,
        key=args.key,
        bar_count=2,
        return_onsets=True,
    )
    melody = cells_to_material(
        cells,
        forced_onsets=onsets,
        material_id="harmonization-cli-seed",
        bar_count=2,
    )
    try:
        candidates = MelodyT5HarmonizationAdapter().generate(
            melody,
            key=args.key,
            chords_per_bar=args.chords_per_bar,
            closing=args.closing,
        )
    except MelodyT5HarmonizationError as exc:
        raise SystemExit(f"Harmonization failed: {exc}") from exc

    for rank, candidate in enumerate(candidates, start=1):
        symbols = " | ".join(chord.symbol for chord in candidate.chords)
        scores = ", ".join(
            f"{name}={value:.2f}" for name, value in candidate.components.items()
        )
        print(f"{rank}. {symbols}")
        print(f"   overall={candidate.overall:.2f}; {scores}")


if __name__ == "__main__":
    main()
