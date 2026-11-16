#!/usr/bin/env python3
"""Build an auditable M1 candidate pool for RSFT/DPO preference labeling.

This script deliberately does not choose winners. It samples structurally valid,
key-adherent continuations from the frozen M1 checkpoint, exports listening MIDI,
and writes both a manual-rating sheet and machine-readable judge requests.

Recommended workflow:
  1. Pilot on ``val`` and listen to a small number of seeds.
  2. Finalize and audit the judge rubric.
  3. Build the actual preference-training pool from ``train``.
  4. Keep ``test`` untouched for the final M0/M1/M2/M3 comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings
from pocs.melodyt5.m1 import (
    apply_partial_state,
    read_jsonl,
    sampling_seed,
    write_json,
)
from pocs.melodyt5.m1_v2 import (
    load_m1_v2_checkpoint,
    stable_rows_v2,
    transpose_material,
)
from pocs.melodyt5.training_validation import file_hash
from scripts.evaluate_melodyt5_m1_v2 import (
    material_from_row_notes,
    output_metrics,
)
from src.study.media import render_midi_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/processed/pop909_m1_keynorm_v2",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/melodyt5_m1_pop909_v2_full/best.pt",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--candidates-per-seed", type=int, default=6)
    parser.add_argument(
        "--max-attempts-per-seed",
        type=int,
        default=30,
        help="Sampling attempts, including invalid and duplicate outputs.",
    )
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
        help="Moderate diversity without manufacturing obviously poor rejected samples.",
    )
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-bar-attempts", type=int, default=5)
    parser.add_argument("--min-key-adherence", type=float, default=0.90)
    parser.add_argument("--bpm", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=20261015)
    args = parser.parse_args()

    counts = (
        args.seeds,
        args.candidates_per_seed,
        args.max_attempts_per_seed,
        args.max_bar_attempts,
        args.top_k,
    )
    if min(counts) <= 0:
        parser.error("Counts and top-k must be positive")
    if args.max_attempts_per_seed < args.candidates_per_seed:
        parser.error("max-attempts-per-seed cannot be smaller than candidates-per-seed")
    if not 0 < args.top_p <= 1 or args.temperature <= 0:
        parser.error("Invalid sampling settings")
    if not 0 <= args.min_key_adherence <= 1:
        parser.error("min-key-adherence must be between 0 and 1")
    if args.bpm <= 0:
        parser.error("bpm must be positive")
    return args


def jsonl_write(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def continuation_signature(metrics: dict, full_material, row: dict) -> tuple[tuple[int, int, int], ...]:
    """Return a model-key signature for duplicate removal."""

    start = int(row["seed_bars"]) * 16
    end = start + int(row["target_bars"]) * 16
    return tuple(
        (note.onset_step - start, note.duration_steps, note.pitch)
        for note in full_material.notes
        if start <= note.onset_step < end
    )


def compact_metrics(metrics: dict) -> dict:
    continuity = metrics["continuity"]
    return {
        "notes": metrics["notes"],
        "notes_per_bar": round(float(metrics["notes_per_bar"]), 6),
        "sounding_coverage": round(float(metrics["sounding_coverage"]), 6),
        "rest_fraction": round(float(metrics["rest_fraction"]), 6),
        "key_adherence": round(float(metrics["key_adherence"]), 6),
        # Preference judges receive independent evidence, never the app's
        # aggregate reranking score or its fixed weights.
        "continuity_components": continuity["components"],
    }


def make_output(args: argparse.Namespace) -> Path:
    output = args.output or (
        ROOT
        / "runs"
        / f"melodyt5_m1_preference_pool_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "listening").mkdir()
    return output


def main() -> int:
    args = parse_args()
    output = make_output(args)

    verification_path = args.data / "verification.json"
    if not verification_path.exists():
        raise ValueError(f"Missing independent verification report: {verification_path}")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("status") != "passed":
        raise ValueError("The prepared POP909 data did not pass independent verification")

    rows = read_jsonl(args.data / f"{args.split}.jsonl")
    if any(row.get("schema_version") != "melodyt5-m1-v2-keynorm" for row in rows):
        raise ValueError("Preference data is not M1 v2 key-normalized data")
    selected_rows = stable_rows_v2(
        rows,
        limit=args.seeds,
        seed=args.seed,
        max_per_song=1,
    )
    if not selected_rows:
        raise ValueError(f"No rows were selected from the {args.split!r} split")

    engine = MelodyT5Engine(MelodyT5Settings(device=args.device))
    engine._ensure_loaded()
    checkpoint = load_m1_v2_checkpoint(args.checkpoint)
    base_hash = file_hash(engine.settings.weights_path)
    if checkpoint["base_weights_sha256"] != base_hash:
        raise ValueError("M1 checkpoint was trained from a different MelodyT5 base checkpoint")
    apply_partial_state(engine._model, checkpoint["state"])
    engine._model.eval()

    candidate_rows: list[dict] = []
    judge_requests: list[dict] = []
    manual_rows: list[dict] = []
    seed_summaries: list[dict] = []

    for seed_index, row in enumerate(selected_rows, 1):
        seed_id = f"seed_{seed_index:03d}"
        seed_file = output / "listening" / f"{seed_id}_seed.mid"
        source_seed = material_from_row_notes(row, source=True, seed_only=True)
        seed_file.write_bytes(
            render_midi_bytes(
                [source_seed],
                steps_per_beat=4,
                bpm=args.bpm,
                end_step=int(row["seed_bars"]) * 16,
            )
        )

        candidates: list[dict] = []
        signatures: set[tuple[tuple[int, int, int], ...]] = set()
        failure_counts: dict[str, int] = {}

        for attempt_index in range(args.max_attempts_per_seed):
            if len(candidates) >= args.candidates_per_seed:
                break
            sample_seed = sampling_seed(args.seed, row["id"], attempt_index)
            try:
                abc = engine.generate(
                    row["prompt"],
                    target_bars=int(row["target_bars"]),
                    seed=sample_seed,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    temperature=args.temperature,
                    enforce_bar_duration=True,
                    max_bar_attempts=args.max_bar_attempts,
                )
                metrics, normalized_full = output_metrics(abc, row)
                if float(metrics["key_adherence"]) < args.min_key_adherence:
                    raise ValueError(
                        f"key_adherence_below_{args.min_key_adherence:.2f}"
                    )
                signature = continuation_signature(metrics, normalized_full, row)
                if not signature:
                    raise ValueError("empty_continuation")
                if signature in signatures:
                    raise ValueError("duplicate_continuation")
                signatures.add(signature)

                candidate_index = len(candidates) + 1
                candidate_id = f"{seed_id}_candidate_{candidate_index:02d}"
                source_full = transpose_material(
                    normalized_full,
                    -int(row["transpose_to_model"]),
                    material_id=f"source-key:{candidate_id}",
                    origin="preference-pool:m1",
                )
                midi_file = output / "listening" / f"{candidate_id}.mid"
                midi_file.write_bytes(
                    render_midi_bytes(
                        [source_full],
                        steps_per_beat=4,
                        bpm=args.bpm,
                        end_step=(int(row["seed_bars"]) + int(row["target_bars"])) * 16,
                    )
                )
                record = {
                    "seed_id": seed_id,
                    "candidate_id": candidate_id,
                    "row_id": row["id"],
                    "song_id": row["song_id"],
                    "split": args.split,
                    "source_key": row["source_key"],
                    "model_key": row["model_key"],
                    "seed_bars": int(row["seed_bars"]),
                    "target_bars": int(row["target_bars"]),
                    "sampling_seed": sample_seed,
                    "attempt_index": attempt_index,
                    "seed_abc": row["seed_abc"],
                    "generated_full_abc": abc,
                    "metrics": compact_metrics(metrics),
                    "seed_midi": str(seed_file.relative_to(output)),
                    "candidate_midi": str(midi_file.relative_to(output)),
                }
                candidates.append(record)
                candidate_rows.append(record)
                manual_rows.append(
                    {
                        "seed_id": seed_id,
                        "candidate_id": candidate_id,
                        "continuity_1_to_5": "",
                        "musical_quality_1_to_5": "",
                        "comments_optional": "",
                    }
                )
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                failure_counts[reason] = failure_counts.get(reason, 0) + 1

        # Do not expose an existing aggregate reranking score as the judge's label.
        # The individual measurements remain evidence that the judge may weigh
        # together with the complete seed and continuation.
        judge_requests.append(
            {
                "seed_id": seed_id,
                "row_id": row["id"],
                "source_key": row["source_key"],
                "model_key": row["model_key"],
                "seed_bars": int(row["seed_bars"]),
                "target_bars": int(row["target_bars"]),
                "seed_abc": row["seed_abc"],
                "candidates": [
                    {
                        "candidate_id": candidate["candidate_id"],
                        "generated_full_abc": candidate["generated_full_abc"],
                        "measurements": candidate["metrics"],
                    }
                    for candidate in candidates
                ],
            }
        )
        seed_summaries.append(
            {
                "seed_id": seed_id,
                "row_id": row["id"],
                "requested_candidates": args.candidates_per_seed,
                "usable_candidates": len(candidates),
                "attempts": min(args.max_attempts_per_seed, sum(failure_counts.values()) + len(candidates)),
                "failure_counts": failure_counts,
            }
        )
        print(
            json.dumps(
                {
                    "seed": seed_id,
                    "row_id": row["id"],
                    "usable": len(candidates),
                    "requested": args.candidates_per_seed,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    jsonl_write(output / "candidates.jsonl", candidate_rows)
    jsonl_write(output / "judge_requests.jsonl", judge_requests)
    with (output / "manual_ratings.csv").open("x", newline="", encoding="utf-8") as handle:
        fields = [
            "seed_id",
            "candidate_id",
            "continuity_1_to_5",
            "musical_quality_1_to_5",
            "comments_optional",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manual_rows)

    with (output / "manual_seed_preferences.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "seed_id",
            "preferred_candidate_id",
            "runner_up_candidate_id_optional",
            "all_candidates_unacceptable_yes_no",
            "comments_optional",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                "seed_id": row["seed_id"],
                "preferred_candidate_id": "",
                "runner_up_candidate_id_optional": "",
                "all_candidates_unacceptable_yes_no": "",
                "comments_optional": "",
            }
            for row in seed_summaries
        )

    complete_seeds = sum(
        row["usable_candidates"] == args.candidates_per_seed for row in seed_summaries
    )
    checkpoint_hash = file_hash(args.checkpoint)
    summary = {
        "status": "complete" if complete_seeds == len(seed_summaries) else "partial",
        "purpose": "M1 preference-pool pilot" if args.split == "val" else "M1 preference-training pool",
        "warning": (
            "Validation candidates are for rubric calibration only; do not train M2/M3 on them."
            if args.split == "val"
            else "Training candidates may be used for M2/M3 after judge calibration."
        ),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": checkpoint_hash,
            "scope": checkpoint["scope"],
            "base_weights_sha256": checkpoint["base_weights_sha256"],
            "trainable_tensors": len(checkpoint["state"]),
        },
        "selected_seeds": len(seed_summaries),
        "complete_seeds": complete_seeds,
        "usable_candidates": len(candidate_rows),
        "seed_summaries": seed_summaries,
        "outputs": {
            "candidate_records": "candidates.jsonl",
            "judge_inputs": "judge_requests.jsonl",
            "manual_candidate_ratings": "manual_ratings.csv",
            "manual_seed_preferences": "manual_seed_preferences.csv",
            "listening_directory": "listening/",
        },
        "label_policy": (
            "No winner is selected by this script. Existing measurements are evidence, "
            "not preference labels."
        ),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
