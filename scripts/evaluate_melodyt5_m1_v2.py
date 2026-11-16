"""Compare M0 and key-normalized M1 v2 on held-out EMOPIA+ continuations.

Both models receive the same C-major/A-minor normalized seed.  Metrics are
computed in that canonical key; MIDI listening pairs are inverse-transposed to
the original source key and register before export.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.abc_codec import abc_to_material
from pocs.melodyt5.adapter import _key_adherence
from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings
from pocs.melodyt5.m1 import (
    apply_partial_state,
    encode_rows,
    evaluate_nll,
    read_jsonl,
    sampling_seed,
    shuffled_side,
    write_json,
)
from pocs.melodyt5.m1_v2 import (
    load_m1_v2_checkpoint,
    stable_rows_v2,
    transpose_material,
)
from pocs.melodyt5.training_validation import file_hash, validate_abc
from src.study.continuity import score_continuation
from src.study.media import render_midi_bytes
from src.study.models import MusicalMaterial, NoteEvent


def material_from_row_notes(
    row: dict,
    *,
    source: bool,
    seed_only: bool,
) -> MusicalMaterial:
    notes_field = "source_notes" if source else "notes"
    stop = int(row["seed_bars"]) * 16 if seed_only else (
        int(row["seed_bars"]) + int(row["target_bars"])
    ) * 16
    events = tuple(
        NoteEvent(
            note_id=f"row:{index}",
            onset_step=int(note["onset_step"]),
            duration_steps=min(int(note["duration_steps"]), stop - int(note["onset_step"])),
            pitch=int(note["pitch"]),
            velocity=int(note.get("velocity", 82)),
            origin="dataset:emopia+",
        )
        for index, note in enumerate(row[notes_field])
        if int(note["onset_step"]) < stop
    )
    return MusicalMaterial(
        material_id=f"{'source' if source else 'model'}:{row['id']}",
        start_bar=0,
        bar_count=int(row["seed_bars"]) if seed_only else (
            int(row["seed_bars"]) + int(row["target_bars"])
        ),
        notes=events,
    )


def continuation_material(full: MusicalMaterial, row: dict) -> MusicalMaterial:
    start_bar = int(row["seed_bars"])
    end_bar = start_bar + int(row["target_bars"])
    start, end = start_bar * 16, end_bar * 16
    return MusicalMaterial(
        material_id=f"continuation:{row['id']}",
        start_bar=start_bar,
        bar_count=int(row["target_bars"]),
        notes=tuple(note for note in full.notes if start <= note.onset_step < end),
    )


def output_metrics(abc: str, row: dict) -> tuple[dict, MusicalMaterial]:
    total_bars = int(row["seed_bars"]) + int(row["target_bars"])
    structure = validate_abc(abc, total_bars)
    full = abc_to_material(
        abc,
        material_id=f"generated:{row['id']}",
        bar_count=total_bars,
        origin="evaluation:m1-v2",
    )
    seed = material_from_row_notes(row, source=False, seed_only=True)
    continuation = continuation_material(full, row)
    if not continuation.notes:
        raise ValueError("Generated continuation contains no notes")
    continuity = score_continuation(
        seed.notes,
        continuation,
        steps_per_bar=16,
        segment_bars=min(4, continuation.bar_count),
        reference_bars=seed.bar_count,
    )
    section_start = continuation.start_bar * 16
    section_end = (continuation.start_bar + continuation.bar_count) * 16
    sounding_steps = set()
    for note in continuation.notes:
        sounding_steps.update(
            range(note.onset_step, min(section_end, note.onset_step + note.duration_steps))
        )
    return {
        "valid": True,
        "notes": len(continuation.notes),
        "notes_per_bar": len(continuation.notes) / continuation.bar_count,
        "sounding_coverage": len(sounding_steps) / (section_end - section_start),
        "rest_fraction": 1.0 - len(sounding_steps) / (section_end - section_start),
        "key_adherence": _key_adherence(continuation.notes, row["model_key"]),
        "continuity": continuity,
        "structure": structure,
    }, full


def inspect_structure(abc):
    """Report parser observations without repairing or accepting invalid output."""
    import re
    from music21 import converter
    result = {"barline_tokens": re.findall(r"\|:|::|:\||\[\||\|\||\|\]|\|", abc)}
    try:
        score = converter.parseData(abc, format="abc")
        part = list(score.parts)[0] if list(score.parts) else score
        measures = list(part.getElementsByClass("Measure"))
        result.update(parsed_bars=len(measures), measures=[
            {"index": i + 1, "beats": float(m.highestTime),
             "events": [{"offset": float(n.getOffsetInHierarchy(m)),
                         "duration": float(n.quarterLength), "event": str(n)}
                        for n in m.recurse().notesAndRests]}
            for i, m in enumerate(measures)])
    except Exception as exc:
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
    return result


def generate_set(engine, rows: list[dict], args, label: str) -> list[dict]:
    outputs = []
    for row in rows:
        for sample_index in range(args.samples_per_seed):
            seed = sampling_seed(args.seed, row["id"], sample_index)
            record = {
                "model": label,
                "row_id": row["id"],
                "sample_index": sample_index,
                "sampling_seed": seed,
                "source_key": row["source_key"],
                "model_key": row["model_key"],
                "target_bars": row["target_bars"],
            }
            trace = [] if args.trace_patches or args.constrain_bars else None
            try:
                abc = engine.generate(
                    row["prompt"],
                    target_bars=int(row["target_bars"]),
                    seed=seed,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    temperature=args.temperature,
                    trace=trace,
                    enforce_bar_duration=args.constrain_bars,
                    max_bar_attempts=args.max_bar_attempts,
                )
                record["abc"] = abc  # Preserve output even if validation fails.
                metrics, normalized_full = output_metrics(abc, row)
                source_full = transpose_material(
                    normalized_full,
                    -int(row["transpose_to_model"]),
                    material_id=f"source-key:{label}:{row['id']}",
                    origin=f"evaluation:{label}",
                )
                record.update(
                    abc=abc,
                    metrics=metrics,
                    source_full_material=source_full,
                )
            except Exception as exc:
                record.update(
                    abc=record.get("abc"),
                    metrics={"valid": False},
                    error=f"{type(exc).__name__}: {exc}",
                    source_full_material=None,
                )
            if trace is not None:
                record["patch_trace"] = trace
                record["bar_attempts"] = len(trace)
                record["rejected_bar_attempts"] = sum(p.get("rejection") is not None for p in trace)
                record["first_attempt_bars"] = sum(p.get("bar_attempt") == 1 for p in trace)
                record["first_attempt_bars_accepted"] = sum(
                    p.get("bar_attempt") == 1 and p.get("accepted", False) for p in trace)
                record["seed_abc"] = row["seed_abc"]
                record["reference_target_abc"] = row["target_abc"]
                reconstructed = "X:1\n" + row["seed_abc"].strip() + "\n" + "".join(
                    p["text"] for p in trace if not p["starts_with_eos"] and p.get("accepted", True))
                record["partial_abc"] = reconstructed
                record["structure_diagnostic"] = inspect_structure(record.get("abc") or reconstructed)
                record["reference_structure"] = inspect_structure(
                    "X:1\n" + row["seed_abc"] + row["target_abc"])
                # Save after each attempt so interruption cannot erase diagnostics.
                with (args.output / "diagnostic_attempts.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(public_record(record), ensure_ascii=False) + "\n")
            outputs.append(record)
            print(
                json.dumps(
                    {key: value for key, value in record.items() if key != "source_full_material"}
                ),
                flush=True,
            )
    return outputs


def public_record(record: dict) -> dict:
    return {key: value for key, value in record.items() if key != "source_full_material"}


def metric_summary(records: list[dict]) -> dict:
    valid = [record for record in records if record["metrics"]["valid"]]
    summary = {
        "attempts": len(records),
        "valid": len(valid),
        "valid_fraction": len(valid) / len(records) if records else 0.0,
    }
    for name in ("notes_per_bar", "sounding_coverage", "rest_fraction", "key_adherence"):
        values = [record["metrics"][name] for record in valid]
        summary[name] = statistics.mean(values) if values else None
    continuity = [record["metrics"]["continuity"]["overall"] for record in valid]
    summary["continuity_overall"] = statistics.mean(continuity) if continuity else None
    summary["key_adherence_all_attempts"] = (
        sum(record["metrics"].get("key_adherence", 0.0) for record in records)
        / len(records)
        if records
        else 0.0
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--nll-limit", type=int, default=280)
    parser.add_argument("--samples-per-seed", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--bpm", type=float, default=100.0)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--constrain-bars", action="store_true")
    parser.add_argument("--max-bar-attempts", type=int, default=5)
    parser.add_argument("--trace-patches", action="store_true",
                        help="Save raw patches and parsed measure durations for diagnosis")
    args = parser.parse_args()
    if args.max_bar_attempts < 1:
        parser.error("max-bar-attempts must be positive")
    if min(args.examples, args.nll_limit, args.samples_per_seed, args.top_k) <= 0:
        parser.error("Counts and top-k must be positive")
    if not 0 < args.top_p <= 1 or args.temperature <= 0:
        parser.error("Invalid sampling settings")

    output = (
        args.output
        or ROOT / "runs" / f"melodyt5_m1_v2_eval_{time.strftime('%Y%m%d_%H%M%S')}"
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    args.output = output
    pair_dir = output / "blind_pairs"
    pair_dir.mkdir()

    verification_path = args.data / "verification.json"
    if not verification_path.exists():
        raise ValueError("Missing verification.json for M1 v2 evaluation data")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("status") != "passed":
        raise ValueError("M1 v2 evaluation data did not pass independent verification")
    test_rows = read_jsonl(args.data / f"{args.split}.jsonl")
    if any(row.get("schema_version") != "melodyt5-m1-v2-keynorm" for row in test_rows):
        raise ValueError("Evaluation data is not M1 v2 key-normalized data")
    listening_rows = stable_rows_v2(
        test_rows, limit=args.examples, seed=args.seed, max_per_song=1
    )
    nll_rows = stable_rows_v2(
        test_rows, limit=args.nll_limit, seed=args.seed + 1, max_per_song=2
    )

    engine = MelodyT5Engine(MelodyT5Settings(device=args.device))
    engine._ensure_loaded()
    encoded = encode_rows(engine._patchilizer, nll_rows)
    base_hash = file_hash(engine.settings.weights_path)
    checkpoint = load_m1_v2_checkpoint(args.checkpoint)
    if checkpoint["base_weights_sha256"] != base_hash:
        raise ValueError("M1 v2 checkpoint was trained from a different base checkpoint")

    m0_nll = evaluate_nll(engine._model, encoded, engine._device)
    m0 = generate_set(engine, listening_rows, args, "m0")
    apply_partial_state(engine._model, checkpoint["state"])
    engine._model.eval()
    m1_nll = evaluate_nll(engine._model, encoded, engine._device)
    m1 = generate_set(engine, listening_rows, args, "m1_v2")

    m0_by_key = {(row["row_id"], row["sample_index"]): row for row in m0}
    m1_by_key = {(row["row_id"], row["sample_index"]): row for row in m1}
    answer_key = []
    rating_rows = []
    pair_index = 0
    for row in listening_rows:
        source_seed = material_from_row_notes(row, source=True, seed_only=True)
        for sample_index in range(args.samples_per_seed):
            key = (row["id"], sample_index)
            left, right = m0_by_key[key], m1_by_key[key]
            if not left["metrics"]["valid"] or not right["metrics"]["valid"]:
                continue
            pair_index += 1
            pair_id = f"pair_{pair_index:03d}"
            swap = shuffled_side(args.seed, pair_id)
            models = ("m1_v2", "m0") if swap else ("m0", "m1_v2")
            records = {"m0": left, "m1_v2": right}
            (pair_dir / f"{pair_id}_seed.mid").write_bytes(
                render_midi_bytes([source_seed], steps_per_beat=4, bpm=args.bpm,
                                  end_step=int(row["seed_bars"]) * 16)
            )
            for side, model_name in zip(("A", "B"), models):
                (pair_dir / f"{pair_id}_{side}.mid").write_bytes(
                    render_midi_bytes(
                        [records[model_name]["source_full_material"]],
                        steps_per_beat=4,
                        bpm=args.bpm,
                        end_step=(int(row["seed_bars"]) + int(row["target_bars"])) * 16,
                    )
                )
            answer_key.append(
                {
                    "pair_id": pair_id,
                    "row_id": row["id"],
                    "sample_index": sample_index,
                    "source_key": row["source_key"],
                    "A": models[0],
                    "B": models[1],
                }
            )
            rating_rows.append(
                {
                    "pair_id": pair_id,
                    "preferred": "",
                    "continuity_A_1_to_5": "",
                    "continuity_B_1_to_5": "",
                    "musical_quality_A_1_to_5": "",
                    "musical_quality_B_1_to_5": "",
                    "comments_optional": "",
                }
            )

    with (output / "ratings.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(rating_rows[0]) if rating_rows else ["pair_id", "preferred"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rating_rows)
    write_json(output / "answer_key.json", answer_key)
    write_json(
        output / "raw_outputs.json",
        {
            "m0": [public_record(record) for record in m0],
            "m1_v2": [public_record(record) for record in m1],
        },
    )
    m0_summary, m1_summary = metric_summary(m0), metric_summary(m1)
    gate = {
        "validity_not_regressed_more_than_5_points": (
            m1_summary["valid_fraction"] >= m0_summary["valid_fraction"] - 0.05
        ),
        "key_adherence_valid_at_least_0_90": (
            (m1_summary["key_adherence"] or 0.0) >= 0.90
        ),
        "key_adherence_not_worse_than_m0": (
            (m1_summary["key_adherence"] or 0.0) >= (m0_summary["key_adherence"] or 0.0)
        ),
    }
    gate["passed"] = all(gate.values())
    summary = {
        "activity_policy": ({"max_consecutive_silent_bars": 1,
                             "max_silent_bar_fraction": 0.5,
                             "extreme_sparse": "coverage < 0.25 AND notes <= continuation bars"}
                            if args.constrain_bars else None),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "base_weights_sha256": base_hash,
        "checkpoint": {key: value for key, value in checkpoint.items() if key != "state"},
        "heldout_nll": {
            "m0": m0_nll["token_mean_nll"],
            "m1_v2": m1_nll["token_mean_nll"],
            "delta_m1_v2_minus_m0": m1_nll["token_mean_nll"] - m0_nll["token_mean_nll"],
            "examples": len(nll_rows),
        },
        "generation": {"m0": m0_summary, "m1_v2": m1_summary},
        "engineering_gate": gate,
        "blind_pairs": len(answer_key),
        "interpretation": (
            "The engineering gate checks that SFT did not repeat the M1 v1 validity/key "
            "regression. Blind ratings are still required for musical-quality claims."
        ),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
