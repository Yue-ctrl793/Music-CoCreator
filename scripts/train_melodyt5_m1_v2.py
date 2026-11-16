"""Train the key-normalized MelodyT5 continuation SFT pilot (M1 v2).

Unlike the first pilot, checkpoint selection is not based on teacher-forced
NLL alone.  Every epoch is audited with fixed, low-temperature autoregressive
generations; ``best.pt`` follows a documented validity/key/continuity score,
while ``best_nll.pt`` is retained separately for diagnosis.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.abc_codec import abc_to_material
from pocs.melodyt5.adapter import _key_adherence
from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings
from pocs.melodyt5.m1 import (
    dataset_digest,
    encode_rows,
    evaluate_nll,
    read_jsonl,
    sampling_seed,
    save_partial_checkpoint,
    trainable_state,
    write_json,
)
from pocs.melodyt5.m1_v2 import stable_rows_v2
from pocs.melodyt5.training_validation import configure_scope, file_hash, validate_abc
from scripts.train_melodyt5_m1 import memory_snapshot, set_seed, train_epoch
from src.study.continuity import score_continuation
from src.study.models import MusicalMaterial


def continuation_material(full: MusicalMaterial, row: dict) -> MusicalMaterial:
    start_bar = int(row["seed_bars"])
    end_bar = start_bar + int(row["target_bars"])
    start, end = start_bar * 16, end_bar * 16
    return MusicalMaterial(
        material_id=f"audit:{row['id']}",
        start_bar=start_bar,
        bar_count=int(row["target_bars"]),
        notes=tuple(note for note in full.notes if start <= note.onset_step < end),
    )


@torch.no_grad()
def generation_audit(
    engine: MelodyT5Engine,
    rows: list[dict],
    *,
    master_seed: int,
    top_p: float,
    top_k: int,
    temperature: float,
) -> dict:
    """Fixed-seed free-generation audit; invalid attempts contribute zero."""
    engine._model.eval()
    records = []
    for index, row in enumerate(rows):
        record = {"id": row["id"], "valid": False}
        try:
            abc = engine.generate(
                row["prompt"],
                target_bars=int(row["target_bars"]),
                seed=sampling_seed(master_seed, row["id"], index),
                top_p=top_p,
                top_k=top_k,
                temperature=temperature,
            )
            total_bars = int(row["seed_bars"]) + int(row["target_bars"])
            validate_abc(abc, total_bars)
            full = abc_to_material(
                abc,
                material_id=f"audit:{row['id']}",
                bar_count=total_bars,
                origin="evaluation:m1-v2",
            )
            continuation = continuation_material(full, row)
            if not continuation.notes:
                raise ValueError("Generated continuation contains no notes")
            boundary = int(row["seed_bars"]) * 16
            seed_notes = tuple(note for note in full.notes if note.onset_step < boundary)
            continuity = score_continuation(
                seed_notes,
                continuation,
                steps_per_bar=16,
                segment_bars=min(4, continuation.bar_count),
                reference_bars=int(row["seed_bars"]),
            )["overall"]
            record.update(
                valid=True,
                key_adherence=_key_adherence(continuation.notes, row["model_key"]),
                continuity=continuity,
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)

    count = len(records)
    valid = [record for record in records if record["valid"]]
    valid_fraction = len(valid) / count if count else 0.0
    # Invalid generations are deliberately zeros: a model cannot improve its
    # score by producing one excellent continuation and many malformed ones.
    key_all = sum(record.get("key_adherence", 0.0) for record in records) / max(count, 1)
    continuity_all = sum(record.get("continuity", 0.0) for record in records) / max(count, 1)
    selection_score = 0.45 * valid_fraction + 0.40 * key_all + 0.15 * continuity_all
    return {
        "attempts": count,
        "valid": len(valid),
        "valid_fraction": valid_fraction,
        "key_adherence_valid_only": (
            sum(record["key_adherence"] for record in valid) / len(valid) if valid else None
        ),
        "key_adherence_all_attempts": key_all,
        "continuity_valid_only": (
            sum(record["continuity"] for record in valid) / len(valid) if valid else None
        ),
        "continuity_all_attempts": continuity_all,
        "selection_score": selection_score,
        "selection_formula": (
            "0.45*valid_fraction + 0.40*key_adherence_all_attempts + "
            "0.15*continuity_all_attempts"
        ),
        "records": records,
    }


def checkpoint_payload(
    model,
    *,
    args,
    report: dict,
    epoch: int,
    val_nll: float,
    generation: dict,
    train_rows: list[dict],
    val_rows: list[dict],
) -> dict:
    return {
        "format": "melodyt5-m1-v2-partial-v1",
        "scope": args.scope,
        "state": trainable_state(model),
        "base_weights_sha256": report["base_weights_sha256"],
        "dataset_sha256": report["dataset_sha256"],
        "epoch": epoch,
        "val_nll": val_nll,
        "validation_generation": generation,
        "normalization": {
            "major_model_key": "C major",
            "minor_model_key": "A minor",
            "abc": "conventional-key-signature",
        },
        "configuration": report["configuration"],
        "train_ids": [row["id"] for row in train_rows],
        "val_ids": [row["id"] for row in val_rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--scope", choices=["char-last", "context-last", "full"],
                        default="context-last")
    parser.add_argument("--train-limit", type=int, default=600)
    parser.add_argument("--val-limit", type=int, default=128)
    parser.add_argument("--train-max-per-song", type=int, default=2)
    parser.add_argument("--val-max-per-song", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--generation-min-delta", type=float, default=0.002)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--generation-eval-examples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    positive = (
        args.train_limit,
        args.val_limit,
        args.train_max_per_song,
        args.val_max_per_song,
        args.epochs,
        args.patience,
        args.accumulation,
        args.generation_eval_examples,
        args.top_k,
    )
    if any(value <= 0 for value in positive):
        parser.error("Count arguments must be positive")
    if args.learning_rate <= 0 or args.clip_norm <= 0 or args.temperature <= 0:
        parser.error("Learning rate, clip norm, and temperature must be positive")
    if not 0 < args.top_p <= 1 or args.generation_min_delta < 0:
        parser.error("Invalid sampling or checkpoint threshold")

    run_name = "melodyt5_m1_v2_preflight" if args.preflight_only else "melodyt5_m1_v2"
    output = (
        args.output
        or ROOT / "runs" / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {
        "status": "started",
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "output": str(output),
    }

    try:
        paths = [args.data / f"{split}.jsonl" for split in ("train", "val", "test")]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(path)
        verification_path = args.data / "verification.json"
        if not verification_path.exists():
            raise ValueError(
                "Missing verification.json. Run verify_emopia_windows.py before training."
            )
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        if verification.get("status") != "passed":
            raise ValueError(
                "Dataset verification did not pass; rebuild M1 v2 data before training"
            )
        all_train, all_val, all_test = (read_jsonl(path) for path in paths)
        for split, rows in (("train", all_train), ("val", all_val), ("test", all_test)):
            if any(row.get("split") != split for row in rows):
                raise ValueError(f"Rows in {split}.jsonl have incorrect split labels")
            if any(row.get("schema_version") != "melodyt5-m1-v2-keynorm" for row in rows):
                raise ValueError(f"{split}.jsonl is not an M1 v2 normalized dataset")
        song_sets = {
            split: {row["song_id"] for row in rows}
            for split, rows in (("train", all_train), ("val", all_val), ("test", all_test))
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if song_sets[left] & song_sets[right]:
                raise ValueError(f"Song leakage between {left} and {right}")

        train_rows = stable_rows_v2(
            all_train,
            limit=args.train_limit,
            seed=args.seed,
            max_per_song=args.train_max_per_song,
        )
        val_rows = stable_rows_v2(
            all_val,
            limit=args.val_limit,
            seed=args.seed + 1,
            max_per_song=args.val_max_per_song,
        )
        audit_rows = stable_rows_v2(
            all_val,
            limit=args.generation_eval_examples,
            seed=args.seed + 2,
            max_per_song=1,
        )
        if args.preflight_only:
            train_rows = train_rows[: min(len(train_rows), args.accumulation * 2)]
            val_rows = val_rows[: min(len(val_rows), 8)]
            audit_rows = audit_rows[: min(len(audit_rows), 2)]

        set_seed(args.seed)
        engine = MelodyT5Engine(MelodyT5Settings(device=args.device))
        engine._ensure_loaded()
        model, patchilizer, device = engine._model, engine._patchilizer, engine._device
        trainable = configure_scope(model, args.scope)
        train_encoded = encode_rows(patchilizer, train_rows)
        val_encoded = encode_rows(patchilizer, val_rows)
        optimizer = torch.optim.AdamW(
            trainable.values(), lr=args.learning_rate, weight_decay=args.weight_decay
        )

        report.update(
            device=str(device),
            trainable_parameters=sum(parameter.numel() for parameter in trainable.values()),
            total_parameters=sum(parameter.numel() for parameter in model.parameters()),
            train_rows=len(train_rows),
            val_rows=len(val_rows),
            audit_rows=len(audit_rows),
            train_songs=len({row["song_id"] for row in train_rows}),
            val_songs=len({row["song_id"] for row in val_rows}),
            train_model_keys={
                key: sum(row["model_key"] == key for row in train_rows)
                for key in ("C major", "A minor")
            },
            task_counts={
                task: sum(int(row["target_bars"]) == task for row in train_rows)
                for task in (2, 4)
            },
            dataset_sha256=dataset_digest(paths),
            base_weights_sha256=file_hash(engine.settings.weights_path),
            memory_after_load=memory_snapshot(device),
        )

        baseline_nll = evaluate_nll(model, val_encoded, device)
        baseline_generation = generation_audit(
            engine,
            audit_rows,
            master_seed=args.seed + 3,
            top_p=args.top_p,
            top_k=args.top_k,
            temperature=args.temperature,
        )
        report["m0_baseline"] = {
            "val_nll": baseline_nll["token_mean_nll"],
            "generation": baseline_generation,
        }

        history = []
        best_generation_score = -math.inf
        best_generation_epoch = 0
        best_nll = math.inf
        best_nll_epoch = 0
        bad_epochs = 0
        rng = random.Random(args.seed)
        epochs = 1 if args.preflight_only else args.epochs
        for epoch in range(1, epochs + 1):
            train_metrics = train_epoch(
                model,
                train_encoded,
                optimizer,
                device,
                accumulation=args.accumulation,
                clip_norm=args.clip_norm,
                rng=rng,
                max_update_groups=2 if args.preflight_only else None,
            )
            validation = evaluate_nll(model, val_encoded, device)
            generation = generation_audit(
                engine,
                audit_rows,
                master_seed=args.seed + 3,
                top_p=args.top_p,
                top_k=args.top_k,
                temperature=args.temperature,
            )
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": {
                    "token_mean_nll": validation["token_mean_nll"],
                    "tokens": validation["tokens"],
                },
                "autoregressive_validation": generation,
            }
            history.append(row)
            print(json.dumps(row), flush=True)

            payload = None
            if not args.preflight_only:
                payload = checkpoint_payload(
                    model,
                    args=args,
                    report=report,
                    epoch=epoch,
                    val_nll=validation["token_mean_nll"],
                    generation=generation,
                    train_rows=train_rows,
                    val_rows=val_rows,
                )
            if validation["token_mean_nll"] < best_nll:
                best_nll = validation["token_mean_nll"]
                best_nll_epoch = epoch
                if payload is not None:
                    save_partial_checkpoint(output / "best_nll.pt", payload)

            score = generation["selection_score"]
            if score > best_generation_score + args.generation_min_delta:
                best_generation_score = score
                best_generation_epoch = epoch
                bad_epochs = 0
                if payload is not None:
                    save_partial_checkpoint(output / "best.pt", payload)
            else:
                bad_epochs += 1
            if not args.preflight_only and bad_epochs >= args.patience:
                break

        if not args.preflight_only:
            final = history[-1]
            save_partial_checkpoint(
                output / "last.pt",
                checkpoint_payload(
                    model,
                    args=args,
                    report=report,
                    epoch=final["epoch"],
                    val_nll=final["validation"]["token_mean_nll"],
                    generation=final["autoregressive_validation"],
                    train_rows=train_rows,
                    val_rows=val_rows,
                ),
            )

        report.update(
            status="preflight_passed" if args.preflight_only else "complete",
            history=history,
            best_generation_epoch=best_generation_epoch,
            best_generation_score=best_generation_score,
            best_nll_epoch=best_nll_epoch,
            best_val_nll=best_nll,
            generation_beats_m0_baseline=(
                None
                if args.preflight_only
                else best_generation_score > baseline_generation["selection_score"]
            ),
            checkpoint=None if args.preflight_only else str(output / "best.pt"),
            diagnostic_nll_checkpoint=(
                None if args.preflight_only else str(output / "best_nll.pt")
            ),
            diagnostic_last_checkpoint=(
                None if args.preflight_only else str(output / "last.pt")
            ),
            final_memory=memory_snapshot(device),
            interpretation=(
                "Preflight only confirms execution."
                if args.preflight_only
                else (
                    "Use best.pt for M0/M1 v2 comparison. A lower NLL alone is not "
                    "evidence of better free generation; inspect generation_beats_m0_baseline "
                    "and run the blind evaluation."
                )
            ),
        )
    except Exception as exc:
        report.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        write_json(report_path, report)
        print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
