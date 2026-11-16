"""Run a conservative EMOPIA+ supervised-fine-tuning pilot for MelodyT5.

The default scope trains only the last context block and last character block.
Use --preflight-only first to measure real-data memory and throughput without
saving a research checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings
from pocs.melodyt5.m1 import (
    dataset_digest,
    encode_rows,
    evaluate_nll,
    read_jsonl,
    save_partial_checkpoint,
    stable_rows,
    trainable_state,
    write_json,
)
from pocs.melodyt5.training_validation import (
    collate,
    configure_scope,
    file_hash,
    sequence_logps,
)


def memory_snapshot(device: torch.device) -> dict:
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = {
        # macOS reports bytes; Linux reports KiB.
        "process_max_rss_mb": raw_rss / (2**20 if sys.platform == "darwin" else 1024),
    }
    if device.type == "cuda":
        row.update(
            cuda_allocated_mb=torch.cuda.memory_allocated(device) / 2**20,
            cuda_reserved_mb=torch.cuda.memory_reserved(device) / 2**20,
            cuda_peak_allocated_mb=torch.cuda.max_memory_allocated(device) / 2**20,
            cuda_peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 2**20,
        )
    elif device.type == "mps" and hasattr(torch, "mps"):
        row["mps_current_allocated_mb"] = torch.mps.current_allocated_memory() / 2**20
        if hasattr(torch.mps, "driver_allocated_memory"):
            row["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return row


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model,
    encoded: list[dict],
    optimizer,
    device,
    *,
    accumulation: int,
    clip_norm: float,
    rng: random.Random,
    max_update_groups: int | None = None,
) -> dict:
    order = list(range(len(encoded)))
    rng.shuffle(order)
    total_logp = 0.0
    total_tokens = 0
    examples = 0
    update_groups = 0
    max_gradient_norm = 0.0
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for offset in range(0, len(order), accumulation):
        indices = order[offset : offset + accumulation]
        groups = [collate([encoded[index]], device) for index in indices]
        # Weight microbatches by target-character count, not by example count.
        target_tokens = 0
        for group in groups:
            selected = group["decoder"][:, 1:][group["target_mask"][:, 1:]]
            target_tokens += int(selected[:, 1:].ne(0).sum())
        if target_tokens <= 0:
            raise ValueError("Training group contains no target patches")
        group_logp = 0.0
        group_tokens = 0
        for batch in groups:
            logps, counts = sequence_logps(model, batch)
            loss = -logps.sum() / target_tokens
            loss.backward()
            group_logp += float(logps.detach().sum())
            group_tokens += int(counts.sum())
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm))
        if not math.isfinite(gradient_norm):
            raise RuntimeError(f"Non-finite gradient norm: {gradient_norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total_logp += group_logp
        total_tokens += group_tokens
        examples += len(indices)
        update_groups += 1
        max_gradient_norm = max(max_gradient_norm, gradient_norm)
        if max_update_groups is not None and update_groups >= max_update_groups:
            break

    seconds = time.perf_counter() - started
    return {
        "token_mean_nll": -total_logp / total_tokens,
        "tokens": total_tokens,
        "examples": examples,
        "update_groups": update_groups,
        "seconds": seconds,
        "examples_per_second": examples / seconds,
        "tokens_per_second": total_tokens / seconds,
        "max_preclip_gradient_norm": max_gradient_norm,
        "memory": memory_snapshot(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Directory containing train.jsonl, val.jsonl, and test.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--scope", choices=["char-last", "context-last", "full"],
                        default="context-last")
    parser.add_argument("--train-limit", type=int, default=400)
    parser.add_argument("--val-limit", type=int, default=128)
    parser.add_argument("--max-per-song", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Run two optimizer groups and a small validation check only")
    args = parser.parse_args()
    positive = (args.train_limit, args.val_limit, args.max_per_song, args.epochs,
                args.patience, args.accumulation)
    if any(value <= 0 for value in positive) or args.learning_rate <= 0 or args.clip_norm <= 0:
        parser.error("Counts, learning rate, and clip norm must be positive")

    run_name = "melodyt5_m1_preflight" if args.preflight_only else "melodyt5_m1_pilot"
    output = (args.output or ROOT / "runs" / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    train_path, val_path, test_path = (args.data / name for name in
                                       ("train.jsonl", "val.jsonl", "test.jsonl"))
    report = {
        "status": "started",
        "configuration": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
        "output": str(output),
    }
    try:
        for path in (train_path, val_path, test_path):
            if not path.exists():
                raise FileNotFoundError(path)
        set_seed(args.seed)
        all_train = read_jsonl(train_path)
        all_val = read_jsonl(val_path)
        all_test = read_jsonl(test_path)
        split_rows = {"train": all_train, "val": all_val, "test": all_test}
        for split, rows in split_rows.items():
            if any(row.get("split") != split for row in rows):
                raise ValueError(f"Rows in {split}.jsonl have incorrect split labels")
        song_sets = {split: {row["song_id"] for row in rows}
                     for split, rows in split_rows.items()}
        content_sets = {split: {row["content_sha256"] for row in rows}
                        for split, rows in split_rows.items()}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if song_sets[left] & song_sets[right]:
                raise ValueError(f"Song leakage between {left} and {right}")
            if content_sets[left] & content_sets[right]:
                raise ValueError(f"Content leakage between {left} and {right}")

        train_rows = stable_rows(all_train, limit=args.train_limit,
                                 seed=args.seed, max_per_song=args.max_per_song)
        val_rows = stable_rows(all_val, limit=args.val_limit,
                               seed=args.seed + 1, max_per_song=args.max_per_song)
        if args.preflight_only:
            train_rows = train_rows[: min(len(train_rows), args.accumulation * 2)]
            val_rows = val_rows[: min(len(val_rows), 8)]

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
            train_songs=len({row["song_id"] for row in train_rows}),
            val_songs=len({row["song_id"] for row in val_rows}),
            task_counts={
                task: sum(int(row["target_bars"]) == task for row in train_rows)
                for task in (2, 4)
            },
            dataset_sha256=dataset_digest([train_path, val_path, test_path]),
            base_weights_sha256=file_hash(engine.settings.weights_path),
            memory_after_load=memory_snapshot(device),
        )

        baseline = evaluate_nll(model, val_encoded, device)
        report["baseline_val"] = {
            "token_mean_nll": baseline["token_mean_nll"],
            "tokens": baseline["tokens"],
        }
        history = []
        best_nll = baseline["token_mean_nll"]
        best_epoch = 0
        bad_epochs = 0
        rng = random.Random(args.seed)
        epochs = 1 if args.preflight_only else args.epochs
        for epoch in range(1, epochs + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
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
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": {
                    "token_mean_nll": validation["token_mean_nll"],
                    "tokens": validation["tokens"],
                },
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            improved = validation["token_mean_nll"] < best_nll - args.min_delta
            if improved:
                best_nll = validation["token_mean_nll"]
                best_epoch = epoch
                bad_epochs = 0
                if not args.preflight_only:
                    save_partial_checkpoint(
                        output / "best.pt",
                        {
                            "format": "melodyt5-m1-partial-v1",
                            "scope": args.scope,
                            "state": trainable_state(model),
                            "base_weights_sha256": report["base_weights_sha256"],
                            "dataset_sha256": report["dataset_sha256"],
                            "epoch": epoch,
                            "best_val_nll": best_nll,
                            "configuration": report["configuration"],
                            "train_ids": [row["id"] for row in train_rows],
                            "val_ids": [row["id"] for row in val_rows],
                        },
                    )
            else:
                bad_epochs += 1
            if not args.preflight_only and bad_epochs >= args.patience:
                break

        if not args.preflight_only:
            save_partial_checkpoint(
                output / "last.pt",
                {
                    "format": "melodyt5-m1-partial-v1",
                    "scope": args.scope,
                    "state": trainable_state(model),
                    "base_weights_sha256": report["base_weights_sha256"],
                    "dataset_sha256": report["dataset_sha256"],
                    "epoch": history[-1]["epoch"],
                    "best_val_nll": best_nll,
                    "configuration": report["configuration"],
                    "train_ids": [row["id"] for row in train_rows],
                    "val_ids": [row["id"] for row in val_rows],
                },
            )

        report.update(
            status="preflight_passed" if args.preflight_only else "complete",
            history=history,
            best_epoch=best_epoch,
            best_val_nll=best_nll,
            final_memory=memory_snapshot(device),
            checkpoint=(
                None
                if args.preflight_only
                else str(output / ("best.pt" if best_epoch else "last.pt"))
            ),
            diagnostic_last_checkpoint=(
                None if args.preflight_only else str(output / "last.pt")
            ),
            interpretation=(
                "Preflight confirms this scope and microbatch configuration can execute; "
                "it does not measure musical improvement."
                if args.preflight_only
                else "Use evaluate_melodyt5_m1.py for held-out M0/M1 comparison."
            ),
        )
    except Exception as exc:
        report.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            report["oom_guidance"] = (
                "Reduce --accumulation only if time is the issue; memory is already microbatch 1. "
                "For memory pressure use --scope char-last or run the same command on CUDA."
            )
        raise
    finally:
        write_json(report_path, report)
        print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
