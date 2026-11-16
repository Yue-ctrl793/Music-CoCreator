"""Shared, auditable utilities for the EMOPIA+ MelodyT5 M1 pilot."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import torch

from pocs.melodyt5.training_validation import collate, sequence_logps


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def stable_rows(
    rows: list[dict],
    *,
    limit: int | None,
    seed: int,
    max_per_song: int | None = None,
) -> list[dict]:
    """Select a deterministic, task/emotion-balanced subset without leakage."""
    buckets: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row["emotion"], int(row["target_bars"]))].append(row)
    for key in buckets:
        buckets[key].sort(
            key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()
        )
    result: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    keys = sorted(buckets)
    while keys and (limit is None or len(result) < limit):
        next_keys = []
        for key in keys:
            bucket = buckets[key]
            chosen = None
            while bucket:
                candidate = bucket.pop(0)
                if max_per_song is None or counts[candidate["song_id"]] < max_per_song:
                    chosen = candidate
                    break
            if chosen is not None:
                result.append(chosen)
                counts[chosen["song_id"]] += 1
                if limit is not None and len(result) >= limit:
                    break
            if bucket:
                next_keys.append(key)
        keys = next_keys
    return result


def encode_row(patchilizer, row: dict) -> dict:
    encoder = patchilizer.encode("%%generation\n", add_special_patches=True)
    prefix = patchilizer.encode(row["seed_abc"], add_special_patches=True)[:-1]
    target = patchilizer.encode(row["target_abc"])
    expected_prefix = 4 + int(row["seed_bars"])
    expected_target = int(row["target_bars"])
    if len(prefix) != expected_prefix or len(target) != expected_target:
        raise ValueError(
            f"{row['id']}: unexpected patch count "
            f"({len(prefix)} prefix, {len(target)} target)"
        )
    if len(prefix) + len(target) > 256:
        raise ValueError(f"{row['id']}: exceeds MelodyT5 context length")
    if any(len(patch) != 64 for patch in encoder + prefix + target):
        raise ValueError(f"{row['id']}: malformed 64-character patch")
    if patchilizer.decode(target) != row["target_abc"]:
        raise ValueError(f"{row['id']}: target changed during tokenization")
    return {
        "encoder": encoder,
        "decoder": prefix + target,
        "boundary": len(prefix),
        "id": row["id"],
    }


def encode_rows(patchilizer, rows: list[dict]) -> list[dict]:
    return [encode_row(patchilizer, row) for row in rows]


@torch.no_grad()
def evaluate_nll(model, encoded: list[dict], device, *, batch_size: int = 1) -> dict:
    model.eval()
    total_logp = 0.0
    total_tokens = 0
    examples = []
    for start in range(0, len(encoded), batch_size):
        group = encoded[start : start + batch_size]
        logps, counts = sequence_logps(model, collate(group, device))
        for item, logp, count in zip(group, logps, counts):
            value = float(logp)
            tokens = int(count)
            total_logp += value
            total_tokens += tokens
            examples.append({"id": item["id"], "nll": -value / tokens, "tokens": tokens})
    if not total_tokens:
        raise ValueError("Evaluation set contains no target tokens")
    return {
        "token_mean_nll": -total_logp / total_tokens,
        "tokens": total_tokens,
        "examples": examples,
    }


def trainable_state(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def apply_partial_state(model, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    missing = sorted(set(state) - set(parameters))
    if missing:
        raise ValueError(f"Checkpoint parameters missing from model: {missing[:5]}")
    with torch.no_grad():
        for name, tensor in state.items():
            if parameters[name].shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {name}")
            parameters[name].copy_(tensor.to(parameters[name].device))


def save_partial_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_partial_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"format", "scope", "state", "base_weights_sha256"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Not an M1 partial MelodyT5 checkpoint")
    if payload["format"] != "melodyt5-m1-partial-v1":
        raise ValueError(f"Unsupported checkpoint format: {payload['format']}")
    return payload


def dataset_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def sampling_seed(master_seed: int, row_id: str, sample_index: int) -> int:
    value = hashlib.sha256(f"{master_seed}:{row_id}:{sample_index}".encode()).digest()
    return int.from_bytes(value[:4], "big") & 0x7FFFFFFF


def shuffled_side(master_seed: int, pair_id: str) -> bool:
    return random.Random(f"{master_seed}:{pair_id}").choice((False, True))
