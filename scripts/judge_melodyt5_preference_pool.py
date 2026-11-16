#!/usr/bin/env python3
"""Judge an M1 preference pool with an auditable pairwise LLM pipeline.

The script supports a no-cost ``--dry-run`` that renders requests without an
API key.  Real calls are cached immediately so interrupted runs can resume.
Each pair is normally judged twice with A/B order reversed; only consistent,
high-confidence outcomes become DPO preference pairs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.m1 import read_jsonl, write_json
from pocs.melodyt5.preference_judge import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    PreferenceJudge,
    build_pair_payload,
    system_prompt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="Preference-pool output directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=os.environ.get("JUDGE_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("JUDGE_BASE_URL"),
        help="OpenAI-compatible endpoint. qwen3.8-* defaults to the Qianwen MaaS endpoint.",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the provider's thinking mode (disabled by default for stable JSON output).",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=0,
        help="Process the first N seed groups; 0 processes the complete pool.",
    )
    parser.add_argument(
        "--max-pairs-per-seed",
        type=int,
        default=5,
        help="Deterministic pair sample per seed; 0 compares every pair.",
    )
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument(
        "--swap-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Judge each pair in both A/B orders to detect position bias.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write prompts only; make no API calls and require no API key.",
    )
    args = parser.parse_args()
    if args.max_pairs_per_seed < 0 or args.max_seeds < 0:
        parser.error("--max-pairs-per-seed and --max-seeds must be at least 0")
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence must be between 0 and 1")
    if not args.base_url:
        args.base_url = (
            "https://maas.qianwenaiapi.com/compatible-mode/v1"
            if args.model.startswith("qwen3.8-")
            else DEFAULT_BASE_URL
        )
    return args


def slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "judge"


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, values: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def pair_id(seed_id: str, left_id: str, right_id: str) -> str:
    ordered = sorted((left_id, right_id))
    short_hash = hashlib.sha256(f"{seed_id}:{ordered[0]}:{ordered[1]}".encode()).hexdigest()[:12]
    return f"{seed_id}:pair:{short_hash}"


def select_pairs(request: dict, *, maximum: int, master_seed: int) -> list[tuple[dict, dict]]:
    candidates = sorted(request["candidates"], key=lambda item: item["candidate_id"])
    rng = random.Random(f"{master_seed}:{request['seed_id']}")
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    # The first n-1 comparisons form a connected chain, so the pilot does not
    # accidentally leave candidates in disconnected comparison groups.
    chain = list(zip(shuffled, shuffled[1:]))
    chain_keys = {
        frozenset((left["candidate_id"], right["candidate_id"]))
        for left, right in chain
    }
    remaining = [
        pair
        for pair in combinations(candidates, 2)
        if frozenset((pair[0]["candidate_id"], pair[1]["candidate_id"])) not in chain_keys
    ]
    rng.shuffle(remaining)
    pairs = chain + remaining
    return pairs if maximum == 0 else pairs[:maximum]


def normalize_call(record: dict) -> dict:
    decision = record["decision"]
    a_id, b_id = record["a_id"], record["b_id"]
    preferred = decision["preferred"]
    return {
        "preferred_candidate_id": (
            a_id if preferred == "A" else b_id if preferred == "B" else "tie"
        ),
        "acceptable": {
            a_id: bool(decision["a_acceptable"]),
            b_id: bool(decision["b_acceptable"]),
        },
        "confidence": float(decision["confidence"]),
    }


def consolidate_pair(
    pair_name: str,
    records: list[dict],
    *,
    min_confidence: float,
    swap_order: bool,
) -> dict:
    normalized = [normalize_call(record) for record in records]
    enough_calls = len(normalized) == (2 if swap_order else 1)
    preference_consistent = enough_calls and len(
        {item["preferred_candidate_id"] for item in normalized}
    ) == 1
    preferred = normalized[0]["preferred_candidate_id"] if preference_consistent else None
    confidence = (
        sum(item["confidence"] for item in normalized) / len(normalized)
        if normalized
        else 0.0
    )
    candidate_ids = sorted({record["a_id"] for record in records} | {record["b_id"] for record in records})
    acceptable_votes = {
        candidate_id: [
            item["acceptable"][candidate_id]
            for item in normalized
            if candidate_id in item["acceptable"]
        ]
        for candidate_id in candidate_ids
    }
    acceptability_consistent = all(
        len(set(votes)) <= 1 for votes in acceptable_votes.values() if votes
    )
    chosen_acceptable = bool(
        preferred
        and preferred != "tie"
        and acceptable_votes.get(preferred)
        and all(acceptable_votes[preferred])
    )
    eligible = bool(
        preference_consistent
        and preferred != "tie"
        and confidence >= min_confidence
        and chosen_acceptable
    )
    rejected = None
    if eligible:
        rejected = next(candidate_id for candidate_id in candidate_ids if candidate_id != preferred)
    return {
        "pair_id": pair_name,
        "seed_id": records[0]["seed_id"] if records else None,
        "candidate_ids": candidate_ids,
        "calls_received": len(records),
        "preference_consistent": preference_consistent,
        "acceptability_consistent": acceptability_consistent,
        "preferred_candidate_id": preferred,
        "rejected_candidate_id": rejected,
        "mean_confidence": round(confidence, 6),
        "acceptable_votes": acceptable_votes,
        "eligible_for_preference_training": eligible,
        "calls": records,
    }


def aggregate_rankings(pair_rows: list[dict], requests: list[dict]) -> list[dict]:
    by_seed: dict[str, list[dict]] = defaultdict(list)
    for row in pair_rows:
        by_seed[row["seed_id"]].append(row)
    request_map = {request["seed_id"]: request for request in requests}
    rankings = []
    for seed_id, request in request_map.items():
        stats = {
            candidate["candidate_id"]: {
                "candidate_id": candidate["candidate_id"],
                "wins": 0,
                "losses": 0,
                "ties": 0,
                "consistent_comparisons": 0,
                "acceptable_yes": 0,
                "acceptable_total": 0,
            }
            for candidate in request["candidates"]
        }
        for pair in by_seed.get(seed_id, []):
            if not pair["preference_consistent"]:
                continue
            left, right = pair["candidate_ids"]
            for candidate_id, votes in pair["acceptable_votes"].items():
                stats[candidate_id]["acceptable_yes"] += sum(bool(vote) for vote in votes)
                stats[candidate_id]["acceptable_total"] += len(votes)
            preferred = pair["preferred_candidate_id"]
            if preferred == "tie":
                stats[left]["ties"] += 1
                stats[right]["ties"] += 1
            else:
                rejected = right if preferred == left else left
                stats[preferred]["wins"] += 1
                stats[rejected]["losses"] += 1
            stats[left]["consistent_comparisons"] += 1
            stats[right]["consistent_comparisons"] += 1
        ordered = sorted(
            stats.values(),
            key=lambda row: (
                row["wins"] - row["losses"],
                row["wins"],
                row["acceptable_yes"],
                row["candidate_id"],
            ),
            reverse=True,
        )
        for row in ordered:
            total = row["acceptable_total"]
            row["acceptable_rate"] = round(row["acceptable_yes"] / total, 6) if total else None
            row["preference_score"] = row["wins"] - row["losses"] + 0.5 * row["ties"]
        rankings.append({"seed_id": seed_id, "ranking": ordered})
    return rankings


def training_outputs(
    pair_rows: list[dict], rankings: list[dict], requests: list[dict]
) -> tuple[list[dict], list[dict]]:
    candidates = {
        candidate["candidate_id"]: candidate
        for request in requests
        for candidate in request["candidates"]
    }
    request_map = {request["seed_id"]: request for request in requests}
    dpo_rows = []
    for pair in pair_rows:
        if not pair["eligible_for_preference_training"]:
            continue
        chosen_id = pair["preferred_candidate_id"]
        rejected_id = pair["rejected_candidate_id"]
        request = request_map[pair["seed_id"]]
        dpo_rows.append(
            {
                "seed_id": pair["seed_id"],
                "pair_id": pair["pair_id"],
                "seed_abc": request["seed_abc"],
                "chosen_candidate_id": chosen_id,
                "rejected_candidate_id": rejected_id,
                "chosen_full_abc": candidates[chosen_id]["generated_full_abc"],
                "rejected_full_abc": candidates[rejected_id]["generated_full_abc"],
                "judge_mean_confidence": pair["mean_confidence"],
            }
        )

    rsft_rows = []
    for seed_ranking in rankings:
        ranking = seed_ranking["ranking"]
        if not ranking or ranking[0]["consistent_comparisons"] == 0:
            continue
        best_score = ranking[0]["preference_score"]
        if sum(row["preference_score"] == best_score for row in ranking) != 1:
            continue
        winner = ranking[0]
        if winner["acceptable_rate"] is None or winner["acceptable_rate"] < 0.5:
            continue
        candidate = candidates[winner["candidate_id"]]
        request = request_map[seed_ranking["seed_id"]]
        rsft_rows.append(
            {
                "seed_id": seed_ranking["seed_id"],
                "seed_abc": request["seed_abc"],
                "chosen_candidate_id": winner["candidate_id"],
                "chosen_full_abc": candidate["generated_full_abc"],
                "judge_ranking": winner,
            }
        )
    return rsft_rows, dpo_rows


def main() -> int:
    args = parse_args()
    pool = args.pool.resolve()
    request_path = pool / "judge_requests.jsonl"
    if not request_path.exists():
        raise ValueError(f"Missing judge requests: {request_path}")
    requests = read_jsonl(request_path)
    if args.max_seeds:
        requests = random.Random(args.seed).sample(requests, min(args.max_seeds, len(requests)))
    output = (args.output or pool / f"judge_{slug(args.model)}").resolve()
    output.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[dict, dict, dict, str]] = []
    for request in requests:
        for left, right in select_pairs(
            request,
            maximum=args.max_pairs_per_seed,
            master_seed=args.seed,
        ):
            selected.append((request, left, right, pair_id(request["seed_id"], left["candidate_id"], right["candidate_id"])))

    if args.dry_run:
        rows = []
        for request, left, right, name in selected:
            orientations = [(left, right), (right, left)] if args.swap_order else [(left, right)]
            for orientation, (candidate_a, candidate_b) in enumerate(orientations):
                rows.append(
                    {
                        "pair_id": name,
                        "orientation": orientation,
                        "system_prompt": system_prompt(),
                        "payload": build_pair_payload(request, candidate_a, candidate_b),
                    }
                )
        write_jsonl(output / "dry_run_requests.jsonl", rows)
        write_json(
            output / "summary.json",
            {
                "status": "dry_run",
                "api_calls_made": 0,
                "model": args.model,
                "base_url": args.base_url,
                "enable_thinking": args.enable_thinking,
                "pairs": len(selected),
                "rendered_requests": len(rows),
                "output": str(output),
            },
        )
        print(f"Dry-run requests: {output / 'dry_run_requests.jsonl'}")
        return 0

    calls_path = output / "calls.jsonl"
    cached = {}
    if calls_path.exists():
        for row in read_jsonl(calls_path):
            if row.get("status") == "ok":
                cached[row["call_id"]] = row

    judge = PreferenceJudge(
        model=args.model,
        base_url=args.base_url,
        enable_thinking=args.enable_thinking,
    )
    errors = 0
    scheduled = {item[3] for item in selected}
    for request, left, right, name in selected:
        orientations = [(left, right), (right, left)] if args.swap_order else [(left, right)]
        for orientation, (candidate_a, candidate_b) in enumerate(orientations):
            call_id = f"{name}:orientation:{orientation}"
            if call_id in cached:
                continue
            payload = build_pair_payload(request, candidate_a, candidate_b)
            try:
                decision = judge.compare(payload)
                row = {
                    "status": "ok",
                    "call_id": call_id,
                    "pair_id": name,
                    "seed_id": request["seed_id"],
                    "orientation": orientation,
                    "a_id": candidate_a["candidate_id"],
                    "b_id": candidate_b["candidate_id"],
                    "model": judge.model,
                    "base_url": judge.base_url,
                    "decision": decision.as_dict(),
                }
                cached[call_id] = row
            except Exception as exc:
                errors += 1
                row = {
                    "status": "error",
                    "call_id": call_id,
                    "pair_id": name,
                    "seed_id": request["seed_id"],
                    "orientation": orientation,
                    "a_id": candidate_a["candidate_id"],
                    "b_id": candidate_b["candidate_id"],
                    "model": args.model,
                    "base_url": args.base_url,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            append_jsonl(calls_path, row)
            print(json.dumps({key: row[key] for key in ("status", "call_id", "a_id", "b_id", "error") if key in row}, ensure_ascii=False), flush=True)

        # Revisit current leaders after each comparison. Append only previously
        # unscheduled head-to-head comparisons; genuine ties remain unresolved.
        seed_calls = defaultdict(list)
        for record in cached.values():
            if record["seed_id"] == request["seed_id"]:
                seed_calls[record["pair_id"]].append(record)
        decisions = [consolidate_pair(k, v, min_confidence=args.min_confidence,
                     swap_order=args.swap_order) for k, v in seed_calls.items()]
        ranking = aggregate_rankings(decisions, [request])[0]["ranking"]
        if ranking and all(r["consistent_comparisons"] for r in ranking):
            best = max(r["preference_score"] for r in ranking)
            leaders = {r["candidate_id"] for r in ranking if r["preference_score"] == best}
            for a, b in combinations(request["candidates"], 2):
                name_extra = pair_id(request["seed_id"], a["candidate_id"], b["candidate_id"])
                if a["candidate_id"] in leaders and b["candidate_id"] in leaders and name_extra not in scheduled:
                    selected.append((request, a, b, name_extra))
                    scheduled.add(name_extra)

    by_pair: dict[str, list[dict]] = defaultdict(list)
    for row in cached.values():
        by_pair[row["pair_id"]].append(row)
    pair_rows = [
        consolidate_pair(
            name,
            sorted(rows, key=lambda row: row["orientation"]),
            min_confidence=args.min_confidence,
            swap_order=args.swap_order,
        )
        for name, rows in sorted(by_pair.items())
    ]
    rankings = aggregate_rankings(pair_rows, requests)
    rsft_rows, dpo_rows = training_outputs(pair_rows, rankings, requests)
    write_jsonl(output / "pairwise_decisions.jsonl", pair_rows)
    write_jsonl(output / "seed_rankings.jsonl", rankings)
    write_jsonl(output / "rsft_candidates.jsonl", rsft_rows)
    write_jsonl(output / "dpo_preferences.jsonl", dpo_rows)

    complete_pairs = sum(
        row["calls_received"] == (2 if args.swap_order else 1) for row in pair_rows
    )
    summary = {
        "status": "complete" if complete_pairs == len(selected) and not errors else "partial",
        "model": args.model,
        "base_url": args.base_url,
        "enable_thinking": args.enable_thinking,
        "selected_pairs": len(selected),
        "complete_pairs": complete_pairs,
        "consistent_preferences": sum(row["preference_consistent"] for row in pair_rows),
        "eligible_dpo_pairs": len(dpo_rows),
        "eligible_rsft_candidates": len(rsft_rows),
        "errors_this_run": errors,
        "minimum_confidence": args.min_confidence,
        "swap_order": args.swap_order,
        "output": str(output),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
