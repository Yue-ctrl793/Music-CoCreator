#!/usr/bin/env python3
"""Compare manual pilot ratings with pairwise LLM judge decisions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.m1 import read_jsonl, write_json


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rating_value(row: dict[str, str]) -> float | None:
    values = []
    for field in ("continuity_1_to_5", "musical_quality_1_to_5"):
        text = row.get(field, "").strip()
        if not text:
            return None
        value = float(text)
        if not 1 <= value <= 5:
            raise ValueError(f"{row.get('candidate_id')}: {field} must be between 1 and 5")
        values.append(value)
    return sum(values) / len(values)


def manual_pair_preference(left: float, right: float) -> str:
    if left == right:
        return "tie"
    return "left" if left > right else "right"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("judge_output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    pool = args.pool.resolve()
    judge_output = args.judge_output.resolve()
    rating_path = pool / "manual_ratings.csv"
    preference_path = pool / "manual_seed_preferences.csv"
    for path in (rating_path, preference_path, judge_output / "pairwise_decisions.jsonl"):
        if not path.exists():
            raise ValueError(f"Missing calibration input: {path}")

    ratings = {
        row["candidate_id"]: rating_value(row)
        for row in read_csv(rating_path)
    }
    manual_preferences = {
        row["seed_id"]: row
        for row in read_csv(preference_path)
        if row.get("preferred_candidate_id", "").strip()
        or row.get("all_candidates_unacceptable_yes_no", "").strip()
    }
    pair_rows = read_jsonl(judge_output / "pairwise_decisions.jsonl")
    ranking_rows = {
        row["seed_id"]: row for row in read_jsonl(judge_output / "seed_rankings.jsonl")
    }
    rsft_ids = {
        row["seed_id"]: row["chosen_candidate_id"]
        for row in read_jsonl(judge_output / "rsft_candidates.jsonl")
    }

    pair_details = []
    comparable = 0
    agreements = 0
    for pair in pair_rows:
        if not pair.get("preference_consistent"):
            continue
        left_id, right_id = pair["candidate_ids"]
        left_rating, right_rating = ratings.get(left_id), ratings.get(right_id)
        if left_rating is None or right_rating is None:
            continue
        human_side = manual_pair_preference(left_rating, right_rating)
        judge_id = pair.get("preferred_candidate_id")
        judge_side = (
            "left" if judge_id == left_id else "right" if judge_id == right_id else "tie"
        )
        agree = human_side == judge_side
        comparable += 1
        agreements += int(agree)
        pair_details.append(
            {
                "pair_id": pair["pair_id"],
                "seed_id": pair["seed_id"],
                "candidate_ids": [left_id, right_id],
                "manual_mean_ratings": [left_rating, right_rating],
                "manual_preference": human_side,
                "judge_preference": judge_side,
                "agree": agree,
            }
        )

    favorite_details = []
    favorite_comparable = 0
    favorite_matches = 0
    unacceptable_comparable = 0
    unacceptable_matches = 0
    for seed_id, manual in manual_preferences.items():
        ranking = ranking_rows.get(seed_id, {}).get("ranking", [])
        judge_top = None
        if ranking:
            top_score = ranking[0]["preference_score"]
            if sum(row["preference_score"] == top_score for row in ranking) == 1:
                judge_top = ranking[0]["candidate_id"]
        manual_top = manual.get("preferred_candidate_id", "").strip() or None
        top_match = None
        if manual_top and judge_top:
            favorite_comparable += 1
            top_match = manual_top == judge_top
            favorite_matches += int(top_match)

        all_bad_text = manual.get("all_candidates_unacceptable_yes_no", "").strip().lower()
        unacceptable_match = None
        if ranking and all(r["acceptable_total"] > 0 for r in ranking) and all_bad_text in {"yes", "no", "y", "n"}:
            manual_all_bad = all_bad_text in {"yes", "y"}
            judge_has_rsft = any(r["acceptable_rate"] is not None and r["acceptable_rate"] >= 0.5 for r in ranking)
            unacceptable_match = manual_all_bad == (not judge_has_rsft)
            unacceptable_comparable += 1
            unacceptable_matches += int(unacceptable_match)
        favorite_details.append(
            {
                "seed_id": seed_id,
                "manual_preferred_candidate_id": manual_top,
                "judge_top_candidate_id": judge_top,
                "favorite_match": top_match,
                "manual_all_unacceptable": all_bad_text or None,
                "judge_rsft_candidate_id": rsft_ids.get(seed_id),
                "acceptability_match": unacceptable_match,
            }
        )

    report = {
        "scope": "development-set judge calibration; not final model evaluation",
        "pairwise_rating_agreement": {
            "comparable_pairs": comparable,
            "agreements": agreements,
            "rate": round(agreements / comparable, 6) if comparable else None,
        },
        "group_favorite_agreement": {
            "comparable_seeds": favorite_comparable,
            "matches": favorite_matches,
            "rate": round(favorite_matches / favorite_comparable, 6)
            if favorite_comparable
            else None,
        },
        "all_unacceptable_agreement": {
            "comparable_seeds": unacceptable_comparable,
            "matches": unacceptable_matches,
            "rate": round(unacceptable_matches / unacceptable_comparable, 6)
            if unacceptable_comparable
            else None,
        },
        "interpretation": (
            "Use the disagreement details to revise the rubric. These descriptive rates "
            "are a calibration aid, not evidence that the judge replaces human listening."
        ),
        "pair_details": pair_details,
        "favorite_details": favorite_details,
    }
    output = (args.output or judge_output / "calibration_report.json").resolve()
    write_json(output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
