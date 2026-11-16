"""Reveal and summarize completed blind M0/M1 listening ratings."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def exact_two_sided_sign_p(wins: int, losses: int) -> float | None:
    n = wins + losses
    if not n:
        return None
    extreme = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(extreme + 1)) / (2**n)
    return min(1.0, 2 * tail)


def number(row: dict, name: str) -> float:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{row.get('pair_id')}: missing numeric rating {name}") from exc
    if not 1 <= value <= 5:
        raise ValueError(f"{row.get('pair_id')}: {name} must be between 1 and 5")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path,
                        help="Evaluation directory containing ratings.csv and answer_key.json")
    args = parser.parse_args()
    answers = {
        row["pair_id"]: row
        for row in json.loads((args.evaluation / "answer_key.json").read_text())
    }
    model_names = {
        answer[side]
        for answer in answers.values()
        for side in ("A", "B")
    }
    challenger = "m1_v2" if "m1_v2" in model_names else "m1"
    if model_names and model_names != {"m0", challenger}:
        raise ValueError(f"Unsupported blind-comparison models: {sorted(model_names)}")
    with (args.evaluation / "ratings.csv").open(newline="", encoding="utf-8") as handle:
        ratings = list(csv.DictReader(handle))
    preferences = {"m0": 0, challenger: 0, "tie": 0, "neither": 0}
    differences = {"continuity": [], "musical_quality": []}
    completed = 0
    for row in ratings:
        if not row.get("preferred", "").strip():
            continue
        pair_id = row["pair_id"]
        if pair_id not in answers:
            raise ValueError(f"Unknown pair id: {pair_id}")
        answer = answers[pair_id]
        preferred = row["preferred"].strip().upper()
        if preferred in {"A", "B"}:
            preferences[answer[preferred]] += 1
        elif preferred.lower() in {"tie", "neither"}:
            preferences[preferred.lower()] += 1
        else:
            raise ValueError(f"{pair_id}: preferred must be A, B, tie, or neither")
        for metric, column in (("continuity", "continuity"),
                               ("musical_quality", "musical_quality")):
            score_a = number(row, f"{column}_A_1_to_5")
            score_b = number(row, f"{column}_B_1_to_5")
            scores = {answer["A"]: score_a, answer["B"]: score_b}
            differences[metric].append(scores[challenger] - scores["m0"])
        completed += 1
    result = {
        "completed_pairs": completed,
        "challenger": challenger,
        "preferences": preferences,
        "challenger_preference_fraction_excluding_ties": (
            preferences[challenger] / (preferences[challenger] + preferences["m0"])
            if preferences[challenger] + preferences["m0"] else None
        ),
        "preference_sign_test_p": exact_two_sided_sign_p(
            preferences[challenger], preferences["m0"]
        ),
        "mean_challenger_minus_m0": {
            metric: statistics.mean(values) if values else None
            for metric, values in differences.items()
        },
        "warning": (
            "This small pilot estimates direction and catches regressions; it is not powered "
            "as a confirmatory user study."
        ),
    }
    output = args.evaluation / "listening_summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
