#!/usr/bin/env python3
"""Add an explicit per-seed human preference sheet to an existing pool."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.m1 import read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    args = parser.parse_args()
    pool = args.pool.resolve()
    requests = read_jsonl(pool / "judge_requests.jsonl")
    output = pool / "manual_seed_preferences.csv"
    if output.exists():
        raise ValueError(f"Preference sheet already exists: {output}")

    fields = [
        "seed_id",
        "preferred_candidate_id",
        "runner_up_candidate_id_optional",
        "all_candidates_unacceptable_yes_no",
        "comments_optional",
    ]
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                "seed_id": request["seed_id"],
                "preferred_candidate_id": "",
                "runner_up_candidate_id_optional": "",
                "all_candidates_unacceptable_yes_no": "",
                "comments_optional": "",
            }
            for request in requests
        )
    print(f"Preference sheet: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
