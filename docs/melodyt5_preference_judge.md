# MelodyT5 preference judge

This pipeline calibrates a grounded LLM judge on validation examples, then can
label a separate training candidate pool for RSFT and DPO.  The test split is
reserved for final M0/M1/M2/M3 evaluation.

## What the judge receives

The candidate-pool builder reuses `src/study/continuity.py`, the same musical
analysis behind the continuation reranker.  The judge receives the seed and
full candidate ABC plus independent evidence: motif, rhythm, pitch-class,
boundary, register, density, repetition, key adherence, and rest/coverage
measurements.  Existing overall reranking scores and weights are removed.

The prompt permits additional qualitative observations about phrase arc,
motivic transformation, rhythmic direction, interval handling, tension and
release, and whether the output feels like a continuation or a restart.  Such
observations must cite concrete ABC content.  The judge cannot claim to assess
timbre or performance expression from symbolic notation.

## Manual calibration labels

Fill `manual_ratings.csv` before viewing judge output:

- `continuity_1_to_5`
- `musical_quality_1_to_5`
- optional candidate comment

Then fill `manual_seed_preferences.csv`:

- the preferred candidate ID for each seed;
- an optional runner-up;
- whether every candidate in the group is unacceptable;
- an optional group comment.

## Inspect requests without an API call

```bash
./.venv-melodyt5/bin/python scripts/judge_melodyt5_preference_pool.py \
  runs/melodyt5_m1_preference_pool_val_pilot \
  --dry-run \
  --max-pairs-per-seed 5
```

The rendered payloads are written below the pool in `judge_qwen-plus/`.

## Configure Qwen and run the calibration judge

Create a DashScope API key, then export it in the terminal session.  Do not put
the key in a source file.

```bash
export DASHSCOPE_API_KEY="your-key-here"
export JUDGE_MODEL="qwen-plus"

./.venv-melodyt5/bin/python scripts/judge_melodyt5_preference_pool.py \
  runs/melodyt5_m1_preference_pool_val_pilot \
  --max-seeds 2 \
  --max-pairs-per-seed 5 \
  --min-confidence 0.65
```

This first check makes 20 calls: two seed groups × five pairs × two A/B
orders.  If the outputs are sensible, rerun with `--max-seeds 8`.  Successful
calls are cached, so the first 20 are not repeated.

The default endpoint is DashScope's OpenAI-compatible endpoint.  A different
compatible provider can be selected with `JUDGE_BASE_URL` and `JUDGE_MODEL`.
Calls are appended to `calls.jsonl`; rerunning the same command resumes from
successful cached calls.  Each pair is judged in both A/B orders.

Outputs include:

- `pairwise_decisions.jsonl`: consistency and acceptability checks;
- `seed_rankings.jsonl`: descriptive pairwise rankings;
- `rsft_candidates.jsonl`: unique acceptable group winners;
- `dpo_preferences.jsonl`: consistent high-confidence chosen/rejected pairs;
- `summary.json`: counts and failures.

## Compare the judge with manual listening

```bash
./.venv-melodyt5/bin/python scripts/summarize_preference_judge_calibration.py \
  runs/melodyt5_m1_preference_pool_val_pilot \
  runs/melodyt5_m1_preference_pool_val_pilot/judge_qwen-plus
```

Review disagreements rather than relying only on the agreement rate.  Revise
the prompt if the judge systematically rewards exact copying, misses obvious
phrase problems, invents ABC facts, or treats every chromatic note as an error.

## Formal preference data

After calibration, generate a new pool from the training split.  For a pilot,
five connected comparisons per six-candidate group limit API use.  For the
formal dataset, `--max-pairs-per-seed 0` compares every candidate pair; use this
only after estimating call volume.  Validation candidates must not be included
in M2 or M3 training.
