# POP909-only M1 data preparation

The script is authored but has not been executed as part of its creation.
No dataset quality counts or validation success are claimed until you run it.

## Run

From the project root, using the existing MelodyT5 environment:

```bash
./.venv-melodyt5/bin/python scripts/prepare_pop909_m1.py
```

Defaults read `data/raw/POP909-Dataset/POP909` and the existing
`data/processed/pop909/songs_manifest.csv`. Output goes into a NEW directory:
`data/processed/pop909_m1_keynorm_v2`. Existing output causes an error, rather
than an overwrite. Use `--output` to choose a new revision.

Then independently verify the ABC against the note events:

```bash
./.venv-melodyt5/bin/python scripts/verify_emopia_windows.py \
  data/processed/pop909_m1_keynorm_v2
```

Despite its filename, this existing verifier reads the shared JSONL format and
also works on POP909. It checks the exact note pitches/timing, bar count,
monophony, and split leakage. It creates `verification.json`. Do not train if
verification fails. The existing M1 v2 trainer requires a passed verification.

Optional regression tests (synthetic fixtures; no dataset scan or training):

```bash
./.venv-melodyt5/bin/python -m unittest discover -s tests -p test_pop909_m1_preparation.py
```

## Cleaning policy

- Read only the primary `NNN/NNN.mid` and its explicitly named `MELODY` track.
  Do not merge BRIDGE or PIANO tracks, or include alternate arrangements under
  `versions/` as additional songs.
- Reuse the existing song-level train/validation/test assignments. Missing or
  conflicting assignments cause an error rather than a new random split.
- Interpret the THREE columns in `beat_midi.txt` as time, accent, and downbeat.
  Column three determines bar boundaries. Column two is not the bar number.
  No artificial downbeat at time zero, no audio-beat fallback, and no padded
  bars beyond the last annotated downbeat. Interpolate individual beat times
  so variable tempo does not distort rhythmic positions.
- Split at every annotated bar whose beat count is not four. Enumerate windows
  within each uninterrupted run, restarting the stride at its beginning. Never
  bridge a short/long bar or join separate runs. Source bar ordinals and exact
  beat offsets are retained even after an irregular bar.
- Permit MIDI 2/4 metadata for annotated four-quarter groups as well as 4/4.
  Verify EVERY annotated beat interval in a window against MIDI tick timing:
  it must be one quarter note within 0.08 beats. Reject mismatches and windows
  overlapping other time signatures, rather than rejecting the entire song.
  This deliberately models annotated four-quarter groups, not necessarily
  the MIDI file's original notated measures. Audit records both annotations
  and MIDI signatures for inspection.
- By default, reject any window containing a
  fully silent bar. Never delete internal bars and join non-adjacent phrases.
  Ordinary partial-bar rests remain. A sustained note spanning a bar counts
  as sounding music, even if that bar has no new note attack.
- `--allow-silent-bars` retains internal silent bars in their original places.
  It still rejects a completely silent seed or target, and sections with at
  most one attack per bar AND less than 25% sounding coverage.
- Deduplicate same-onset/same-pitch notes. Clip short overlapping tails, but
  reject windows requiring any overlap cut greater than 0.25 quarter-note beats
  by default. Reject ambiguous simultaneous pitches and quantization collisions.
  The audit records articulation changes. Threshold: `--max-overlap-beats`.
- Quantize to sixteenth notes. Reject windows with more than 20% of onsets moving
  by over 1/16 beat, or mean onset/end movement over 0.04 beats. This conservative
  policy may exclude swing and triplets. It is not a musical-quality assessment.
- Preserve ties inside each segment. Reject a note sustained across the window
  start or seed/target boundary. Record cropping at the final boundary and do
  not treat all windows as phrase endings.
- Require a single `key_audio.txt` annotation covering the window. Skip uncovered
  edges, annotation gaps and modulations rather than guessing. These are
  audio-derived labels, not guaranteed ground truth for the isolated melody.
- Require at least 90% attack-weighted scale adherence separately for seed and
  target, matching the current EMOPIA M1 v2 setting. Transpose majors to C and
  minors to A minor using the SAME ABC encoder. Preserve source notes, source
  key and inverse-transposition metadata. This filter has a diatonic bias.
- Export `2 -> 2` and `2 -> 4` tasks only. Check seed and target ABC patch sizes.
  Reject overly dense bars rather than truncating tokens.
- Deduplicate exact normalized windows, removing ALL copies when duplicates
  cross splits. Cap at 12 windows per song using deterministic task/mode-balanced
  selection. This does not detect all near-duplicate covers or melodies.
- Set the compatibility field `emotion` to `unknown`; do not invent labels.

## Outputs and review

- `train.jsonl`, `val.jsonl`, `test.jsonl`: selected canonical-key M1 v2 rows.
- `windows_all_eligible.jsonl`: after deduplication, before the per-song cap.
- `song_audit.jsonl`: per-song failures, overlap changes and rejection reasons.
- `split_manifest.json`: split provenance and hash.
- `summary.json`: counts and nonexclusive rejection reasons. Preparation yields
  `prepared_unverified`, not a claim that verification passed.
- `preview/`: up to eight training-song source/cleaned MIDI pairs and a manifest.
  Source excerpts retain performed timing; cleaned examples use 100 BPM and the
  original pitches (before key normalization). Listen for altered articulation,
  wrong phrase boundaries or note changes. These files are not model generations.

Review rejection rates before relaxing filters. No model weights are loaded, no
training or API requests occur, and the source MIDI files remain unchanged.
