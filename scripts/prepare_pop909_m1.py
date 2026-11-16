"""Prepare POP909 MELODY windows for the existing MelodyT5 M1 v2 trainer.

Read-only source data. Uses beat_midi's THIRD column for downbeats, the
existing song split manifest, and the shared canonical C-major/A-minor ABC
encoder. Does not load model weights or train a model.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_emopia_melody import clean_notes, section_activity, sha256


@dataclass(frozen=True)
class BeatGrid:
    times: tuple[float, ...]
    first_downbeat: int
    last_downbeat: int
    downbeats: tuple[int, ...] = ()

    @property
    def bars(self):
        return sum(b - a == 4 for a, b in zip(self.downbeats, self.downbeats[1:]))

    def windows(self, total, stride):
        """Yield source bar ordinal and beat offset; never bridge irregular bars."""
        run = []
        for ordinal, (a, b) in enumerate(zip(self.downbeats, self.downbeats[1:])):
            if b - a != 4:
                run = []
                continue
            run.append((ordinal, a))
            start = len(run) - total
            if start >= 0 and start % stride == 0:
                source_bar, beat_index = run[start]
                yield source_bar, beat_index - self.first_downbeat

    def to_beat(self, seconds):
        # Interpolate EACH beat, preserving timing across tempo changes.
        # Extrapolation only locates notes crossing the grid edges; windows
        # themselves never extend past the last annotated downbeat.
        i = max(0, min(len(self.times) - 2, bisect_right(self.times, seconds) - 1))
        return i - self.first_downbeat + (seconds - self.times[i]) / (self.times[i + 1] - self.times[i])

    def bar_time(self, bar):
        return self.times[self.downbeats[bar]]


def read_grid(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("Expected three finite beat_midi columns: time, accent, downbeat")
        if values[1] not in (0, 1) or values[2] not in (0, 1):
            raise ValueError("Unknown beat annotation format")
        rows.append(values)
    times = tuple(row[0] for row in rows)
    if len(times) < 5 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Missing or non-increasing MIDI beat annotations")
    downs = [i for i, row in enumerate(rows) if row[2] == 1]
    if len(downs) < 2 or not any(b - a == 4 for a, b in zip(downs, downs[1:])):
        raise ValueError("No complete four-beat annotated bars")
    return BeatGrid(times, downs[0], downs[-1], tuple(downs))


def timing_rejection(midi, grid, start_beat, total):
    """Validate annotation beats against MIDI quarter notes, not meter alone.

    POP909 often carries 2/4 metadata over four-quarter annotated groups.
    Keep those groups, but do not relabel genuine 3/4 or compound-meter spans.
    """
    index = grid.first_downbeat + start_beat
    times = grid.times[index:index + total * 4 + 1]
    start, end = times[0], times[-1]
    changes = sorted(midi.time_signature_changes, key=lambda t: t.time)
    for i, signature in enumerate(changes):
        until = changes[i + 1].time if i + 1 < len(changes) else math.inf
        if signature.time < end and until > start:
            if (signature.numerator, signature.denominator) not in {(2, 4), (4, 4)}:
                return "unsupported_meter_in_window"
    ticks = [midi.time_to_tick(t) for t in times]
    if any(abs((b - a) / midi.resolution - 1) > .08 for a, b in zip(ticks, ticks[1:])):
        return "annotation_midi_beat_mismatch"
    return None


def read_keys(path):
    from pocs.melodyt5.m1_v2 import parse_key
    keys = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        start, end, label = line.split()
        start, end = float(start), float(end)
        root, mode = label.split(":")
        mode = {"maj": "major", "min": "minor", "major": "major", "minor": "minor"}.get(mode)
        if mode is None or not all(math.isfinite(v) for v in (start, end)) or end <= start:
            raise ValueError("Invalid key annotation")
        label = f"{root} {mode}"
        parse_key(label)
        keys.append((start, end, label))
    keys.sort()
    merged = []
    for start, end, key in keys:
        if merged and start < merged[-1][1] - 1e-6:
            raise ValueError("Overlapping key annotations")
        if merged and key == merged[-1][2] and abs(start - merged[-1][1]) < 1e-6:
            merged[-1] = (merged[-1][0], end, key)
        else:
            merged.append((start, end, key))
    return merged


def window_key(keys, start, end):
    # Do not infer a key from held-out targets or bridge annotated modulations.
    matches = [key for a, b, key in keys if a <= start + 1e-6 and b >= end - 1e-6]
    return matches[0] if len(matches) == 1 else None


def read_splits(path, song_ids):
    splits = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sid = str(row["song_id"]).zfill(3)
            if sid in splits or row["split"] not in {"train", "val", "test"}:
                raise ValueError(f"Duplicate song or invalid split: {sid}")
            splits[sid] = row["split"]
    missing = set(song_ids) - splits.keys()
    if missing:
        raise ValueError(f"Songs missing from existing split manifest: {sorted(missing)}")
    return splits


def normalize_root(path):
    for candidate in (path, path / "POP909", path / "POP909-Dataset/POP909"):
        if any(p.is_dir() and p.name.isdigit() for p in candidate.glob("[0-9][0-9][0-9]")):
            return candidate.resolve()
    raise ValueError("Input must contain POP909 numeric song folders")


def prepare_song(folder, split, args):
    import pretty_midi
    from pocs.melodyt5.m1_v2 import normalize_row, _bar_patches

    sid = folder.name
    path = folder / f"{sid}.mid"  # Never include alternate versions as new songs.
    beat_path, key_path = folder / "beat_midi.txt", folder / "key_audio.txt"
    grid, keys = read_grid(beat_path), read_keys(key_path)
    midi = pretty_midi.PrettyMIDI(str(path))
    tracks = [i for i in midi.instruments if i.name.strip().upper() == "MELODY" and not i.is_drum]
    if len(tracks) != 1:
        raise ValueError("Missing or ambiguous MELODY track")
    raw = sorted(tracks[0].notes, key=lambda n: (n.start, n.pitch, n.end))
    if not raw:
        raise ValueError("Empty MELODY track")
    if any(not (math.isfinite(n.start) and math.isfinite(n.end) and 0 <= n.start < n.end)
           or not 0 <= n.pitch <= 127 for n in raw):
        raise ValueError("Invalid source note")
    # Fractional pseudo ticks permit reuse of shared overlap/quantization rules.
    aligned = [SimpleNamespace(start=grid.to_beat(n.start) * 480,
                               end=grid.to_beat(n.end) * 480,
                               pitch=n.pitch, velocity=n.velocity) for n in raw]
    cleaned, issues = clean_notes(aligned, 480)
    first_onset = min(n["onset"] for n in cleaned) / 4 + grid.first_downbeat
    first_bar = max(0, bisect_right(grid.downbeats, first_onset) - 1)
    rejected, windows = Counter(), []
    attempted = 0
    hashes = {"midi": sha256(path), "beat_midi": sha256(beat_path), "key_audio": sha256(key_path)}
    for target_bars in args.target_bars:
        total = 2 + target_bars
        for bar, start_beat in grid.windows(total, args.stride):
            attempted += 1
            timing_error = timing_rejection(midi, grid, start_beat, total)
            if timing_error:
                rejected[timing_error] += 1
                continue
            start = start_beat * 4
            boundary, end = start + 32, start + total * 16
            selected = [n for n in cleaned if start <= n["onset"] < end]
            reasons = {reason for t, reason in issues if start - .5 <= t < end}
            if any(n["onset"] < cut < n["end"] for n in cleaned for cut in (start, boundary)):
                reasons.add("sustain_crosses_seed_or_window_start")
            activities = [section_activity(cleaned, start, 2), section_activity(cleaned, boundary, target_bars)]
            if any(a["note_onsets"] == 0 for a in activities):
                reasons.add("empty_seed_or_target")
            if not args.allow_silent_bars and any(a["silent_bars"] for a in activities):
                reasons.add("full_silent_bar")
            if any(a["onsets_per_bar"] <= 1 and a["sounding_coverage"] < .25 for a in activities):
                reasons.add("extreme_sparse_section")
            if any(n["trimmed_beats"] > args.max_overlap_beats for n in selected):
                reasons.add("excessive_overlap_clipping")
            offgrid = sum(n["onset_error_beats"] > 1 / 16 + 1e-8 for n in selected) / max(len(selected), 1)
            errors = [n[k] for n in selected for k in ("onset_error_beats", "end_error_beats")]
            mean_error = statistics.mean(errors) if errors else 0
            if offgrid > args.max_offgrid_fraction or mean_error > args.max_mean_error:
                reasons.add("excessive_quantization_error")
            seconds_start = grid.times[grid.first_downbeat + start_beat]
            seconds_end = grid.times[grid.first_downbeat + start_beat + total * 4]
            key = window_key(keys, seconds_start, seconds_end)
            if key is None:
                reasons.add("key_change_or_incomplete_key_annotation")
            if reasons:
                rejected.update(reasons)
                continue
            row = {
                "id": f"POP909_{sid}:bar{bar}:2+{target_bars}", "dataset": "POP909",
                "song_id": f"POP909_{sid}", "clip": f"POP909_{sid}", "split": split,
                "emotion": "unknown",  # Compatibility field, not an inferred emotion.
                "key": key, "seed_bars": 2, "target_bars": target_bars,
                "start_bar_in_source": bar, "source_sha256": hashes["midi"],
                "source_start_beat_offset": start_beat,
                "bar_policy": "consecutive annotated four-quarter groups; MIDI 2/4 or 4/4",
                "source_path": str(path.resolve()), "source_hashes": hashes,
                "source_window_seconds": [seconds_start, seconds_end],
                "source_first_downbeat_seconds": grid.bar_time(0),
                "key_annotation_source": "key_audio.txt (aligned source audio annotations)",
                "notes": [{"onset_step": n["onset"] - start,
                           "duration_steps": min(n["end"], end) - n["onset"],
                           "pitch": n["pitch"], "velocity": n["velocity"]} for n in selected],
                "quality": {"seed_activity": activities[0], "target_activity": activities[1],
                            "mean_quantization_error_beats": mean_error,
                            "onset_offgrid_fraction": offgrid,
                            "trimmed_note_fraction": sum(n["trimmed_beats"] > 0 for n in selected) / len(selected),
                            "removed_duration_beats": sum(n["trimmed_beats"] for n in selected),
                            "window_end_crops_note": any(n["end"] > end for n in selected)},
            }
            normalized, reason = normalize_row(row, min_key_adherence=args.min_key_adherence)
            if normalized is None:
                rejected[reason or "normalization_failed"] += 1
            else:
                # normalize_row checks target patches. Check the prefix too so
                # dense seed bars cannot be silently truncated by tokenization.
                try:
                    _bar_patches(normalized["seed_abc"], 2)
                except ValueError as exc:
                    rejected[f"seed_{exc}"] += 1
                    continue
                windows.append(normalized)
    audit = {"song_id": sid, "split": split, "source_hashes": hashes,
             "raw_notes": len(raw), "annotated_complete_bars": grid.bars,
             "leading_empty_bars_skipped": first_bar,
             "first_downbeat_seconds": grid.bar_time(0),
             "annotated_bar_beat_counts": dict(Counter(b-a for a,b in zip(grid.downbeats, grid.downbeats[1:]))),
             "midi_time_signatures": [{"time": t.time, "numerator": t.numerator,
                                       "denominator": t.denominator} for t in midi.time_signature_changes],
             "notes_trimmed": sum(n["trimmed_beats"] > 0 for n in cleaned),
             "ambiguous_events": dict(Counter(reason for _, reason in issues)),
             "windows_attempted": attempted, "eligible_windows": len(windows),
             "window_rejections_nonexclusive": dict(rejected)}
    return windows, audit


def deduplicate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["content_sha256"]].append(row)
    kept, cross, same = [], 0, 0
    for group in groups.values():
        if len({r["split"] for r in group}) != 1:
            cross += len(group)
        else:
            kept.append(min(group, key=lambda r: r["id"]))
            same += len(group) - 1
    return kept, {"cross_split_duplicate_windows_removed": cross,
                  "same_split_duplicate_windows_removed": same}


def json_scalar(value):
    """Keep NumPy-derived audit values numeric rather than stringifying them.

    pretty_midi supplies NumPy times. Comparisons and sums involving these
    values can produce np.bool_/np.int64 even when note pitches are Python ints.
    Reject other unsupported types so schema errors remain visible.
    """
    import numpy as np
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=json_scalar), encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=json_scalar) + "\n")


def export_previews(rows, output, count, seed):
    import pretty_midi
    directory = output / "preview"
    directory.mkdir()
    chosen, seen = [], set()
    for row in sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest()):
        if len(chosen) >= count:
            break
        if row["song_id"] in seen:
            continue
        seen.add(row["song_id"])
        chosen.append(row)
    for i, row in enumerate(chosen, 1):
        # Source excerpt preserves actual performed timing and overlap.
        original = pretty_midi.PrettyMIDI(row["source_path"])
        track = next(t for t in original.instruments if t.name.strip().upper() == "MELODY" and not t.is_drum)
        start, end = row["source_window_seconds"]
        midi = pretty_midi.PrettyMIDI(initial_tempo=100)
        inst = pretty_midi.Instrument(0, name="Original MELODY excerpt")
        for n in track.notes:
            if n.start < end and n.end > start:
                inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, max(n.start, start) - start, min(n.end, end) - start))
        midi.instruments.append(inst)
        midi.write(str(directory / f"{i:02d}_source.mid"))
        # Cleaned comparison uses source pitches, before key normalization.
        midi = pretty_midi.PrettyMIDI(initial_tempo=100)
        inst = pretty_midi.Instrument(0, name="Cleaned MELODY (100 BPM)")
        for n in row["source_notes"]:
            inst.notes.append(pretty_midi.Note(n["velocity"], n["pitch"], n["onset_step"] * .15,
                                               (n["onset_step"] + n["duration_steps"]) * .15))
        midi.instruments.append(inst)
        midi.write(str(directory / f"{i:02d}_cleaned.mid"))
    write_json(directory / "manifest.json", [{"preview": i, "id": row["id"],
               "split": row["split"], "source_key": row["source_key"], "quality": row["quality"],
               "note": "Source retains performed timing; cleaned uses 100 BPM. Compare articulation/pitches, not tempo."}
               for i, row in enumerate(chosen, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/POP909-Dataset/POP909")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/pop909/songs_manifest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/pop909_m1_keynorm_v2")
    parser.add_argument("--target-bars", type=int, nargs="+", choices=(2, 4), default=[2, 4])
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-per-song", type=int, default=12)
    parser.add_argument("--min-key-adherence", type=float, default=.90)
    parser.add_argument("--max-offgrid-fraction", type=float, default=.20)
    parser.add_argument("--max-mean-error", type=float, default=.04, help="Quarter-note beats")
    parser.add_argument("--max-overlap-beats", type=float, default=.25,
                        help="Reject windows needing longer overlap cuts, rather than altering their melody")
    parser.add_argument("--allow-silent-bars", action="store_true",
                        help="Keep internal silent bars in place; never remove and concatenate them")
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.stride < 1 or args.max_per_song < 1 or args.preview_count < 0:
        parser.error("Invalid count or stride")
    if (not 0 <= args.min_key_adherence <= 1 or not 0 <= args.max_offgrid_fraction <= 1
            or not math.isfinite(args.max_mean_error) or args.max_mean_error < 0
            or not math.isfinite(args.max_overlap_beats) or args.max_overlap_beats < 0):
        parser.error("Invalid cleaning threshold")
    try:
        root = normalize_root(args.input)
        folders = sorted(p for p in root.glob("[0-9][0-9][0-9]") if p.is_dir())
        splits = read_splits(args.manifest, [p.name for p in folders])
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(root):
        parser.error("Choose a new output directory outside the original dataset")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", {"status": "started"})
    rows, audits = [], []
    for index, folder in enumerate(folders, 1):
        try:
            windows, audit = prepare_song(folder, splits[folder.name], args)
            rows.extend(windows)
        except (OSError, ValueError, EOFError, KeyError) as exc:
            audit = {"song_id": folder.name, "split": splits[folder.name],
                     "error": f"{type(exc).__name__}: {exc}"}
        audits.append(audit)
        if index % 50 == 0:
            print(f"Scanned {index}/{len(folders)} songs; {len(rows)} eligible windows", flush=True)
    unique, dedup = deduplicate(rows)
    from pocs.melodyt5.m1_v2 import stable_rows_v2
    selected = stable_rows_v2(unique, limit=None, seed=args.seed, max_per_song=args.max_per_song)
    selected.sort(key=lambda r: (r["split"], r["song_id"], r["id"]))
    for split in ("train", "val", "test"):
        write_jsonl(output / f"{split}.jsonl", [r for r in selected if r["split"] == split])
    write_jsonl(output / "windows_all_eligible.jsonl", sorted(unique, key=lambda r: r["id"]))
    write_jsonl(output / "song_audit.jsonl", audits)
    write_json(output / "split_manifest.json", {"source": str(args.manifest.resolve()),
               "sha256": sha256(args.manifest), "songs": {p.name: splits[p.name] for p in folders}})
    rejections = Counter()
    for a in audits:
        rejections.update(a.get("window_rejections_nonexclusive", {}))
    counts = Counter(r["split"] for r in selected)
    summary = {"status": "prepared_unverified" if all(counts[s] for s in ("train", "val", "test")) else "insufficient_data",
               "dataset": "POP909", "input": str(root), "output": str(output),
               "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "songs_scanned": len(folders), "songs_failed": sum("error" in a for a in audits),
               "song_failure_reasons": dict(Counter(a["error"] for a in audits if "error" in a)),
               "windows_before_dedup": len(rows), "deduplication": dedup,
               "selected_windows": len(selected), "selected_by_split": dict(counts),
               "selected_tasks": dict(Counter(f"2+{r['target_bars']}" for r in selected)),
               "selected_by_model_key": dict(Counter(r["model_key"] for r in selected)),
               "songs_by_split": {s: len({r["song_id"] for r in selected if r["split"] == s}) for s in ("train", "val", "test")},
               "window_rejections_nonexclusive": dict(rejections),
               "limitations": ["No musical-quality guarantee or inferred emotion labels",
                               "4/4 and straight sixteenth-note grid only",
                               "Audio-derived key annotations may be imperfect",
                               "Exact normalized-window dedup does not detect all covers or near duplicates"],
               "next_step": "Run scripts/verify_emopia_windows.py on this directory before training"}
    if args.preview_count:
        # Only training previews: reserve validation/test for later evaluation.
        export_previews([r for r in selected if r["split"] == "train"], output, args.preview_count, args.seed)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=json_scalar))
    return 0 if summary["status"] == "prepared_unverified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
