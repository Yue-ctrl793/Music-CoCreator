"""Audit EMOPIA+ MIDI melody tracks and optionally export conservative SFT windows.

Raw files are read only. No pickle files, model weights or network are used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def song_id(stem):
    match = re.fullmatch(r"Q[1-4]_(.+)_(\d+)", stem)
    if not match:
        raise ValueError(f"Unexpected clip filename: {stem}")
    return match.group(1)


def split_manifest(root):
    songs, clips = defaultdict(set), defaultdict(set)
    for split in ("train", "val", "test"):
        with (root / "split" / f"{split}_SL.csv").open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                songs[row["songID"]].add(split)
        with (root / "split" / f"{split}_clip.csv").open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                clips[Path(row["clip_name"]).stem].add(split)
    leaks = {s: sorted(v) for s, v in songs.items() if len(v) != 1}
    clip_song_splits = defaultdict(set)
    for clip, splits in clips.items():
        clip_song_splits[song_id(clip)].update(splits)
    return songs, clips, {"official_song_split_conflicts": leaks,
                         "clip_split_song_leaks": {s: sorted(v) for s, v in clip_song_splits.items() if len(v) > 1}}


def quantize(value, grid):
    return int(math.floor(value / grid + 0.5))


def overlap_stats(notes, ppq):
    events = defaultdict(int)
    for n in notes:
        events[n.start] += 1
        events[n.end] -= 1
    active, previous, sounding, overlap = 0, 0, 0, 0
    for t, delta in sorted(events.items()):
        if active > 0:
            sounding += t - previous
        if active > 1:
            overlap += t - previous
        active += delta
        previous = t
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch, n.end))
    conflicts = [max(0, a.end - b.start) for a, b in zip(ordered, ordered[1:])]
    onsets = defaultdict(set)
    for n in notes:
        onsets[n.start].add(n.pitch)
    return {"overlap_sounding_fraction": overlap / max(sounding, 1),
            "overlapping_adjacent_pairs": sum(c > 0 for c in conflicts),
            "overlap_pairs_over_quarter_beat": sum(c > ppq / 4 for c in conflicts),
            "simultaneous_pitch_groups": sum(len(v) > 1 for v in onsets.values())}


def audit_file(path, keynames, songs, clips):
    import miditoolkit
    midi = miditoolkit.MidiFile(str(path))
    sid = song_id(path.stem)
    row = {"clip": path.stem, "song_id": sid, "emotion": path.stem[:2], "source_sha256": sha256(path),
           "song_splits": sorted(songs.get(sid, set())), "clip_splits": sorted(clips.get(path.stem, set())),
           "tracks": [{"name": i.name, "notes": len(i.notes)} for i in midi.instruments],
           "ppq": midi.ticks_per_beat, "key": keynames.get(path.stem),
           "time_signatures": [[s.time, s.numerator, s.denominator] for s in midi.time_signature_changes],
           "tempo_events": len(midi.tempo_changes)}
    tracks = [i for i in midi.instruments if i.name.strip().lower() == "melody" and not i.is_drum]
    row["melody_tracks"] = len(tracks)
    if len(tracks) != 1:
        row["error"] = "missing_or_ambiguous_melody_track"
        return row, midi, []
    raw = tracks[0].notes
    notes = sorted([n for n in raw if n.end > n.start >= 0 and 0 <= n.pitch <= 127],
                   key=lambda n: (n.start, n.pitch, n.end))
    row["invalid_notes"] = len(raw) - len(notes)
    row["notes"] = len(notes)
    row["exact_duplicates"] = len(notes) - len({(n.start, n.end, n.pitch) for n in notes})
    if not notes:
        row["error"] = "empty_melody"
        return row, midi, notes
    ppq = midi.ticks_per_beat
    bar = 4 * ppq
    errors = [abs(v - quantize(v, ppq / 4) * ppq / 4) / ppq for n in notes for v in (n.start, n.end)]
    first, last = min(n.start for n in notes), max(n.end for n in notes)
    occupied = {b for n in notes for b in range(n.start // bar, (n.end - 1) // bar + 1)}
    row.update(overlap_stats(notes, ppq))
    row.update(first_note_tick=first, last_note_tick=last,
               leading_empty_bars=first // bar, melody_span_bars=math.ceil(last / bar) - first // bar,
               internal_empty_bars=sum(b not in occupied for b in range(first // bar, math.ceil(last / bar))),
               quantization_mean_error_beats=statistics.mean(errors),
               quantization_large_error_fraction=sum(e > 1 / 16 + 1e-8 for e in errors) / len(errors),
               pitch_min=min(n.pitch for n in notes), pitch_max=max(n.pitch for n in notes))
    return row, midi, notes


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return {"min": values[0], "median": statistics.median(values),
            "p90": values[min(len(values) - 1, int(len(values) * .9))], "max": values[-1]}


def clean_notes(notes, ppq):
    """Preserve every unique onset; clip only tails overlapping the next onset.

    Ambiguous simultaneous pitches and quantization collisions are marked so
    affected windows can be rejected, rather than silently choosing a pitch.
    """
    groups = defaultdict(list)
    for n in notes:
        groups[n.start].append(n)
    selected, issues = [], []
    for start, group in sorted(groups.items()):
        unique = {(n.pitch, n.end): n for n in group}
        if len({n.pitch for n in unique.values()}) > 1:
            issues.append((start / ppq * 4, "simultaneous_pitches"))
        # Same-pitch duplicate durations: keep longest; multi-pitch groups are
        # flagged and never enter an accepted training window.
        selected.append(max(unique.values(), key=lambda n: (n.end, n.velocity, n.pitch)))
    clean = []
    for i, note in enumerate(selected):
        end = min(note.end, selected[i + 1].start) if i + 1 < len(selected) else note.end
        start_step, end_step = quantize(note.start, ppq / 4), quantize(end, ppq / 4)
        if end_step <= start_step:
            issues.append((note.start / ppq * 4, "collapsed_duration"))
            end_step = start_step + 1
        clean.append({"onset": start_step, "end": end_step, "pitch": note.pitch,
                      "velocity": min(127, max(1, note.velocity)),
                      "raw_start": note.start, "raw_end": note.end, "clipped_end": end,
                      "trimmed_beats": (note.end - end) / ppq,
                      "onset_error_beats": abs(note.start - start_step * ppq / 4) / ppq,
                      "end_error_beats": abs(end - end_step * ppq / 4) / ppq})
    for a, b in zip(clean, clean[1:]):
        if a["onset"] == b["onset"]:
            issues.append((a["onset"], "quantized_onset_collision"))
        if a["end"] > b["onset"]:
            issues.append((b["onset"], "quantized_overlap"))
    return clean, issues


def key_label(value):
    if not re.fullmatch(r"[A-Ga-g][#b]?", value or ""):
        raise ValueError(f"Unsupported source key: {value}")
    return value[0].upper() + value[1:] + (" major" if value[0].isupper() else " minor")


def window_abc(notes, start, bars, key):
    from pocs.melodyt5.abc_codec import _key_spelling_context, _midi_pitch_to_key_aware_abc, key_to_abc
    from src.study.models import MusicalMaterial, NoteEvent
    end = start + bars * 16
    events = tuple(NoteEvent(str(i), n["onset"] - start,
                             min(n["end"], end) - n["onset"], n["pitch"], n["velocity"])
                   for i, n in enumerate(notes) if start <= n["onset"] < end)
    material = MusicalMaterial("emopia-window", 0, bars, events)
    # Guard before calling the product encoder, which itself normalizes monophony.
    if any(a.onset_step + a.duration_steps > b.onset_step for a, b in zip(events, events[1:])):
        raise ValueError("Non-monophonic window reached ABC encoder")
    # Spell every sounding pitch explicitly, including natural signs. This is
    # slightly more verbose than conventional ABC, but remains unambiguous for
    # rare theoretical keys (for example D# major) across MelodyT5's tokenizer
    # and independent ABC readers such as music21.
    spellings, _ = _key_spelling_context(key)
    bodies = []
    for bar in range(bars):
        cursor, stop = bar * 16, (bar + 1) * 16
        tokens = []
        while cursor < stop:
            sounding = next((n for n in events if n.onset_step <= cursor < n.onset_step + n.duration_steps), None)
            if sounding is None:
                next_start = min((n.onset_step for n in events if cursor < n.onset_step < stop), default=stop)
                tokens.append(f"z{next_start - cursor}")
                cursor = next_start
            else:
                note_end = sounding.onset_step + sounding.duration_steps
                segment_end = min(stop, note_end)
                token = _midi_pitch_to_key_aware_abc(
                    sounding.pitch,
                    spellings=spellings,
                    signature_accidentals={letter: 99 for letter in "ABCDEFG"},
                    accidental_state={},
                )
                tokens.append(token + str(segment_end - cursor) + ("-" if note_end > stop else ""))
                cursor = segment_end
        bodies.append(" ".join(tokens))
    abc = f"L:1/16\nM:4/4\nK:{key_to_abc(key)}\n| " + " | ".join(bodies) + " |\n"
    # Match vendor patch boundaries, including the opening barline and spaces.
    headers = abc.splitlines()[:3]
    body = abc.splitlines()[3]
    parts = body.split("|")
    patches = ["|" + parts[1] + "|"] + [part + "|" for part in parts[2:-1]]
    if len(patches) != bars:
        raise ValueError("Unexpected encoded bar count")
    if any(len(p) + 2 > 64 for p in patches + [h + "\n" for h in headers]):
        raise ValueError("abc_patch_overflow")
    if not abc.isascii():
        raise ValueError("Non-ASCII ABC")
    return abc, patches, material


def section_activity(notes, start, bars):
    """Summarize attacks, sounding coverage, and completely silent bars."""
    end = start + bars * 16
    selected = [n for n in notes if start <= n["onset"] < end]
    covered_steps = set()
    occupied_bars = set()
    for note in selected:
        note_end = min(note["end"], end)
        covered_steps.update(range(max(start, note["onset"]), note_end))
        first_bar = (note["onset"] - start) // 16
        last_bar = (note_end - 1 - start) // 16
        occupied_bars.update(range(first_bar, last_bar + 1))
    return {
        "note_onsets": len(selected),
        "onsets_per_bar": len(selected) / bars,
        "sounding_coverage": len(covered_steps) / (bars * 16),
        "silent_bars": bars - len(occupied_bars),
    }


def make_windows(row, midi, notes, args):
    rejected = Counter()
    if row.get("error") or len(row["song_splits"]) != 1 or row["clip_splits"] != row["song_splits"]:
        return [], {"invalid_or_split_mismatch": 1}, {}
    if any(s.numerator != 4 or s.denominator != 4 for s in midi.time_signature_changes):
        return [], {"unsupported_meter": 1}, {}
    label = key_label(row["key"])
    cleaned, issues = clean_notes(notes, midi.ticks_per_beat)
    # Only remove WHOLE leading bars. Within-bar pickup rests remain intact.
    first_bar = min(n["onset"] for n in cleaned) // 16
    # Do not create padded training material beyond the last sounding melody.
    last_complete_bar = max(n["end"] for n in cleaned) // 16
    windows = []
    for target_bars in args.target_bars:
        total_bars = 2 + target_bars
        for bar in range(first_bar, last_complete_bar - total_bars + 1, args.stride):
            start, boundary, end = bar * 16, (bar + 2) * 16, (bar + total_bars) * 16
            reasons = {reason for t, reason in issues if start - .5 <= t < end}
            # A sustained note at a cut would need an open tie in the prefix.
            # Keep ties INSIDE each segment; skip boundary-crossing windows for
            # this first pilot instead of manufacturing an extra onset.
            if any(n["onset"] < start < n["end"] or n["onset"] < boundary < n["end"] for n in cleaned):
                reasons.add("sustain_crosses_seed_or_window_start")
            selected = [n for n in cleaned if start <= n["onset"] < end]
            seed = [n for n in selected if n["onset"] < boundary]
            target = [n for n in selected if n["onset"] >= boundary]
            if not seed or not target:
                reasons.add("empty_seed_or_target")
            seed_activity = section_activity(cleaned, start, 2)
            target_activity = section_activity(cleaned, boundary, target_bars)
            if not args.allow_silent_bars and (
                seed_activity["silent_bars"] or target_activity["silent_bars"]
            ):
                reasons.add("full_silent_bar")
            # Preserve ordinary sparse phrases and sustained notes. Remove only
            # the joint extreme of very few attacks and almost no sounding time.
            if any(
                activity["onsets_per_bar"] <= args.extreme_max_onsets_per_bar
                and activity["sounding_coverage"] < args.extreme_max_coverage
                for activity in (seed_activity, target_activity)
            ):
                reasons.add("extreme_sparse_section")
            # Do not remove rests or impose a minimum note density. Assess timing
            # distortion locally, so one triplet section does not reject a song.
            onset_errors = [n["onset_error_beats"] for n in selected]
            all_errors = [v for n in selected for v in (n["onset_error_beats"], n["end_error_beats"])]
            large_fraction = sum(e > 1 / 16 + 1e-8 for e in onset_errors) / max(len(onset_errors), 1)
            mean_error = statistics.mean(all_errors) if all_errors else 0
            if large_fraction > args.max_offgrid_fraction or mean_error > args.max_mean_error:
                reasons.add("excessive_quantization_error")
            if reasons:
                rejected.update(reasons)
                continue
            try:
                prefix, _, _ = window_abc(cleaned, start, 2, label)
                _, target_patches, _ = window_abc(cleaned, boundary, target_bars, label)
                # Prefix already ends with a barline; remove target's leading
                # opening barline to prevent a repeat/double-bar boundary.
                target_patches[0] = target_patches[0][1:]
                target_body = "".join(target_patches)
                if any(len(p) + 2 > 64 for p in target_patches):
                    raise ValueError("abc_patch_overflow")
            except Exception as exc:
                rejected[str(exc)] += 1
                continue
            signature = [(n["onset"] - start, min(n["end"], end) - n["onset"], n["pitch"]) for n in selected]
            digest = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
            windows.append({"id": f"{row['clip']}:bar{bar}:2+{target_bars}", "clip": row["clip"],
                            "song_id": row["song_id"], "split": row["song_splits"][0],
                            "emotion": row["emotion"], "key": label, "source_sha256": row["source_sha256"],
                            "start_bar_in_source": bar, "seed_bars": 2, "target_bars": target_bars,
                            "seed_abc": prefix, "target_abc": target_body,
                            "prompt": "%%input\n%%generation\n%%output\n" + prefix,
                            "content_sha256": digest,
                            "notes": [{"onset_step": n["onset"] - start,
                                       "duration_steps": min(n["end"], end) - n["onset"],
                                       "pitch": n["pitch"], "velocity": n["velocity"]} for n in selected],
                            "quality": {"onset_offgrid_fraction": large_fraction,
                                        "mean_quantization_error_beats": mean_error,
                                        "trimmed_note_fraction": sum(n["trimmed_beats"] > 0 for n in selected) / len(selected),
                                        "removed_duration_beats": sum(n["trimmed_beats"] for n in selected),
                                        "window_end_crops_note": any(n["end"] > end for n in selected),
                                        "seed_activity": seed_activity,
                                        "target_activity": target_activity}})
    stats = {"notes_trimmed": sum(n["trimmed_beats"] > 0 for n in cleaned),
             "notes_after_dedup": len(cleaned), "issues": dict(Counter(reason for _, reason in issues)),
             "removed_duration_beats": sum(n["trimmed_beats"] for n in cleaned)}
    return windows, dict(rejected), stats


def export_clean(windows, output, args):
    by_content = defaultdict(list)
    for window in windows:
        by_content[window["content_sha256"]].append(window)
    unique, cross_split = [], 0
    for group in by_content.values():
        if len({w["split"] for w in group}) > 1:
            cross_split += len(group)
            continue
        unique.append(sorted(group, key=lambda w: w["id"])[0])
    by_song = defaultdict(list)
    for w in unique:
        by_song[w["song_id"]].append(w)
    selected = []
    for group in by_song.values():
        # Stable hash sampling avoids always taking opening bars or only 2+2.
        group.sort(key=lambda w: hashlib.sha256((str(args.seed) + w["id"]).encode()).hexdigest())
        selected.extend(group[:args.max_per_song])
    selected.sort(key=lambda w: (w["split"], w["song_id"], w["id"]))
    with (output / "windows_all_eligible.jsonl").open("w") as f:
        for w in unique:
            f.write(json.dumps(w) + "\n")
    for split in ("train", "val", "test"):
        with (output / f"{split}.jsonl").open("w") as f:
            for w in selected:
                if w["split"] == split:
                    f.write(json.dumps(w) + "\n")
    return selected, {"eligible_before_dedup": len(windows), "cross_split_duplicate_windows_removed": cross_split,
                      "unique_eligible": len(unique), "selected_after_song_cap": len(selected),
                      "selected_by_split": dict(Counter(w["split"] for w in selected)),
                      "songs_by_split": {s: len({w["song_id"] for w in selected if w["split"] == s})
                                         for s in ("train", "val", "test")},
                      "selected_emotions": dict(Counter(w["emotion"] for w in selected)),
                      "tasks": dict(Counter(f"2+{w['target_bars']}" for w in selected))}


def export_previews(windows, output, root, count):
    import miditoolkit
    directory = output / "preview"
    directory.mkdir()
    # Distribute previews across songs, with both high- and low-edit cases.
    seen, chosen = set(), []
    ordered = sorted(windows, key=lambda w: w["quality"]["removed_duration_beats"])
    for i in range(len(ordered)):
        w = ordered[i // 2] if i % 2 == 0 else ordered[-1 - i // 2]
        if w["song_id"] in seen:
            continue
        seen.add(w["song_id"])
        chosen.append(w)
        if len(chosen) >= count:
            break
    for index, w in enumerate(chosen):
        prefix = f"{index:02d}_{w['clip']}_bar{w['start_bar_in_source']}"
        raw = miditoolkit.MidiFile(str(root / "midis" / (w["clip"] + ".mid")))
        ppq = raw.ticks_per_beat
        start, end = w["start_bar_in_source"] * ppq * 4, (w["start_bar_in_source"] + 2 + w["target_bars"]) * ppq * 4
        track = next(i for i in raw.instruments if i.name.strip().lower() == "melody")
        for version in ("original", "cleaned"):
            midi = miditoolkit.MidiFile(ticks_per_beat=480)
            instrument = miditoolkit.Instrument(0, name="Melody")
            if version == "original":
                for n in track.notes:
                    if n.start < end and n.end > start:
                        instrument.notes.append(miditoolkit.Note(n.velocity, n.pitch,
                            round((max(n.start, start) - start) / ppq * 480),
                            round((min(n.end, end) - start) / ppq * 480)))
            else:
                instrument.notes = [miditoolkit.Note(n["velocity"], n["pitch"], n["onset_step"] * 120,
                                                    (n["onset_step"] + n["duration_steps"]) * 120) for n in w["notes"]]
            midi.instruments = [instrument]
            midi.time_signature_changes = [miditoolkit.TimeSignature(4, 4, 0)]
            # Same fixed tempo for both versions: compare timing/notes, not rubato.
            midi.tempo_changes = [miditoolkit.TempoChange(100, 0)]
            midi.dump(str(directory / f"{prefix}_{version}.mid"))
        (directory / f"{prefix}.abc").write_text("X:1\n" + w["seed_abc"] + w["target_abc"])
    json_write(directory / "manifest.json", chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/EMOPIA+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clean", action="store_true", help="Also export conservative monophonic windows")
    parser.add_argument("--target-bars", type=int, nargs="+", default=[2, 4], choices=[2, 4])
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-offgrid-fraction", type=float, default=0.2)
    parser.add_argument("--max-mean-error", type=float, default=0.04, help="Quarter-note beats")
    parser.add_argument("--max-per-song", type=int, default=12)
    parser.add_argument(
        "--allow-silent-bars",
        action="store_true",
        help="Keep windows containing a completely silent seed or target bar",
    )
    parser.add_argument("--extreme-max-onsets-per-bar", type=float, default=1.0)
    parser.add_argument("--extreme-max-coverage", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--preview-count", type=int, default=12)
    args = parser.parse_args()
    if args.stride < 1 or args.max_per_song < 1 or args.preview_count < 0:
        parser.error("Invalid count/stride")
    if not 0 <= args.max_offgrid_fraction <= 1 or args.max_mean_error < 0:
        parser.error("Invalid quantization threshold")
    if args.extreme_max_onsets_per_bar < 0 or not 0 <= args.extreme_max_coverage <= 1:
        parser.error("Invalid extreme-sparsity threshold")
    output = (args.output or ROOT / "runs" / ("emopia_audit_" + time.strftime("%Y%m%d_%H%M%S"))).resolve()
    if output.is_relative_to(args.input.resolve()):
        parser.error("Output must be outside the original dataset directory")
    if not list((args.input / "midis").glob("*.mid")):
        parser.error("No MIDI files found in input/midis")
    output.mkdir(parents=True, exist_ok=False)
    keynames = json.loads((args.input / "adjust_keyname.json").read_text())
    songs, clips, split_report = split_manifest(args.input)
    rows, windows = [], []
    rejection_counts = Counter()
    for path in sorted((args.input / "midis").glob("*.mid")):
        try:
            row, midi, notes = audit_file(path, keynames, songs, clips)
            if args.clean:
                candidates, rejections, cleanup = make_windows(row, midi, notes, args)
                windows.extend(candidates)
                row.update(cleanup=cleanup, window_rejections=rejections, eligible_windows=len(candidates))
                rejection_counts.update(rejections)
        except Exception as exc:
            row = {"clip": path.stem, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    with (output / "clips.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    valid = [r for r in rows if "error" not in r]
    metrics = ("notes", "leading_empty_bars", "melody_span_bars", "internal_empty_bars",
               "overlap_sounding_fraction", "overlapping_adjacent_pairs",
               "overlap_pairs_over_quarter_beat", "simultaneous_pitch_groups",
               "quantization_mean_error_beats", "quantization_large_error_fraction")
    summary = {"files": len(rows), "readable_melodies": len(valid),
               "unique_songs": len({r["song_id"] for r in valid}),
               "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
               "split_check": split_report,
               "metrics": {k: distribution([r[k] for r in valid]) for k in metrics},
               "affected_clips": {k: sum(r[k] > 0 for r in valid) for k in metrics},
               "time_signatures": dict(Counter(str(r["time_signatures"]) for r in valid)),
               "missing_keys": sum(r["key"] is None for r in valid)}
    summary["configuration"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary["script_sha256"] = sha256(Path(__file__))
    summary["encoding"] = (
        "key-aware ABC with an explicit accidental or natural on every note; "
        "ties within segments preserved"
    )
    if args.clean:
        selected, cleaning_summary = export_clean(windows, output, args)
        summary["cleaning"] = cleaning_summary
        summary["cleaning"]["window_rejection_reasons_nonexclusive"] = dict(rejection_counts)
        summary["cleaning"]["clips_with_eligible_windows"] = sum(r.get("eligible_windows", 0) > 0 for r in rows)
        if args.preview_count and selected:
            export_previews(selected, output, args.input, args.preview_count)
    json_write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
