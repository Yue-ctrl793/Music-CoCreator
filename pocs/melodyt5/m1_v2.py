"""Key-normalization utilities for the MelodyT5 M1 v2 continuation pilot.

M1 v2 trains every major-key example in C major and every minor-key example
in A minor.  Generation can then be transposed back to the user's source key.
This keeps the continuation task relative to the selected key while avoiding
24 sparsely represented absolute-key distributions in a small SFT pilot.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib
import json

import torch

from pocs.melodyt5.abc_codec import _abc_duration, key_to_abc, midi_pitch_to_abc
from src.study.models import MusicalMaterial, NoteEvent


_PITCH_CLASSES = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)


def parse_key(key: str) -> tuple[int, str]:
    """Return tonic pitch class and ``major``/``minor`` for a project key."""
    try:
        root, mode = key.split()
    except ValueError as exc:
        raise ValueError(f"Unsupported key: {key!r}") from exc
    if root not in _PITCH_CLASSES or mode not in {"major", "minor"}:
        raise ValueError(f"Unsupported key: {key!r}")
    return _PITCH_CLASSES[root], mode


def model_key_and_shift(source_key: str) -> tuple[str, int]:
    """Map a source key to C major/A minor using the smallest signed shift."""
    tonic, mode = parse_key(source_key)
    target = 0 if mode == "major" else 9
    # [-6, 5] is deterministic and limits register displacement.
    shift = (target - tonic + 6) % 12 - 6
    return ("C major" if mode == "major" else "A minor"), shift


def scale_pitch_classes(key: str) -> frozenset[int]:
    tonic, mode = parse_key(key)
    intervals = _MAJOR_SCALE if mode == "major" else _MINOR_SCALE
    return frozenset((tonic + interval) % 12 for interval in intervals)


def key_adherence(notes: Iterable[dict | NoteEvent], key: str) -> float:
    """Attack-weighted share of notes belonging to the key's natural scale."""
    notes = tuple(notes)
    if not notes:
        return 0.0
    scale = scale_pitch_classes(key)
    pitches = [int(note["pitch"] if isinstance(note, dict) else note.pitch) for note in notes]
    return sum(pitch % 12 in scale for pitch in pitches) / len(pitches)


def transpose_note_dict(note: dict, semitones: int) -> dict:
    result = dict(note)
    result["pitch"] = int(note["pitch"]) + semitones
    if not 0 <= result["pitch"] <= 127:
        raise ValueError(f"Transposition placed MIDI pitch outside 0..127: {result['pitch']}")
    return result


def transpose_material(
    material: MusicalMaterial,
    semitones: int,
    *,
    material_id: str | None = None,
    origin: str | None = None,
) -> MusicalMaterial:
    notes = tuple(
        NoteEvent(
            note_id=note.note_id,
            onset_step=note.onset_step,
            duration_steps=note.duration_steps,
            pitch=note.pitch + semitones,
            velocity=note.velocity,
            origin=origin or note.origin,
        )
        for note in material.notes
    )
    if any(not 0 <= note.pitch <= 127 for note in notes):
        raise ValueError("Transposition placed a generated note outside MIDI range")
    return MusicalMaterial(
        material_id=material_id or material.material_id,
        start_bar=material.start_bar,
        bar_count=material.bar_count,
        notes=notes,
    )


def _material_from_note_dicts(
    notes: Iterable[dict],
    *,
    start_step: int,
    bars: int,
    material_id: str,
) -> MusicalMaterial:
    stop_step = start_step + bars * 16
    events = tuple(
        NoteEvent(
            note_id=f"{material_id}:{index}",
            onset_step=int(note["onset_step"]) - start_step,
            duration_steps=min(
                int(note["duration_steps"]),
                stop_step - int(note["onset_step"]),
            ),
            pitch=int(note["pitch"]),
            velocity=int(note.get("velocity", 82)),
            origin="dataset:emopia+:key-normalized",
        )
        for index, note in enumerate(notes)
        if start_step <= int(note["onset_step"]) < stop_step
    )
    if not events:
        raise ValueError(f"{material_id} contains no notes")
    if any(note.duration_steps <= 0 for note in events):
        raise ValueError(f"{material_id} contains a non-positive duration")
    if any(
        left.onset_step + left.duration_steps > right.onset_step
        for left, right in zip(events, events[1:])
    ):
        raise ValueError(f"{material_id} is not monophonic")
    return MusicalMaterial(material_id, 0, bars, events)


def _bar_patches(abc: str, expected_bars: int) -> list[str]:
    lines = abc.splitlines()
    if len(lines) != 4:
        raise ValueError("Unexpected conventional ABC layout")
    parts = lines[3].split("|")
    patches = ["|" + parts[1] + "|"] + [part + "|" for part in parts[2:-1]]
    if len(patches) != expected_bars:
        raise ValueError(
            f"Expected {expected_bars} ABC bars, received {len(patches)}"
        )
    if any(len(patch) + 2 > 64 for patch in patches):
        raise ValueError("abc_patch_overflow")
    return patches


def _accidental_state_key(pitch_token: str) -> str:
    """Identify one spelled pitch/octave after removing an accidental prefix."""
    return pitch_token.lstrip("^_=")


def canonical_material_to_abc(material: MusicalMaterial, *, model_key: str) -> str:
    """Encode C/Am material robustly across strict and music21 ABC readers.

    Diatonic naturals normally rely on ``K:C``/``K:Am``. Chromatic accidentals
    are repeated on every occurrence because some readers do not implement
    measure-wide accidental carry. If the same spelled pitch returns to a
    natural later in the bar, an explicit natural sign makes both behaviours
    agree. This is much closer to ordinary ABC than M1 v1's explicit marker on
    every note while remaining independently round-trippable.
    """
    if model_key not in {"C major", "A minor"}:
        raise ValueError(f"M1 v2 canonical encoder does not accept {model_key!r}")
    notes = sorted(material.notes, key=lambda note: note.onset_step)
    total_steps = material.bar_count * 16
    bars = []
    for bar_index in range(material.bar_count):
        bar_start = bar_index * 16
        bar_end = bar_start + 16
        cursor = bar_start
        tokens = []
        chromatic_state: dict[str, bool] = {}
        while cursor < bar_end:
            sounding = next(
                (
                    note
                    for note in notes
                    if note.onset_step <= cursor < note.onset_step + note.duration_steps
                ),
                None,
            )
            if sounding is None:
                next_onset = min(
                    (
                        note.onset_step
                        for note in notes
                        if cursor < note.onset_step < bar_end
                    ),
                    default=bar_end,
                )
                tokens.append(f"z{_abc_duration(next_onset - cursor)}")
                cursor = next_onset
                continue

            note_end = sounding.onset_step + sounding.duration_steps
            segment_end = min(bar_end, note_end)
            pitch_token = midi_pitch_to_abc(sounding.pitch)
            state_key = _accidental_state_key(pitch_token)
            if pitch_token.startswith(("^", "_")):
                # Repeat the accidental even if the same pitch occurred earlier.
                chromatic_state[state_key] = True
            elif chromatic_state.get(state_key):
                pitch_token = "=" + pitch_token
                chromatic_state[state_key] = False
            token = f"{pitch_token}{_abc_duration(segment_end - cursor)}"
            if note_end > bar_end:
                token += "-"
            tokens.append(token)
            cursor = segment_end
        bars.append(" ".join(tokens))
    return (
        f"L:1/16\nM:4/4\nK:{key_to_abc(model_key)}\n"
        f"| {' | '.join(bars)} |\n"
    )


def conventional_abc_pair(
    notes: list[dict],
    *,
    seed_bars: int,
    target_bars: int,
    model_key: str,
) -> tuple[str, str]:
    """Encode normalized seed/target using ordinary ABC key-signature rules."""
    boundary = seed_bars * 16
    seed = _material_from_note_dicts(
        notes,
        start_step=0,
        bars=seed_bars,
        material_id="m1-v2-seed",
    )
    target = _material_from_note_dicts(
        notes,
        start_step=boundary,
        bars=target_bars,
        material_id="m1-v2-target",
    )
    seed_abc = canonical_material_to_abc(seed, model_key=model_key)
    target_abc = canonical_material_to_abc(target, model_key=model_key)
    target_patches = _bar_patches(target_abc, target_bars)
    # The seed already ends in a barline, so the first target patch must not
    # introduce another opening barline.
    target_patches[0] = target_patches[0][1:]
    target_body = "".join(target_patches)
    return seed_abc, target_body


def normalized_content_hash(
    notes: Iterable[dict],
    *,
    model_key: str,
    seed_bars: int,
    target_bars: int,
) -> str:
    signature = {
        "model_key": model_key,
        "seed_bars": seed_bars,
        "target_bars": target_bars,
        "notes": [
            (
                int(note["onset_step"]),
                int(note["duration_steps"]),
                int(note["pitch"]),
            )
            for note in notes
        ],
    }
    return hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()


def stable_rows_v2(
    rows: list[dict],
    *,
    limit: int | None,
    seed: int,
    max_per_song: int | None = None,
) -> list[dict]:
    """Select a deterministic subset balanced by emotion, task, and mode."""
    buckets: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row["emotion"], int(row["target_bars"]), row["model_key"])].append(row)
    for key in buckets:
        buckets[key].sort(
            key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()
        )
    result: list[dict] = []
    per_song: dict[str, int] = defaultdict(int)
    keys = sorted(buckets)
    while keys and (limit is None or len(result) < limit):
        next_keys = []
        for key in keys:
            bucket = buckets[key]
            chosen = None
            while bucket:
                candidate = bucket.pop(0)
                if max_per_song is None or per_song[candidate["song_id"]] < max_per_song:
                    chosen = candidate
                    break
            if chosen is not None:
                result.append(chosen)
                per_song[chosen["song_id"]] += 1
                if limit is not None and len(result) >= limit:
                    break
            if bucket:
                next_keys.append(key)
        keys = next_keys
    return result


def normalize_row(row: dict, *, min_key_adherence: float) -> tuple[dict | None, str | None]:
    """Return one canonical-key row, or a stable rejection reason."""
    source_key = row["key"]
    seed_bars = int(row["seed_bars"])
    target_bars = int(row["target_bars"])
    boundary = seed_bars * 16
    source_notes = [dict(note) for note in row["notes"]]
    seed_notes = [note for note in source_notes if int(note["onset_step"]) < boundary]
    target_notes = [note for note in source_notes if int(note["onset_step"]) >= boundary]
    seed_adherence = key_adherence(seed_notes, source_key)
    target_adherence = key_adherence(target_notes, source_key)
    if seed_adherence < min_key_adherence:
        return None, "seed_below_key_adherence_threshold"
    if target_adherence < min_key_adherence:
        return None, "target_below_key_adherence_threshold"

    model_key, shift = model_key_and_shift(source_key)
    normalized_notes = [transpose_note_dict(note, shift) for note in source_notes]
    try:
        seed_abc, target_abc = conventional_abc_pair(
            normalized_notes,
            seed_bars=seed_bars,
            target_bars=target_bars,
            model_key=model_key,
        )
    except ValueError as exc:
        return None, str(exc)

    result = dict(row)
    result.update(
        schema_version="melodyt5-m1-v2-keynorm",
        source_key=source_key,
        model_key=model_key,
        key=model_key,
        transpose_to_model=shift,
        source_notes=source_notes,
        notes=normalized_notes,
        source_content_sha256=row.get("content_sha256"),
        content_sha256=normalized_content_hash(
            normalized_notes,
            model_key=model_key,
            seed_bars=seed_bars,
            target_bars=target_bars,
        ),
        seed_abc=seed_abc,
        target_abc=target_abc,
        prompt="%%input\n%%generation\n%%output\n" + seed_abc,
    )
    quality = dict(result.get("quality", {}))
    quality["source_seed_key_adherence"] = seed_adherence
    quality["source_target_key_adherence"] = target_adherence
    result["quality"] = quality
    return result, None


def load_m1_v2_checkpoint(path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "scope",
        "state",
        "base_weights_sha256",
        "normalization",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Not an M1 v2 partial MelodyT5 checkpoint")
    if payload["format"] != "melodyt5-m1-v2-partial-v1":
        raise ValueError(f"Unsupported M1 v2 checkpoint format: {payload['format']}")
    expected = {
        "major_model_key": "C major",
        "minor_model_key": "A minor",
        "abc": "conventional-key-signature",
    }
    if payload["normalization"] != expected:
        raise ValueError("Checkpoint uses an incompatible key-normalization contract")
    return payload
