"""Small, UI-independent helpers for editing a two-bar seed melody."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .models import MusicalMaterial, NoteEvent
from .monophony import make_monophonic


STEPS_PER_BAR = 16
KEY_OPTIONS = (
    "C major",
    "C# major",
    "D major",
    "Eb major",
    "E major",
    "F major",
    "F# major",
    "G major",
    "Ab major",
    "A major",
    "Bb major",
    "B major",
    "C minor",
    "C# minor",
    "D minor",
    "Eb minor",
    "E minor",
    "F minor",
    "F# minor",
    "G minor",
    "Ab minor",
    "A minor",
    "Bb minor",
    "B minor",
)

_ROOT_PITCH_CLASSES = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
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
}
_SCALE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}


def parse_number_notation(
    notation: str,
    *,
    key: str = "C major",
    note_steps: int = 4,
    bar_count: int = 2,
    return_onsets: bool = False,
) -> (
    frozenset[tuple[int, int]]
    | tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]]
):
    """Convert compact scale degrees into occupied piano-roll cells.

    Digits 1-7 are scale degrees, 0 is a rest, '-' holds the preceding note,
    #/b alter the next degree, and apostrophes/commas move it by octaves.
    """
    if note_steps <= 0 or bar_count <= 0:
        raise ValueError("Note length and bar count must be positive")
    try:
        root_name, mode = key.split()
        root_pc = _ROOT_PITCH_CLASSES[root_name]
        scale = _SCALE_INTERVALS[mode]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Unsupported key: {key}") from exc

    compact = "".join(character for character in notation if not character.isspace())
    total_steps = bar_count * STEPS_PER_BAR
    cursor = 0
    index = 0
    cells: set[tuple[int, int]] = set()
    onsets: set[tuple[int, int]] = set()
    previous_pitch: int | None = None

    while index < len(compact):
        character = compact[index]
        if character == "|":
            index += 1
            continue
        if character == "-":
            if previous_pitch is None:
                raise ValueError("A hold '-' needs a preceding note")
            _fill_cells(cells, previous_pitch, cursor, note_steps, total_steps)
            cursor += note_steps
            index += 1
            continue

        accidental = 0
        if character in {"#", "b"}:
            accidental = 1 if character == "#" else -1
            index += 1
            if index >= len(compact):
                raise ValueError("An accidental must be followed by a scale degree")
            character = compact[index]
        if character not in "01234567":
            raise ValueError(f"Unsupported symbol: {character}")

        degree = int(character)
        index += 1
        octave_shift = 0
        while index < len(compact) and compact[index] in {"'", ","}:
            octave_shift += 12 if compact[index] == "'" else -12
            index += 1

        if cursor + note_steps > total_steps:
            raise ValueError(f"The notation is longer than {bar_count} bars")
        if degree == 0:
            previous_pitch = None
            cursor += note_steps
            continue

        pitch = 60 + root_pc + scale[degree - 1] + accidental + octave_shift
        if not 0 <= pitch <= 127:
            raise ValueError("A note falls outside the MIDI pitch range")
        _fill_cells(cells, pitch, cursor, note_steps, total_steps)
        onsets.add((pitch, cursor))
        previous_pitch = pitch
        cursor += note_steps

    if not cells:
        raise ValueError("Enter at least one note")
    frozen_cells = frozenset(cells)
    if return_onsets:
        return frozen_cells, frozenset(onsets)
    return frozen_cells


def cells_to_material(
    cells: frozenset[tuple[int, int]] | set[tuple[int, int]],
    *,
    material_id: str = "editable-two-bar-seed",
    bar_count: int = 2,
    velocity: int = 82,
    forced_onsets: frozenset[tuple[int, int]] | None = None,
) -> MusicalMaterial:
    """Merge adjacent occupied cells into canonical NoteEvents."""
    total_steps = bar_count * STEPS_PER_BAR
    by_pitch: dict[int, list[int]] = defaultdict(list)
    for pitch, step in cells:
        if not 0 <= pitch <= 127:
            raise ValueError("Piano-roll pitch must be a MIDI value")
        if not 0 <= step < total_steps:
            raise ValueError("Piano-roll step is outside the seed")
        by_pitch[pitch].append(step)

    notes: list[NoteEvent] = []
    onset_markers = forced_onsets or frozenset()
    for pitch in sorted(by_pitch):
        steps = sorted(set(by_pitch[pitch]))
        if not steps:
            continue
        run_start = steps[0]
        previous = steps[0]
        for step in (*steps[1:], None):
            if (
                step is not None
                and step == previous + 1
                and (pitch, step) not in onset_markers
            ):
                previous = step
                continue
            notes.append(
                NoteEvent(
                    note_id=f"{material_id}:{len(notes)}",
                    onset_step=run_start,
                    duration_steps=previous - run_start + 1,
                    pitch=pitch,
                    velocity=velocity,
                    origin="participant-seed",
                )
            )
            if step is not None:
                run_start = step
                previous = step

    return make_monophonic(
        MusicalMaterial(
            material_id=material_id,
            start_bar=0,
            bar_count=bar_count,
            notes=tuple(sorted(notes, key=lambda note: (note.onset_step, note.pitch))),
        )
    )


def natural_onsets(
    cells: frozenset[tuple[int, int]] | set[tuple[int, int]],
) -> frozenset[tuple[int, int]]:
    """Return the first occupied cell in each contiguous pitch run."""
    cell_set = set(cells)
    return frozenset(
        (pitch, step)
        for pitch, step in cell_set
        if (pitch, step - 1) not in cell_set
    )


def material_to_editor_notes(material: MusicalMaterial) -> list[dict[str, int | str]]:
    """Convert canonical notes to the lightweight piano-roll payload."""
    return [
        {
            "id": note.note_id,
            "onset": note.onset_step,
            "duration": note.duration_steps,
            "pitch": note.pitch,
            "velocity": note.velocity,
        }
        for note in material.notes
    ]


def editor_notes_to_material(
    records: list[dict[str, Any]],
    *,
    material_id: str = "editable-two-bar-seed",
    bar_count: int = 2,
) -> MusicalMaterial:
    """Validate a graphical-editor payload and return canonical notes."""
    total_steps = bar_count * STEPS_PER_BAR
    notes: list[NoteEvent] = []
    used_ids: set[str] = set()
    for index, record in enumerate(records):
        onset = int(record["onset"])
        duration = int(record["duration"])
        pitch = int(record["pitch"])
        velocity = int(record.get("velocity", 82))
        if not 0 <= onset < total_steps:
            raise ValueError("Piano-roll onset is outside the seed")
        if duration <= 0 or onset + duration > total_steps:
            raise ValueError("Piano-roll note extends outside the seed")
        raw_id = str(record.get("id") or f"note-{index}")
        note_id = raw_id if raw_id not in used_ids else f"{raw_id}-{index}"
        used_ids.add(note_id)
        notes.append(
            NoteEvent(
                note_id=note_id,
                onset_step=onset,
                duration_steps=duration,
                pitch=pitch,
                velocity=velocity,
                origin="participant-seed",
            )
        )
    return make_monophonic(
        MusicalMaterial(
            material_id=material_id,
            start_bar=0,
            bar_count=bar_count,
            notes=tuple(sorted(notes, key=lambda note: (note.onset_step, note.pitch))),
        )
    )


def default_seed_cells() -> frozenset[tuple[int, int]]:
    phrase = (
        (0, 4, 64),
        (4, 2, 67),
        (6, 2, 69),
        (8, 4, 67),
        (12, 4, 64),
        (16, 4, 62),
        (20, 4, 64),
        (24, 6, 67),
        (30, 2, 71),
    )
    return frozenset(
        (pitch, step)
        for onset, duration, pitch in phrase
        for step in range(onset, onset + duration)
    )


def _fill_cells(
    cells: set[tuple[int, int]],
    pitch: int,
    start: int,
    duration: int,
    total_steps: int,
) -> None:
    if start + duration > total_steps:
        raise ValueError("The notation is longer than the seed")
    cells.update((pitch, step) for step in range(start, start + duration))
