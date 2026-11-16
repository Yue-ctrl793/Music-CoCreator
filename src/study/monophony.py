"""Deterministic monophonic cleanup shared by every melody boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from .models import MusicalMaterial, NoteEvent


def make_monophonic(material: MusicalMaterial) -> MusicalMaterial:
    """Return one non-overlapping melodic line.

    At a shared onset, keep the strongest note for the first event and then the
    note nearest to the previously selected pitch.  A sustained note is clipped
    when the next note begins.  The policy is deterministic so the same input
    always produces the same research artifact.
    """
    if not material.notes:
        return material

    onset_groups: dict[int, list[NoteEvent]] = {}
    for note in material.notes:
        onset_groups.setdefault(note.onset_step, []).append(note)

    selected: list[NoteEvent] = []
    previous_pitch: int | None = None
    for onset in sorted(onset_groups):
        group = onset_groups[onset]
        if previous_pitch is None:
            chosen = min(
                group,
                key=lambda note: (-note.velocity, note.pitch, note.note_id),
            )
        else:
            chosen = min(
                group,
                key=lambda note: (
                    abs(note.pitch - previous_pitch),
                    -note.velocity,
                    note.pitch,
                    note.note_id,
                ),
            )
        selected.append(chosen)
        previous_pitch = chosen.pitch

    clipped: list[NoteEvent] = []
    for index, note in enumerate(selected):
        duration = note.duration_steps
        if index + 1 < len(selected):
            duration = min(duration, selected[index + 1].onset_step - note.onset_step)
        clipped.append(replace(note, duration_steps=max(1, duration)))

    return replace(material, notes=tuple(clipped))


def is_monophonic(notes: Sequence[NoteEvent]) -> bool:
    """Whether no two notes sound at the same time."""
    ordered = sorted(notes, key=lambda note: (note.onset_step, note.pitch))
    return all(
        current.onset_step + current.duration_steps <= following.onset_step
        for current, following in zip(ordered, ordered[1:])
    )
