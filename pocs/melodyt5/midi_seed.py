"""Import a short monophonic seed from a Standard MIDI File."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import mido

from src.study.models import MusicalMaterial, NoteEvent
from src.study.monophony import make_monophonic


@dataclass(frozen=True)
class MidiSeedTrack:
    track_index: int
    name: str
    source_note_count: int
    material: MusicalMaterial

    @property
    def label(self) -> str:
        return f"{self.name} · {self.source_note_count} notes"


def _track_notes(
    track: mido.MidiTrack,
    *,
    track_index: int,
    ticks_per_beat: int,
    total_steps: int,
) -> tuple[NoteEvent, ...]:
    absolute_tick = 0
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    completed: list[tuple[int, int, int, int]] = []

    for message in track:
        absolute_tick += message.time
        if message.type not in {"note_on", "note_off"}:
            continue
        channel = int(getattr(message, "channel", 0))
        if channel == 9:  # General MIDI percussion channel.
            continue
        key = (channel, int(message.note))
        is_on = message.type == "note_on" and int(message.velocity) > 0
        if is_on:
            active.setdefault(key, []).append((absolute_tick, int(message.velocity)))
            continue
        starts = active.get(key)
        if not starts:
            continue
        start_tick, velocity = starts.pop(0)
        if not starts:
            active.pop(key, None)
        completed.append((start_tick, max(start_tick + 1, absolute_tick), key[1], velocity))

    if not completed:
        return ()

    first_tick = min(start for start, _, _, _ in completed)
    steps_per_tick = 4 / ticks_per_beat
    notes: list[NoteEvent] = []
    for source_index, (start, end, pitch, velocity) in enumerate(completed):
        onset = round((start - first_tick) * steps_per_tick)
        duration = max(1, round((end - start) * steps_per_tick))
        if onset >= total_steps:
            continue
        duration = min(duration, total_steps - onset)
        notes.append(
            NoteEvent(
                note_id=f"midi-{track_index}-{source_index}",
                onset_step=onset,
                duration_steps=duration,
                pitch=pitch,
                velocity=max(1, min(127, velocity)),
                origin="participant-midi-seed",
            )
        )
    return tuple(sorted(notes, key=lambda note: (note.onset_step, note.pitch)))


def parse_midi_seed_tracks(
    data: bytes,
    *,
    bar_count: int | None = None,
    max_bars: int = 16,
) -> tuple[MidiSeedTrack, ...]:
    """Return non-drum tracks on the local grid, preserving each track's length."""

    if not data:
        raise ValueError("The MIDI file is empty.")
    if bar_count is not None and bar_count <= 0:
        raise ValueError("bar_count must be positive")
    if max_bars <= 0:
        raise ValueError("max_bars must be positive")
    try:
        midi = mido.MidiFile(file=BytesIO(data))
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError("This file could not be read as MIDI.") from exc

    total_steps = (bar_count or max_bars) * 16
    results: list[MidiSeedTrack] = []
    for track_index, track in enumerate(midi.tracks):
        source_notes = _track_notes(
            track,
            track_index=track_index,
            ticks_per_beat=midi.ticks_per_beat,
            total_steps=total_steps,
        )
        if not source_notes:
            continue
        end_step = max(note.onset_step + note.duration_steps for note in source_notes)
        imported_bar_count = bar_count or max(1, (end_step + 15) // 16)
        material = make_monophonic(
            MusicalMaterial(
                material_id=f"midi-seed-track-{track_index}",
                start_bar=0,
                bar_count=imported_bar_count,
                notes=source_notes,
            )
        )
        name = next(
            (
                str(message.name).strip()
                for message in track
                if message.type == "track_name" and str(message.name).strip()
            ),
            f"Track {track_index + 1}",
        )
        results.append(
            MidiSeedTrack(
                track_index=track_index,
                name=name,
                source_note_count=len(source_notes),
                material=material,
            )
        )

    if not results:
        raise ValueError("No pitched note track was found in this MIDI file.")
    return tuple(results)
