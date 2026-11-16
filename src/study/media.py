"""Dependency-light audio, MIDI, and piano-roll rendering for study notes."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from html import escape
from io import BytesIO
import math
import struct
import sys
import wave

from .models import MusicalMaterial, NoteEvent


def _notes(materials: Sequence[MusicalMaterial]) -> tuple[NoteEvent, ...]:
    return tuple(
        sorted(
            (note for material in materials for note in material.notes),
            key=lambda note: (note.onset_step, note.pitch, note.note_id),
        )
    )


def _variable_length_quantity(value: int) -> bytes:
    if value < 0:
        raise ValueError("MIDI delta time must be non-negative")
    buffer = value & 0x7F
    encoded = bytearray([buffer])
    while value >> 7:
        value >>= 7
        buffer = (value & 0x7F) | 0x80
        encoded.insert(0, buffer)
    return bytes(encoded)


def render_midi_bytes(
    materials: Sequence[MusicalMaterial],
    *,
    steps_per_beat: int = 4,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
    program: int = 0,
    end_step: int | None = None,
) -> bytes:
    """Render canonical materials as a format-0 Standard MIDI File."""

    if steps_per_beat <= 0 or bpm <= 0 or ticks_per_beat <= 0:
        raise ValueError("MIDI timing values must be positive")
    if ticks_per_beat % steps_per_beat != 0:
        raise ValueError("ticks_per_beat must divide evenly by steps_per_beat")
    if not 0 <= program <= 127:
        raise ValueError("program must be in the General MIDI range")

    ticks_per_step = ticks_per_beat // steps_per_beat
    tempo = round(60_000_000 / bpm)
    events: list[tuple[int, int, bytes]] = [
        (0, -2, b"\xFF\x51\x03" + tempo.to_bytes(3, byteorder="big")),
        (0, -1, bytes([0xC0, program])),
    ]
    for note in _notes(materials):
        start_tick = note.onset_step * ticks_per_step
        end_tick = (note.onset_step + note.duration_steps) * ticks_per_step
        events.append((start_tick, 1, bytes([0x90, note.pitch, note.velocity])))
        events.append((end_tick, 0, bytes([0x80, note.pitch, 0])))

    track = bytearray()
    previous_tick = 0
    for tick, _, payload in sorted(events, key=lambda event: (event[0], event[1])):
        track.extend(_variable_length_quantity(tick - previous_tick))
        track.extend(payload)
        previous_tick = tick
    if end_step is not None and end_step < 0:
        raise ValueError("end_step must be non-negative")
    # Encode trailing silence explicitly without inserting audible dummy notes.
    end_tick = max(previous_tick, (end_step or 0) * ticks_per_step)
    track.extend(_variable_length_quantity(end_tick - previous_tick) + b"\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    return header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)


def render_multitrack_midi_bytes(
    tracks: Sequence[tuple[str, Sequence[MusicalMaterial]]],
    *,
    steps_per_beat: int = 4,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
    program: int = 0,
) -> bytes:
    """Render named musical layers as separate tracks in a format-1 MIDI file."""

    if not tracks:
        raise ValueError("At least one MIDI track is required")
    if steps_per_beat <= 0 or bpm <= 0 or ticks_per_beat <= 0:
        raise ValueError("MIDI timing values must be positive")
    if ticks_per_beat % steps_per_beat != 0:
        raise ValueError("ticks_per_beat must divide evenly by steps_per_beat")
    if not 0 <= program <= 127:
        raise ValueError("program must be in the General MIDI range")

    ticks_per_step = ticks_per_beat // steps_per_beat
    tempo = round(60_000_000 / bpm)
    chunks: list[bytes] = []
    for track_index, (name, materials) in enumerate(tracks):
        channel = track_index if track_index < 9 else track_index + 1
        if channel > 15:
            raise ValueError("MIDI supports at most 15 non-percussion channels here")
        encoded_name = name.encode("utf-8")
        events: list[tuple[int, int, bytes]] = [
            (
                0,
                -3,
                b"\xFF\x03" + _variable_length_quantity(len(encoded_name)) + encoded_name,
            ),
            (0, -1, bytes([0xC0 | channel, program])),
        ]
        if track_index == 0:
            events.append(
                (0, -2, b"\xFF\x51\x03" + tempo.to_bytes(3, byteorder="big"))
            )
        for note in _notes(materials):
            start_tick = note.onset_step * ticks_per_step
            end_tick = (note.onset_step + note.duration_steps) * ticks_per_step
            events.append(
                (start_tick, 1, bytes([0x90 | channel, note.pitch, note.velocity]))
            )
            events.append((end_tick, 0, bytes([0x80 | channel, note.pitch, 0])))

        track = bytearray()
        previous_tick = 0
        for tick, _, payload in sorted(events, key=lambda event: (event[0], event[1])):
            track.extend(_variable_length_quantity(tick - previous_tick))
            track.extend(payload)
            previous_tick = tick
        track.extend(b"\x00\xFF\x2F\x00")
        chunks.append(b"MTrk" + struct.pack(">I", len(track)) + bytes(track))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ticks_per_beat)
    return header + b"".join(chunks)


def render_wav_bytes(
    materials: Sequence[MusicalMaterial],
    *,
    steps_per_beat: int = 4,
    bpm: float = 120.0,
    sample_rate: int = 22_050,
) -> bytes:
    """Synthesize a small piano-like preview without a SoundFont dependency."""

    if steps_per_beat <= 0 or bpm <= 0 or sample_rate <= 0:
        raise ValueError("Audio timing values must be positive")
    notes = _notes(materials)
    end_step = max((note.onset_step + note.duration_steps for note in notes), default=1)
    seconds_per_step = 60.0 / bpm / steps_per_beat
    total_seconds = end_step * seconds_per_step + 0.25
    audio = array("d", [0.0]) * math.ceil(total_seconds * sample_rate)

    for note in notes:
        start = round(note.onset_step * seconds_per_step * sample_rate)
        duration_seconds = max(0.04, note.duration_steps * seconds_per_step)
        sample_count = max(1, round(duration_seconds * sample_rate))
        frequency = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
        attack_count = min(sample_count, max(1, round(0.01 * sample_rate)))
        release_count = min(sample_count, max(1, round(0.06 * sample_rate)))
        end = min(len(audio), start + sample_count)
        amplitude = (note.velocity / 127.0) * 0.22
        for sample_index in range(end - start):
            time_value = sample_index / sample_rate
            tone = (
                math.sin(2 * math.pi * frequency * time_value)
                + 0.28 * math.sin(2 * math.pi * frequency * 2 * time_value)
                + 0.10 * math.sin(2 * math.pi * frequency * 3 * time_value)
            )
            envelope = math.exp(-2.0 * time_value / duration_seconds)
            if sample_index < attack_count:
                envelope *= sample_index / attack_count
            samples_remaining = sample_count - sample_index
            if samples_remaining <= release_count:
                envelope *= max(0.0, samples_remaining / release_count)
            audio[start + sample_index] += tone * envelope * amplitude

    peak = max((abs(sample) for sample in audio), default=0.0)
    if peak > 0:
        gain = min(1.0, 0.92 / peak)
        for index in range(len(audio)):
            audio[index] *= gain
    pcm_array = array("h", (round(sample * 32767) for sample in audio))
    if sys.byteorder != "little":
        pcm_array.byteswap()
    pcm = pcm_array.tobytes()

    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return output.getvalue()


def piano_roll_svg(
    materials: Sequence[MusicalMaterial],
    *,
    steps_per_bar: int = 16,
    width: int = 920,
    height: int = 270,
    theme: str = "dark",
) -> str:
    """Return a responsive SVG piano roll with seed and AI notes distinguished."""

    if steps_per_bar <= 0 or width <= 0 or height <= 0:
        raise ValueError("Piano-roll dimensions must be positive")
    if theme not in {"dark", "research_lab"}:
        raise ValueError("Unsupported piano-roll theme")
    notes = _notes(materials)
    end_bar = max(
        (material.start_bar + material.bar_count for material in materials),
        default=1,
    )
    total_steps = max(1, end_bar * steps_per_bar)
    min_pitch = max(0, min((note.pitch for note in notes), default=60) - 2)
    max_pitch = min(127, max((note.pitch for note in notes), default=72) + 2)
    pitch_rows = max(1, max_pitch - min_pitch + 1)
    left = 42
    top = 24
    plot_width = width - left - 12
    plot_height = height - top - 28

    if theme == "research_lab":
        palette = {
            "ground": "#F2EBDD",
            "grid": "#D8D0BF",
            "octave": "#B8AE9A",
            "bar": "#6A766E",
            "label": "#33433D",
            "seed": "#527568",
            "continuation": "#D85B3F",
        }
        radius = 3
    else:
        palette = {
            "ground": "#0f172a",
            "grid": "#1e293b",
            "octave": "#334155",
            "bar": "#64748b",
            "label": "#94a3b8",
            "seed": "#60a5fa",
            "continuation": "#fb923c",
        }
        radius = 12

    has_seed = any(note.origin.startswith("participant") for note in notes)
    has_continuation = any(not note.origin.startswith("participant") for note in notes)
    legend: list[str] = []
    legend_x = 14
    if has_seed:
        legend.extend(
            [
                f'<circle cx="{legend_x + 4}" cy="12" r="4" fill="{palette["seed"]}"/>',
                f'<text x="{legend_x + 14}" y="16" fill="{palette["label"]}" font-size="11">Seed</text>',
            ]
        )
        legend_x += 58
    if has_continuation:
        legend.extend(
            [
                f'<circle cx="{legend_x + 4}" cy="12" r="4" fill="{palette["continuation"]}"/>',
                f'<text x="{legend_x + 14}" y="16" fill="{palette["label"]}" font-size="11">Continuation</text>',
            ]
        )

    parts = [
        '<div style="width:100%;overflow-x:auto">',
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" '
            f'style="min-width:680px;background:{palette["ground"]};border-radius:{radius}px" '
            'role="img" aria-label="Piano roll">'
        ),
        f'<rect width="100%" height="100%" fill="{palette["ground"]}" rx="{radius}"/>',
        *legend,
    ]

    for pitch in range(min_pitch, max_pitch + 1):
        y = top + (max_pitch - pitch) / pitch_rows * plot_height
        color = palette["octave"] if pitch % 12 == 0 else palette["grid"]
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" stroke="{color}" stroke-width="1"/>'
        )
        if pitch % 12 == 0:
            parts.append(
                f'<text x="8" y="{y + 4:.2f}" fill="{palette["label"]}" font-size="10">C{pitch // 12 - 1}</text>'
            )

    for bar in range(end_bar + 1):
        x = left + bar * steps_per_bar / total_steps * plot_width
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" '
            f'stroke="{palette["bar"]}" stroke-width="1"/>'
        )
        if bar < end_bar:
            parts.append(
                f'<text x="{x + 4:.2f}" y="{height - 8}" fill="{palette["label"]}" font-size="10">{bar + 1}</text>'
            )

    row_height = plot_height / pitch_rows
    for note in notes:
        x = left + note.onset_step / total_steps * plot_width
        y = top + (max_pitch - note.pitch) / pitch_rows * plot_height
        note_width = max(3.0, note.duration_steps / total_steps * plot_width)
        color = palette["seed"] if note.origin.startswith("participant") else palette["continuation"]
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{note_width:.2f}" '
            f'height="{max(3.0, row_height * 0.78):.2f}" rx="2" fill="{color}">'
            f'<title>{escape(note.note_id)} · MIDI {note.pitch}</title></rect>'
        )

    parts.extend(["</svg>", "</div>"])
    return "".join(parts)
