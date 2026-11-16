"""Small, deterministic melody-to-chord baseline with inspectable scoring."""

from __future__ import annotations

from dataclasses import dataclass, replace
from html import escape

from src.study.models import MusicalMaterial, NoteEvent


ROOT_PCS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}
SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
MAJOR_QUALITIES = ("", "m", "m", "", "", "m", "dim")
MINOR_QUALITIES = ("m", "dim", "", "m", "", "", "")
TRANSITIONS = {
    0: {0: .45, 1: .78, 3: .86, 4: .92, 5: .82},
    1: {4: 1.0, 6: .78},
    2: {5: .94, 3: .72},
    3: {0: .88, 1: .70, 4: .94},
    4: {0: 1.0, 5: .76},
    5: {1: .86, 3: .92, 4: .82},
    6: {0: 1.0, 2: .74},
}

OPEN_WEIGHTS = {"melody_fit": .65, "progression_flow": .29, "simplicity": .06}
CLOSING_WEIGHTS = {
    "melody_fit": .55,
    "progression_flow": .25,
    "cadence": .15,
    "simplicity": .05,
}
HARMONY_COLORS = ("FAMILIAR", "COLORFUL", "ADVENTUROUS")


@dataclass(frozen=True)
class ChordOption:
    symbol: str
    degree: int
    pitch_classes: tuple[int, ...]
    bass_pc: int | None = None


@dataclass(frozen=True)
class ChordEvent:
    start_step: int
    duration_steps: int
    symbol: str
    degree: int
    pitch_classes: tuple[int, ...]
    midi_pitches: tuple[int, ...]


@dataclass(frozen=True)
class HarmonyCandidate:
    candidate_id: str
    chords: tuple[ChordEvent, ...]
    overall: float
    components: dict[str, float]
    weights: dict[str, float]
    harmony_color: str
    closing: bool
    source: str = "rule-based"

    def material(self, *, bar_count: int) -> MusicalMaterial:
        notes = tuple(
            NoteEvent(
                note_id=f"{self.candidate_id}-chord-{chord_index}-{voice_index}",
                onset_step=chord.start_step,
                duration_steps=chord.duration_steps,
                pitch=pitch,
                velocity=50,
                origin=f"{self.source}-harmony",
            )
            for chord_index, chord in enumerate(self.chords)
            for voice_index, pitch in enumerate(chord.midi_pitches)
        )
        return MusicalMaterial(
            material_id=f"{self.candidate_id}-material",
            start_bar=0,
            bar_count=bar_count,
            notes=notes,
        )


def chord_editor_options(
    key: str,
    harmony_color: str,
    *,
    extra_symbols: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Return the active harmony palette in a browser-friendly form."""

    options = list(_chord_palette(key, harmony_color.upper()))
    known = {option.symbol for option in options}
    for symbol in extra_symbols:
        if symbol not in known:
            options.append(chord_option_from_symbol(symbol, key=key))
            known.add(symbol)
    return [
        {
            "symbol": option.symbol,
            "degree": option.degree,
            "pitch_classes": list(option.pitch_classes),
            "midi_pitches": list(_voicing(option.pitch_classes, None, option.bass_pc)),
        }
        for option in options
    ]


def replace_harmony_chords(
    candidate: HarmonyCandidate,
    symbols: list[str],
    *,
    key: str,
) -> HarmonyCandidate:
    """Replace chord symbols while rebuilding smooth, playable voicings."""

    if len(symbols) != len(candidate.chords):
        raise ValueError("Edited progression must keep the same number of chord slots")
    palette = {
        option.symbol: option
        for option in _chord_palette(key, candidate.harmony_color)
    }
    previous_voicing: tuple[int, ...] | None = None
    edited: list[ChordEvent] = []
    for event, symbol in zip(candidate.chords, symbols):
        option = palette.get(symbol) or chord_option_from_symbol(symbol, key=key)
        voicing = _voicing(option.pitch_classes, previous_voicing, option.bass_pc)
        edited.append(
            replace(
                event,
                symbol=option.symbol,
                degree=option.degree,
                pitch_classes=option.pitch_classes,
                midi_pitches=voicing,
            )
        )
        previous_voicing = voicing
    return replace(
        candidate,
        candidate_id=f"{candidate.candidate_id}-edited",
        chords=tuple(edited),
    )


def chord_option_from_symbol(symbol: str, *, key: str) -> ChordOption:
    """Parse an ABC chord symbol, including sevenths and slash inversions."""

    try:
        from music21 import harmony

        parsed = harmony.ChordSymbol(symbol)
        root_pc = int(parsed.root().pitchClass)
        bass_pc = int(parsed.bass().pitchClass)
        parsed_pcs = tuple(dict.fromkeys(int(pitch.pitchClass) for pitch in parsed.pitches))
        pitch_classes = tuple(sorted(parsed_pcs, key=lambda pc: (pc - root_pc) % 12))
    except Exception as exc:
        raise ValueError(f"MelodyT5 returned an unsupported chord symbol: {symbol!r}") from exc
    if len(pitch_classes) < 2:
        raise ValueError(f"MelodyT5 returned an incomplete chord symbol: {symbol!r}")
    key_root, mode, _ = _key_parts(key)
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    try:
        degree = tuple((key_root + interval) % 12 for interval in scale).index(root_pc)
    except ValueError:
        degree = -1
    return ChordOption(symbol, degree, pitch_classes, bass_pc)


def harmony_candidate_from_symbols(
    melody: MusicalMaterial,
    symbols: tuple[str, ...],
    *,
    key: str,
    chords_per_bar: int,
    candidate_id: str,
    harmony_color: str = "ADVENTUROUS",
    closing: bool = False,
    source: str = "melodyt5",
    locked_chords: tuple[ChordEvent, ...] = (),
) -> HarmonyCandidate:
    """Convert new chord symbols into a playable candidate after a locked prefix."""

    if chords_per_bar not in {1, 2}:
        raise ValueError("chords_per_bar must be 1 or 2")
    total_steps = melody.bar_count * 16
    locked_end = _validate_locked_prefix(locked_chords, total_steps=total_steps)
    slot_duration = 16 // chords_per_bar
    remaining_steps = total_steps - locked_end
    if remaining_steps % slot_duration:
        raise ValueError("Locked harmony must end on the selected harmonic-rhythm grid")
    expected = remaining_steps // slot_duration
    if len(symbols) != expected:
        raise ValueError(f"Expected {expected} chord symbols for this melody")
    previous_voicing = locked_chords[-1].midi_pitches if locked_chords else None
    events: list[ChordEvent] = list(locked_chords)
    for slot, symbol in enumerate(symbols):
        option = chord_option_from_symbol(symbol, key=key)
        voicing = _voicing(option.pitch_classes, previous_voicing, option.bass_pc)
        events.append(
            ChordEvent(
                start_step=locked_end + slot * slot_duration,
                duration_steps=slot_duration,
                symbol=option.symbol,
                degree=option.degree,
                pitch_classes=option.pitch_classes,
                midi_pitches=voicing,
            )
        )
        previous_voicing = voicing
    candidate = HarmonyCandidate(
        candidate_id=candidate_id,
        chords=tuple(events),
        overall=0.0,
        components={},
        weights={},
        harmony_color=harmony_color,
        closing=closing,
        source=source,
    )
    return rescore_harmony_candidate(melody, candidate)


def rescore_harmony_candidate(
    melody: MusicalMaterial,
    candidate: HarmonyCandidate,
) -> HarmonyCandidate:
    """Refresh harmony-fit scores without changing the chosen chord symbols."""

    if not candidate.chords:
        return candidate
    melody_fit = sum(
        _slot_fit(
            melody,
            chord.start_step,
            chord.duration_steps,
            chord.pitch_classes,
        )
        for chord in candidate.chords
    ) / len(candidate.chords)
    degrees = tuple(chord.degree for chord in candidate.chords)
    flow = (
        sum(TRANSITIONS.get(a, {}).get(b, .34) for a, b in zip(degrees, degrees[1:]))
        / max(1, len(degrees) - 1)
    )
    symbols = tuple(chord.symbol for chord in candidate.chords)
    simplicity = 1.0 - max(0, len(set(symbols)) - 3) / max(1, len(symbols))
    components = {
        "melody_fit": melody_fit,
        "progression_flow": flow,
        "simplicity": max(0.0, simplicity),
    }
    weights = dict(CLOSING_WEIGHTS if candidate.closing else OPEN_WEIGHTS)
    if candidate.closing:
        components["cadence"] = (
            1.0 if degrees[-1] == 0 else .78 if degrees[-1] == 4 else .48
        )
    overall = sum(components[name] * weight for name, weight in weights.items())
    return replace(
        candidate,
        overall=max(0.0, min(1.0, overall)),
        components=components,
        weights=weights,
    )


def _key_parts(key: str) -> tuple[int, str, bool]:
    try:
        root, mode = key.split()
        return ROOT_PCS[root], mode, root in {"F", "Bb", "Eb", "Ab", "Db", "Gb"}
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Unsupported key: {key}") from exc


def _chord_palette(key: str, harmony_color: str) -> tuple[ChordOption, ...]:
    root_pc, mode, prefer_flats = _key_parts(key)
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    qualities = MAJOR_QUALITIES if mode == "major" else MINOR_QUALITIES
    names = FLAT_NAMES if prefer_flats else SHARP_NAMES
    options: list[ChordOption] = []
    for degree in range(7):
        pcs = tuple((root_pc + scale[index % 7] + 12 * (index // 7)) % 12 for index in (degree, degree + 2, degree + 4))
        if mode == "minor" and degree == 4:
            pcs = (pcs[0], (pcs[0] + 4) % 12, (pcs[0] + 7) % 12)
        options.append(ChordOption(f"{names[pcs[0]]}{qualities[degree]}", degree, pcs))

    if harmony_color in {"COLORFUL", "ADVENTUROUS"}:
        seventh_qualities = (
            ("maj7", "m7", "m7", "maj7", "7", "m7", "m7b5")
            if mode == "major"
            else ("m7", "m7b5", "maj7", "m7", "7", "maj7", "7")
        )
        for degree in range(7):
            pcs = tuple(
                (root_pc + scale[index % 7] + 12 * (index // 7)) % 12
                for index in (degree, degree + 2, degree + 4, degree + 6)
            )
            if mode == "minor" and degree == 4:
                pcs = (pcs[0], (pcs[0] + 4) % 12, (pcs[0] + 7) % 12, (pcs[0] + 10) % 12)
            options.append(ChordOption(f"{names[pcs[0]]}{seventh_qualities[degree]}", degree, pcs))

    if harmony_color == "ADVENTUROUS":
        flat_names = FLAT_NAMES
        if mode == "major":
            borrowed_iv = (root_pc + 5) % 12
            flat_six = (root_pc + 8) % 12
            flat_seven = (root_pc + 10) % 12
            options.extend(
                (
                    ChordOption(f"{names[borrowed_iv]}m", 3, (borrowed_iv, (borrowed_iv + 3) % 12, (borrowed_iv + 7) % 12)),
                    ChordOption(flat_names[flat_six], 5, (flat_six, (flat_six + 4) % 12, (flat_six + 7) % 12)),
                    ChordOption(flat_names[flat_seven], 6, (flat_seven, (flat_seven + 4) % 12, (flat_seven + 7) % 12)),
                )
            )
        else:
            borrowed_four = (root_pc + 5) % 12
            flat_two = (root_pc + 1) % 12
            options.extend(
                (
                    ChordOption(names[borrowed_four], 3, (borrowed_four, (borrowed_four + 4) % 12, (borrowed_four + 7) % 12)),
                    ChordOption(flat_names[flat_two], 1, (flat_two, (flat_two + 4) % 12, (flat_two + 7) % 12)),
                )
            )
        secondary = (root_pc + 2) % 12
        options.append(
            ChordOption(
                f"{names[secondary]}7",
                1,
                (secondary, (secondary + 4) % 12, (secondary + 7) % 12, (secondary + 10) % 12),
            )
        )
    return tuple(options)


def _slot_fit(seed: MusicalMaterial, start: int, duration: int, pcs: tuple[int, ...]) -> float:
    total = 0.0
    fit = 0.0
    end = start + duration
    notes = tuple(sorted(seed.notes, key=lambda note: (note.onset_step, note.pitch)))
    for index, note in enumerate(notes):
        overlap = max(0, min(end, note.onset_step + note.duration_steps) - max(start, note.onset_step))
        if not overlap:
            continue
        importance = 1.25 if note.duration_steps >= 4 or note.onset_step % 4 == 0 else 1.0
        weighted_overlap = overlap * importance
        total += weighted_overlap
        interval = (note.pitch % 12 - pcs[0]) % 12
        if note.pitch % 12 in pcs:
            fit += weighted_overlap
        elif _is_passing_or_neighbor(notes, index, pcs):
            fit += weighted_overlap * .90
        elif interval in {2, 5, 9}:
            fit += weighted_overlap * .40
        else:
            fit += weighted_overlap * .05
    return fit / total if total else .55


def _is_passing_or_neighbor(
    notes: tuple[NoteEvent, ...],
    index: int,
    pcs: tuple[int, ...],
) -> bool:
    note = notes[index]
    if index == 0 or index == len(notes) - 1:
        return False
    if note.duration_steps > 2 or note.onset_step % 4 == 0:
        return False
    previous = notes[index - 1]
    following = notes[index + 1]
    if previous.pitch % 12 not in pcs or following.pitch % 12 not in pcs:
        return False
    into_note = note.pitch - previous.pitch
    out_of_note = following.pitch - note.pitch
    stepwise = 0 < abs(into_note) <= 2 and 0 < abs(out_of_note) <= 2
    passing = into_note * out_of_note > 0
    neighboring = previous.pitch == following.pitch
    return stepwise and (passing or neighboring)


def _voicing(
    pcs: tuple[int, ...],
    previous: tuple[int, ...] | None,
    bass_pc: int | None = None,
) -> tuple[int, ...]:
    if bass_pc is not None and bass_pc in pcs and bass_pc != pcs[0]:
        bass = 48 + bass_pc
        while bass > 55:
            bass -= 12
        ordered_pcs = sorted(set(pcs), key=lambda pc: (pc - bass_pc) % 12)
        return tuple(bass + (pc - bass_pc) % 12 for pc in ordered_pcs)
    options: list[tuple[int, ...]] = []
    for inversion in range(len(pcs)):
        ordered = list(pcs[inversion:] + pcs[:inversion])
        pitches: list[int] = []
        for pc in ordered:
            pitch = 48 + pc
            while pitches and pitch <= pitches[-1]:
                pitch += 12
            while pitch > 64:
                pitch -= 12
            pitches.append(pitch)
        pitches.sort()
        options.append(tuple(pitches))
    if previous is None:
        return min(options, key=lambda option: (max(option), sum(option)))
    return min(
        options,
        key=lambda option: (
            sum(abs(a - b) for a, b in zip(option, previous))
            + abs(len(option) - len(previous)) * 5
        ),
    )


def harmonize_melody(
    seed: MusicalMaterial,
    *,
    key: str,
    chords_per_bar: int = 2,
    candidate_count: int = 3,
    harmony_color: str = "FAMILIAR",
    closing: bool = False,
    locked_chords: tuple[ChordEvent, ...] = (),
) -> tuple[HarmonyCandidate, ...]:
    """Beam-search progressions, optionally preserving an existing chord prefix."""

    if chords_per_bar not in {1, 2}:
        raise ValueError("chords_per_bar must be 1 or 2")
    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    harmony_color = harmony_color.upper()
    if harmony_color not in HARMONY_COLORS:
        raise ValueError(f"harmony_color must be one of {HARMONY_COLORS}")
    palette_options = list(_chord_palette(key, harmony_color))
    known_symbols = {option.symbol for option in palette_options}
    for chord in locked_chords:
        if chord.symbol not in known_symbols:
            palette_options.append(chord_option_from_symbol(chord.symbol, key=key))
            known_symbols.add(chord.symbol)
    palette = tuple(palette_options)
    total_steps = seed.bar_count * 16
    locked_end = _validate_locked_prefix(locked_chords, total_steps=total_steps)
    slot_duration = 16 // chords_per_bar
    if (total_steps - locked_end) % slot_duration:
        raise ValueError("Locked harmony must end on the selected harmonic-rhythm grid")
    slot_specs = [
        (chord.start_step, chord.duration_steps) for chord in locked_chords
    ] + [
        (start_step, slot_duration)
        for start_step in range(locked_end, total_steps, slot_duration)
    ]
    slot_count = len(slot_specs)
    palette_by_symbol = {option.symbol: index for index, option in enumerate(palette)}
    locked_indices = [palette_by_symbol[chord.symbol] for chord in locked_chords]
    fits = [
        [
            _slot_fit(seed, start_step, duration_steps, option.pitch_classes)
            for option in palette
        ]
        for start_step, duration_steps in slot_specs
    ]

    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for slot in range(slot_count):
        expanded: list[tuple[float, tuple[int, ...]]] = []
        for score, sequence in beam:
            option_indices = (
                (locked_indices[slot],)
                if slot < len(locked_indices)
                else range(len(palette))
            )
            for option_index in option_indices:
                option = palette[option_index]
                local = fits[slot][option_index] * .68
                if not sequence:
                    local += (.18 if option.degree == 0 else .11 if option.degree == 5 else 0.0)
                else:
                    previous_degree = palette[sequence[-1]].degree
                    local += TRANSITIONS.get(previous_degree, {}).get(option.degree, .34) * .27
                    local += .05 if option_index != sequence[-1] else 0.0
                expanded.append((score + local, sequence + (option_index,)))
        beam = sorted(expanded, key=lambda item: (-item[0], item[1]))[:80]

    ranked: list[HarmonyCandidate] = []
    seen: set[tuple[int, ...]] = set()
    for _, sequence in beam:
        if sequence in seen:
            continue
        seen.add(sequence)
        melody_fit = sum(fits[index][option] for index, option in enumerate(sequence)) / slot_count
        degrees = tuple(palette[option].degree for option in sequence)
        flow = (
            sum(TRANSITIONS.get(a, {}).get(b, .34) for a, b in zip(degrees, degrees[1:]))
            / max(1, slot_count - 1)
        )
        simplicity = 1.0 - max(0, len(set(sequence)) - 3) / max(1, slot_count)
        components = {
            "melody_fit": melody_fit,
            "progression_flow": flow,
            "simplicity": max(0.0, simplicity),
        }
        weights = dict(CLOSING_WEIGHTS if closing else OPEN_WEIGHTS)
        if closing:
            components["cadence"] = 1.0 if degrees[-1] == 0 else .78 if degrees[-1] == 4 else .48
        overall = sum(components[name] * weight for name, weight in weights.items())
        previous_voicing = None
        chord_events: list[ChordEvent] = []
        for slot, option_index in enumerate(sequence):
            if slot < len(locked_chords):
                locked = locked_chords[slot]
                chord_events.append(locked)
                previous_voicing = locked.midi_pitches
                continue
            option = palette[option_index]
            voicing = _voicing(option.pitch_classes, previous_voicing)
            start_step, duration_steps = slot_specs[slot]
            chord_events.append(
                ChordEvent(
                    start_step,
                    duration_steps,
                    option.symbol,
                    option.degree,
                    option.pitch_classes,
                    voicing,
                )
            )
            previous_voicing = voicing
        ranked.append(
            HarmonyCandidate(
                candidate_id="unranked-harmony",
                chords=tuple(chord_events),
                overall=max(0.0, min(1.0, overall)),
                components=components,
                weights=weights,
                harmony_color=harmony_color,
                closing=closing,
                source="rule-based",
            )
        )
    ordered = sorted(ranked, key=lambda candidate: -candidate.overall)[:candidate_count]
    return tuple(
        HarmonyCandidate(
            candidate_id=f"harmony-{index + 1}",
            chords=candidate.chords,
            overall=candidate.overall,
            components=candidate.components,
            weights=candidate.weights,
            harmony_color=candidate.harmony_color,
            closing=candidate.closing,
            source=candidate.source,
        )
        for index, candidate in enumerate(ordered)
    )


def _validate_locked_prefix(
    locked_chords: tuple[ChordEvent, ...],
    *,
    total_steps: int,
) -> int:
    """Validate a contiguous, variable-rhythm chord prefix and return its end."""

    cursor = 0
    for chord in locked_chords:
        if chord.start_step != cursor or chord.duration_steps <= 0:
            raise ValueError("Locked harmony must be a contiguous prefix")
        cursor = chord.start_step + chord.duration_steps
    if cursor > total_steps:
        raise ValueError("Locked harmony cannot be longer than the melody")
    return cursor


def chord_lane_svg(
    chords: tuple[ChordEvent, ...],
    *,
    total_steps: int = 32,
    width: int = 920,
    height: int = 74,
) -> str:
    """Render a Hookpad-inspired chord lane aligned with the piano-roll grid."""

    left, right, top = 42, 12, 10
    plot_width = width - left - right
    parts = [
        '<div class="chord-lane" style="width:100%;overflow-x:auto">',
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="min-width:680px" role="img" aria-label="Chord lane">',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="48" rx="3" fill="#E7DDCA" stroke="#A99F8D"/>',
    ]
    for step in range(0, total_steps + 1, 16):
        x = left + step / total_steps * plot_width
        parts.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="58" stroke="#6A766E"/>')
    if chords:
        for chord in chords:
            x = left + chord.start_step / total_steps * plot_width
            chord_width = chord.duration_steps / total_steps * plot_width
            parts.append(
                f'<rect x="{x + 2:.2f}" y="{top + 3}" width="{max(4, chord_width - 4):.2f}" height="42" rx="3" fill="#527568"/>'
                f'<text x="{x + chord_width / 2:.2f}" y="{top + 30}" text-anchor="middle" fill="#FFF8ED" font-size="17" font-weight="700">{escape(chord.symbol)}</text>'
            )
    else:
        parts.append(f'<text x="{left + plot_width / 2:.2f}" y="{top + 30}" text-anchor="middle" fill="#617268" font-size="13">No chords generated yet</text>')
    parts.extend(["</svg>", "</div>"])
    return "".join(parts)
