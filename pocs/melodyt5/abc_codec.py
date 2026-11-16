"""Small bridge between the project's NoteEvents and MelodyT5's ABC text."""

from __future__ import annotations

from fractions import Fraction

from src.study.models import MusicalMaterial, NoteEvent
from src.study.monophony import make_monophonic


STEPS_PER_BAR = 16
_ABC_PITCH_CLASSES = ("C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B")
_SHARP_SPELLINGS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_SPELLINGS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_NATURAL_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def material_to_abc_prefix(material: MusicalMaterial, *, key: str) -> str:
    """Encode a complete 4/4 monophonic seed as a MelodyT5 decoder prefix."""
    melody = make_monophonic(material)
    total_steps = melody.bar_count * STEPS_PER_BAR
    local_notes = sorted(
        (
            NoteEvent(
                note_id=note.note_id,
                onset_step=note.onset_step - melody.start_bar * STEPS_PER_BAR,
                duration_steps=note.duration_steps,
                pitch=note.pitch,
                velocity=note.velocity,
                origin=note.origin,
            )
            for note in melody.notes
        ),
        key=lambda note: note.onset_step,
    )
    if any(note.onset_step < 0 or note.onset_step >= total_steps for note in local_notes):
        raise ValueError("Seed notes must fall inside the material's bar region")

    spellings, signature_accidentals = _key_spelling_context(key)
    bars: list[str] = []
    for bar_index in range(melody.bar_count):
        bar_start = bar_index * STEPS_PER_BAR
        bar_end = bar_start + STEPS_PER_BAR
        cursor = bar_start
        tokens: list[str] = []
        accidental_state: dict[tuple[str, int], int] = {}
        while cursor < bar_end:
            sounding = next(
                (
                    note
                    for note in local_notes
                    if note.onset_step <= cursor < note.onset_step + note.duration_steps
                ),
                None,
            )
            if sounding is not None:
                segment_end = min(
                    bar_end,
                    sounding.onset_step + sounding.duration_steps,
                )
                duration = segment_end - cursor
                pitch_token = _midi_pitch_to_key_aware_abc(
                    sounding.pitch,
                    spellings=spellings,
                    signature_accidentals=signature_accidentals,
                    accidental_state=accidental_state,
                )
                token = f"{pitch_token}{_abc_duration(duration)}"
                if segment_end < sounding.onset_step + sounding.duration_steps:
                    token += "-"
                tokens.append(token)
                cursor = segment_end
                continue

            next_onset = min(
                (
                    note.onset_step
                    for note in local_notes
                    if cursor < note.onset_step < bar_end
                ),
                default=bar_end,
            )
            tokens.append(f"z{_abc_duration(next_onset - cursor)}")
            cursor = next_onset
        bars.append(" ".join(tokens))

    abc_key = key_to_abc(key)
    body = " | ".join(bars)
    return f"L:1/16\nM:4/4\nK:{abc_key}\n| {body} |\n"


def build_generation_prompt(material: MusicalMaterial, *, key: str) -> str:
    """Build the official output-prefix form used for zero-shot continuation."""
    return (
        "%%input\n"
        "%%generation\n"
        "%%output\n"
        f"{material_to_abc_prefix(material, key=key)}"
    )


def build_harmonization_prompt(material: MusicalMaterial, *, key: str) -> str:
    """Build the official MelodyT5 melody-to-harmony task prompt."""
    return (
        "%%input\n"
        "%%harmonization\n"
        f"{material_to_abc_prefix(material, key=key)}"
    )


def abc_to_material(
    abc_text: str,
    *,
    material_id: str,
    bar_count: int,
    origin: str = "ai:melodyt5",
) -> MusicalMaterial:
    """Parse MelodyT5 ABC output and quantize it to the project's 16-step grid."""
    try:
        from music21 import chord, converter, note as music21_note
    except ImportError as exc:
        raise RuntimeError("music21 is required to parse MelodyT5 output") from exc

    try:
        score = converter.parseData(abc_text, format="abc")
    except Exception as exc:
        raise ValueError(f"MelodyT5 returned ABC that could not be parsed: {exc}") from exc

    total_steps = bar_count * STEPS_PER_BAR
    events: list[NoteEvent] = []
    for element in score.recurse().notes:
        if isinstance(element, music21_note.Note):
            pitches = (element.pitch.midi,)
        elif isinstance(element, chord.Chord):
            pitches = tuple(pitch.midi for pitch in element.pitches)
        else:
            continue
        onset = round(float(element.getOffsetInHierarchy(score)) * 4)
        duration = max(1, round(float(element.duration.quarterLength) * 4))
        if onset >= total_steps:
            continue
        for pitch in pitches:
            events.append(
                NoteEvent(
                    note_id=f"{material_id}:{len(events)}",
                    onset_step=onset,
                    duration_steps=min(duration, total_steps - onset),
                    pitch=int(pitch),
                    velocity=82,
                    origin=origin,
                )
            )
    if not events:
        raise ValueError("MelodyT5 output did not contain any parseable notes")
    return make_monophonic(
        MusicalMaterial(
            material_id=material_id,
            start_bar=0,
            bar_count=bar_count,
            notes=tuple(events),
        )
    )


def midi_pitch_to_abc(pitch: int) -> str:
    if not 0 <= pitch <= 127:
        raise ValueError("pitch must be a MIDI value")
    name = _ABC_PITCH_CLASSES[pitch % 12]
    octave = pitch // 12 - 1
    if octave >= 5:
        name = name.lower() + "'" * (octave - 5)
    elif octave < 4:
        name = name + "," * (4 - octave)
    return name


def _key_spelling_context(key: str) -> tuple[dict[int, str], dict[str, int]]:
    """Return pitch-class spellings and ABC key-signature accidentals."""

    try:
        from music21 import key as music21_key
    except ImportError as exc:
        raise RuntimeError("music21 is required to encode key-aware ABC") from exc

    try:
        root, mode = key.split()
        tonal_key = music21_key.Key(root, mode)
    except Exception as exc:
        raise ValueError(f"Unsupported key: {key}") from exc

    scale_spellings = {
        pitch.pitchClass: pitch.name.replace("-", "b")
        for pitch in tonal_key.getPitches()[:-1]
    }
    fallback = _FLAT_SPELLINGS if tonal_key.sharps < 0 else _SHARP_SPELLINGS
    spellings = {
        pitch_class: scale_spellings.get(pitch_class, fallback[pitch_class])
        for pitch_class in range(12)
    }
    signature_accidentals = {letter: 0 for letter in _NATURAL_PITCH_CLASSES}
    for altered in music21_key.KeySignature(tonal_key.sharps).alteredPitches:
        signature_accidentals[altered.step] = int(altered.accidental.alter)
    return spellings, signature_accidentals


def _midi_pitch_to_key_aware_abc(
    pitch: int,
    *,
    spellings: dict[int, str],
    signature_accidentals: dict[str, int],
    accidental_state: dict[tuple[str, int], int],
) -> str:
    """Spell a MIDI pitch correctly under an ABC key signature.

    ABC accidentals persist within a bar, so this also emits a natural sign when
    a later note needs to cancel an earlier chromatic alteration.
    """

    if not 0 <= pitch <= 127:
        raise ValueError("pitch must be a MIDI value")
    spelling = spellings[pitch % 12]
    letter = spelling[0]
    accidental_text = spelling[1:]
    target_accidental = accidental_text.count("#") - accidental_text.count("b")
    natural_pc = _NATURAL_PITCH_CLASSES[letter]
    octave = (pitch - natural_pc - target_accidental) // 12 - 1
    state_key = (letter, octave)
    current_accidental = accidental_state.get(
        state_key,
        signature_accidentals.get(letter, 0),
    )
    if target_accidental == current_accidental:
        prefix = ""
    elif target_accidental == 0:
        prefix = "="
    elif target_accidental > 0:
        prefix = "^" * target_accidental
    else:
        prefix = "_" * abs(target_accidental)
    accidental_state[state_key] = target_accidental

    if octave >= 5:
        note_name = letter.lower() + "'" * (octave - 5)
    elif octave < 4:
        note_name = letter + "," * (4 - octave)
    else:
        note_name = letter
    return prefix + note_name


def key_to_abc(key: str) -> str:
    try:
        root, mode = key.split()
    except ValueError as exc:
        raise ValueError(f"Unsupported key: {key}") from exc
    if mode not in {"major", "minor"}:
        raise ValueError(f"Unsupported key: {key}")
    return root if mode == "major" else f"{root}m"


def _abc_duration(steps: int) -> str:
    if steps <= 0:
        raise ValueError("ABC duration must be positive")
    duration = Fraction(steps, 1)
    return "" if duration == 1 else str(duration.numerator)
