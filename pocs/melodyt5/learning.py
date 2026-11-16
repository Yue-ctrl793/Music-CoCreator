"""Rule-grounded music-theory explanations for generated chord progressions."""

from __future__ import annotations

from dataclasses import dataclass
import re

from pocs.melodyt5.harmonizer import (
    ROOT_PCS,
    ChordEvent,
    HarmonyCandidate,
    _slot_fit,
)
from src.study.models import MusicalMaterial, NoteEvent


_NATURAL_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_LETTERS = ("C", "D", "E", "F", "G", "A", "B")
_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_ROMAN_NUMBERS = ("I", "II", "III", "IV", "V", "VI", "VII")
_CHORD_RE = re.compile(r"^([A-G](?:#|b)?)(.*)$")


@dataclass(frozen=True)
class ChordLesson:
    symbol: str
    roman_numeral: str
    chord_tones: tuple[str, ...]
    function_name: str
    function_explanation: str
    sound: str
    common_use: str
    harmony_source: str
    melody_fit_score: int
    melody_explanation: str
    movement_explanation: str
    voicing_explanation: str


@dataclass(frozen=True)
class ProgressionLesson:
    roman_progression: str
    harmonic_rhythm: str
    palette_explanation: str
    functional_arc: str
    cadence_explanation: str
    voice_leading_explanation: str


def _key_parts(key: str) -> tuple[int, str, bool]:
    root, mode = key.split()
    return ROOT_PCS[root], mode, root in {"F", "Bb", "Eb", "Ab", "Db", "Gb"}


def _symbol_parts(symbol: str) -> tuple[str, str]:
    match = _CHORD_RE.match(symbol)
    if not match:
        return symbol, ""
    return match.group(1), match.group(2)


def _quality(symbol: str) -> str:
    _, suffix = _symbol_parts(symbol)
    if suffix.startswith("maj7"):
        return "maj7"
    if suffix.startswith("m7b5"):
        return "m7b5"
    if suffix.startswith("m7"):
        return "m7"
    if suffix.startswith("dim"):
        return "dim"
    if suffix.startswith("m"):
        return "minor"
    if suffix.startswith("7"):
        return "dominant7"
    return "major"


def _spell_pitch_for_letter(pitch_class: int, letter: str) -> str:
    delta = (pitch_class - _NATURAL_PCS[letter]) % 12
    accidental = {0: "", 1: "#", 2: "##", 10: "bb", 11: "b"}.get(delta)
    return f"{letter}{accidental}" if accidental is not None else _SHARP_NAMES[pitch_class]


def chord_tone_names(chord: ChordEvent) -> tuple[str, ...]:
    """Spell chord tones from the chord root and tertian letter sequence."""

    root, _ = _symbol_parts(chord.symbol)
    root_letter = root[0]
    root_index = _LETTERS.index(root_letter)
    return tuple(
        _spell_pitch_for_letter(pitch_class, _LETTERS[(root_index + tone_index * 2) % 7])
        for tone_index, pitch_class in enumerate(chord.pitch_classes)
    )


def _roman_for_chord(chord: ChordEvent, key: str) -> tuple[str, str]:
    tonic_pc, mode, _ = _key_parts(key)
    root, _ = _symbol_parts(chord.symbol)
    root_pc = ROOT_PCS[root]
    offset = (root_pc - tonic_pc) % 12
    quality = _quality(chord.symbol)

    if quality == "dominant7" and offset == 2:
        return "V/V", "Secondary dominant"
    if mode == "major":
        chromatic = {
            (5, "minor"): ("iv", "Borrowed from the parallel minor"),
            (8, "major"): ("♭VI", "Borrowed from the parallel minor"),
            (10, "major"): ("♭VII", "Modal mixture / borrowed harmony"),
        }
        scale = (0, 2, 4, 5, 7, 9, 11)
    else:
        chromatic = {
            (5, "major"): ("IV", "Borrowed from the parallel major"),
            (1, "major"): ("♭II", "Neapolitan color"),
        }
        scale = (0, 2, 3, 5, 7, 8, 10)
    if (offset, quality) in chromatic:
        return chromatic[(offset, quality)]

    if offset not in scale:
        accidental = "♭" if offset in {1, 3, 6, 8, 10} else "♯"
        nearest = min(range(7), key=lambda index: abs(scale[index] - offset))
        return f"{accidental}{_ROMAN_NUMBERS[nearest]}", "Chromatic harmony"

    degree = scale.index(offset)
    numeral = _ROMAN_NUMBERS[degree]
    if quality in {"minor", "m7", "m7b5", "dim"}:
        numeral = numeral.lower()
    if quality == "dim":
        numeral += "°"
    elif quality == "m7b5":
        numeral += "ø7"
    elif quality == "maj7":
        numeral += "maj7"
    elif quality in {"m7", "dominant7"}:
        numeral += "7"
    source = "Diatonic seventh chord" if len(chord.pitch_classes) == 4 else "Diatonic triad"
    return numeral, source


def _function_for_chord(chord: ChordEvent, key: str, roman: str) -> tuple[str, str]:
    tonic_pc, mode, _ = _key_parts(key)
    root, _ = _symbol_parts(chord.symbol)
    offset = (ROOT_PCS[root] - tonic_pc) % 12
    if roman == "V/V":
        return "Applied dominant", "It briefly treats the dominant as a temporary goal, intensifying the approach to V."
    if roman == "♭II":
        return "Predominant color", "The Neapolitan color creates strong semitone tension and often prepares V."
    if roman in {"iv", "IV"} and "Borrowed" in _roman_for_chord(chord, key)[1]:
        return "Borrowed predominant", "It moves away from home while importing color from the parallel key."
    if roman in {"♭VI", "♭VII"}:
        return "Modal color", "It broadens the key without fully modulating and is common in pop, rock, and film harmony."

    tonic_offsets = {0, 4, 9} if mode == "major" else {0, 3, 8}
    predominant_offsets = {2, 5}
    dominant_offsets = {7, 11} if mode == "major" else {7, 11}
    if offset == 0:
        return "Tonic", "This is the harmonic home: stable, resolved, and useful for opening or closing a phrase."
    if offset in tonic_offsets:
        return "Tonic substitute", "It shares notes with the tonic and can prolong stability without repeating the home chord."
    if offset in predominant_offsets:
        return "Predominant", "It moves away from tonic and commonly prepares a dominant chord."
    if offset in dominant_offsets:
        return "Dominant", "It creates directional tension that tends to resolve toward the tonic."
    return "Color / connective", "Its main role here is color or smooth connection rather than a single fixed function."


def _sound_and_use(chord: ChordEvent, roman: str) -> tuple[str, str]:
    quality = _quality(chord.symbol)
    sounds = {
        "major": "Clear and grounded; its exact effect depends on whether it feels like home, departure, or arrival.",
        "minor": "Softer and darker than a major triad, often adding reflection or bittersweet contrast.",
        "dim": "Compressed and unstable, with a strong pull toward a more settled chord.",
        "maj7": "Warm and luminous, but less final than a plain major triad because of its major seventh.",
        "m7": "Mellow and spacious; smoother and less stark than a minor triad.",
        "dominant7": "Bright, restless tension created by the tritone inside the chord.",
        "m7b5": "Fragile and tense, often heard as a predominant sonority in minor-key harmony.",
    }
    special_uses = {
        "V/V": "Often placed immediately before V; listen for the temporary pull toward the dominant.",
        "iv": "A classic borrowed-chord sound in major keys, often producing a bittersweet iv–I motion.",
        "♭VI": "Often creates a cinematic or dramatic turn before V, ♭VII, or I.",
        "♭VII": "Common in rock and modal pop; it can move to IV or back to I without classical dominant tension.",
        "♭II": "Commonly approaches V as a dramatic predominant; in classical usage it often appears in first inversion.",
    }
    if roman.startswith("vii"):
        sound = "Tense and unstable; the leading tone and diminished fifth both create a strong pull toward the tonic."
        common_use = "Usually resolves to I or i and can substitute for V as a dominant-function chord."
        return sound, common_use
    if roman in special_uses:
        common_use = special_uses[roman]
    elif roman.startswith("V"):
        common_use = "Often drives toward I or i; ending on it instead creates a half-cadence feeling."
    elif roman.lower().startswith("ii") or roman.startswith("IV"):
        common_use = "Often prepares V as part of a predominant–dominant–tonic phrase."
    elif roman in {"I", "i", "Imaj7", "i7"}:
        common_use = "Useful as a point of arrival, though a seventh makes the arrival feel less final."
    else:
        common_use = "Useful as a contrasting or connecting chord; judge it by its surrounding chords and melody."
    return sounds[quality], common_use


def _note_name(pitch: int, prefer_flats: bool) -> str:
    names = _FLAT_NAMES if prefer_flats else _SHARP_NAMES
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


def _passing_or_neighbor(notes: tuple[NoteEvent, ...], index: int, chord: ChordEvent) -> str | None:
    note = notes[index]
    if index == 0 or index == len(notes) - 1 or note.duration_steps > 2 or note.onset_step % 4 == 0:
        return None
    previous, following = notes[index - 1], notes[index + 1]
    if previous.pitch % 12 not in chord.pitch_classes or following.pitch % 12 not in chord.pitch_classes:
        return None
    into_note = note.pitch - previous.pitch
    out_of_note = following.pitch - note.pitch
    if not (0 < abs(into_note) <= 2 and 0 < abs(out_of_note) <= 2):
        return None
    if previous.pitch == following.pitch:
        return "neighbor tone"
    if into_note * out_of_note > 0:
        return "passing tone"
    return None


def _melody_explanation(seed: MusicalMaterial, chord: ChordEvent, key: str) -> tuple[int, str]:
    _, _, prefer_flats = _key_parts(key)
    notes = tuple(sorted(seed.notes, key=lambda note: (note.onset_step, note.pitch)))
    end = chord.start_step + chord.duration_steps
    present = [
        (index, note)
        for index, note in enumerate(notes)
        if min(end, note.onset_step + note.duration_steps) > max(chord.start_step, note.onset_step)
    ]
    fit_score = round(_slot_fit(seed, chord.start_step, chord.duration_steps, chord.pitch_classes) * 100)
    if not present:
        return fit_score, "There is no melody attack or sustained note in this slot, so the ranking uses a neutral fit value."

    groups: dict[str, list[str]] = {
        "chord tones": [],
        "passing or neighbor tones": [],
        "color tones": [],
        "strong tensions": [],
    }
    root_pc = chord.pitch_classes[0]
    for index, note in present:
        name = _note_name(note.pitch, prefer_flats)
        if note.pitch % 12 in chord.pitch_classes:
            groups["chord tones"].append(name)
        elif _passing_or_neighbor(notes, index, chord):
            groups["passing or neighbor tones"].append(name)
        elif (note.pitch % 12 - root_pc) % 12 in {2, 5, 9}:
            extension = {2: "9th", 5: "11th", 9: "13th"}[
                (note.pitch % 12 - root_pc) % 12
            ]
            groups["color tones"].append(f"{name} ({extension})")
        else:
            groups["strong tensions"].append(name)

    descriptions: list[str] = []
    chord_tones = list(dict.fromkeys(groups["chord tones"]))
    ornaments = list(dict.fromkeys(groups["passing or neighbor tones"]))
    color_tones = list(dict.fromkeys(groups["color tones"]))
    tensions = list(dict.fromkeys(groups["strong tensions"]))
    if chord_tones:
        descriptions.append(
            f"The melody uses chord tones {', '.join(chord_tones)} here, which support the harmony directly."
        )
    if ornaments:
        subject = ", ".join(ornaments)
        singular = len(ornaments) == 1
        descriptions.append(
            f"{subject} {'is' if singular else 'are'} short, weak-beat passing or neighbor motion, "
            f"so {'it is' if singular else 'they are'} treated as melodic connection rather than a strong clash."
        )
    if color_tones:
        subject = ", ".join(color_tones)
        singular = len(color_tones) == 1
        descriptions.append(
            f"{subject} {'adds' if singular else 'add'} extension color and "
            f"{'receives' if singular else 'receive'} partial support."
        )
    if tensions:
        subject = ", ".join(tensions)
        singular = len(tensions) == 1
        descriptions.append(
            f"{subject} {'is' if singular else 'are'} outside the chord and not short passing or neighbor motion, "
            f"so {'it lowers' if singular else 'they lower'} the fit."
        )
    return fit_score, " ".join(descriptions)


def _movement_explanation(candidate: HarmonyCandidate, index: int, key: str) -> str:
    chord = candidate.chords[index]
    roman, _ = _roman_for_chord(chord, key)
    fragments: list[str] = []
    if index > 0:
        previous = candidate.chords[index - 1]
        previous_roman, _ = _roman_for_chord(previous, key)
        previous_function, _ = _function_for_chord(previous, key, previous_roman)
        fragments.append(f"It follows {previous_roman} ({previous_function.lower()}).")
    if index < len(candidate.chords) - 1:
        following = candidate.chords[index + 1]
        following_roman, _ = _roman_for_chord(following, key)
        following_function, _ = _function_for_chord(following, key, following_roman)
        fragments.append(f"It leads next to {following_roman} ({following_function.lower()}).")
    if not fragments:
        return f"{roman} is the only chord in this progression, so there is no neighboring chord to compare."
    return " ".join(fragments)


def _voicing_explanation(candidate: HarmonyCandidate, index: int, key: str) -> str:
    chord = candidate.chords[index]
    _, _, prefer_flats = _key_parts(key)
    bass_pc = chord.midi_pitches[0] % 12
    bass_index = chord.pitch_classes.index(bass_pc) if bass_pc in chord.pitch_classes else 0
    inversion_names = ("root position", "first inversion", "second inversion", "third inversion")
    inversion = inversion_names[min(bass_index, len(inversion_names) - 1)]
    tone_roles = ("root", "third", "fifth", "seventh")
    bass_role = tone_roles[min(bass_index, len(tone_roles) - 1)]
    bass_name = _note_name(chord.midi_pitches[0], prefer_flats)
    ordered_notes = "–".join(_note_name(pitch, prefer_flats) for pitch in chord.midi_pitches)
    explanation = (
        f"The playback places {ordered_notes} from low to high. "
        f"{bass_name} is the chord's {bass_role} and sits in the bass, so this is {inversion}."
    )
    if index == 0:
        return explanation
    previous = candidate.chords[index - 1]
    shared_pcs = sorted(set(previous.pitch_classes) & set(chord.pitch_classes))
    if shared_pcs:
        names = [(_FLAT_NAMES if prefer_flats else _SHARP_NAMES)[pitch_class] for pitch_class in shared_pcs]
        return (
            f"{explanation} It keeps {', '.join(names)} from the previous {previous.symbol} chord, "
            "which helps the change sound connected."
        )
    return (
        f"{explanation} It shares no chord tone with the previous {previous.symbol} chord, so the app keeps the "
        "remaining notes in a nearby register where possible."
    )


def explain_chord(
    seed: MusicalMaterial,
    candidate: HarmonyCandidate,
    index: int,
    *,
    key: str,
) -> ChordLesson:
    chord = candidate.chords[index]
    roman, source = _roman_for_chord(chord, key)
    function_name, function_explanation = _function_for_chord(chord, key, roman)
    sound, common_use = _sound_and_use(chord, roman)
    fit_score, melody_explanation = _melody_explanation(seed, chord, key)
    return ChordLesson(
        symbol=chord.symbol,
        roman_numeral=roman,
        chord_tones=chord_tone_names(chord),
        function_name=function_name,
        function_explanation=function_explanation,
        sound=sound,
        common_use=common_use,
        harmony_source=source,
        melody_fit_score=fit_score,
        melody_explanation=melody_explanation,
        movement_explanation=_movement_explanation(candidate, index, key),
        voicing_explanation=_voicing_explanation(candidate, index, key),
    )


def _cadence_explanation(candidate: HarmonyCandidate, key: str) -> str:
    if not candidate.closing:
        return "Cadence was not scored because this melody was marked as continuing rather than ending."
    if not candidate.chords:
        return "No cadence is available."
    romans = [_roman_for_chord(chord, key)[0] for chord in candidate.chords]
    last = romans[-1]
    pair = tuple(romans[-2:]) if len(romans) >= 2 else (last,)
    if len(pair) == 2 and pair[0].startswith("V") and pair[1] in {"I", "i"}:
        return "Authentic cadence: dominant resolves to tonic, producing the clearest tonal close."
    if len(pair) == 2 and pair[0].startswith("IV") and pair[1] in {"I", "i"}:
        return "Plagal cadence: IV resolves to tonic, usually sounding gentler than V–I."
    if len(pair) == 2 and pair[0].startswith("V") and pair[1].lower().startswith("vi"):
        return "Deceptive cadence: V avoids the expected tonic and moves to vi, extending the phrase."
    if last.startswith("V"):
        return "Half cadence: the phrase stops on the dominant, creating an open, unfinished question."
    if last in {"I", "i"}:
        return "Tonic ending: the phrase reaches home, although the last two chords do not form a named cadence in this rule set."
    return "Open ending: the final chord does not create a conventional cadential resolution in this rule set."


def explain_progression(
    candidate: HarmonyCandidate,
    *,
    key: str,
) -> ProgressionLesson:
    romans = [_roman_for_chord(chord, key)[0] for chord in candidate.chords]
    functions = [_function_for_chord(chord, key, roman)[0] for chord, roman in zip(candidate.chords, romans)]
    slot_duration = candidate.chords[0].duration_steps if candidate.chords else 16
    chords_per_bar = max(1, 16 // slot_duration)
    color_descriptions = {
        "FAMILIAR": "Familiar limits the search to diatonic triads in the selected key.",
        "COLORFUL": "Colorful keeps the diatonic foundation and adds seventh chords for softer color and tension.",
        "ADVENTUROUS": "Adventurous also permits a small, curated set of borrowed chords and a secondary dominant.",
    }
    voice_leading = (
        "For playback, the app chooses inversions that keep common tones and place the other notes nearby when possible. "
        "This changes the note order, not the chord symbols."
    )
    return ProgressionLesson(
        roman_progression=" – ".join(romans),
        harmonic_rhythm=f"{chords_per_bar} chord{'s' if chords_per_bar != 1 else ''} per bar",
        palette_explanation=color_descriptions[candidate.harmony_color],
        functional_arc=" → ".join(functions),
        cadence_explanation=_cadence_explanation(candidate, key),
        voice_leading_explanation=voice_leading,
    )
