from pocs.melodyt5.harmonizer import ChordEvent, HarmonyCandidate
from pocs.melodyt5.learning import chord_tone_names, explain_chord, explain_progression
from src.study.models import MusicalMaterial, NoteEvent


def _candidate(*chords: ChordEvent, closing: bool = False) -> HarmonyCandidate:
    return HarmonyCandidate(
        candidate_id="lesson",
        chords=chords,
        overall=.8,
        components={"melody_fit": .8, "progression_flow": .8, "simplicity": 1.0},
        weights={"melody_fit": .65, "progression_flow": .29, "simplicity": .06},
        harmony_color="ADVENTUROUS",
        closing=closing,
    )


def _seed() -> MusicalMaterial:
    return MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=1,
        notes=(
            NoteEvent("c", 0, 2, 60),
            NoteEvent("d", 2, 1, 62),
            NoteEvent("e", 3, 5, 64),
            NoteEvent("g", 8, 8, 67),
        ),
    )


def test_borrowed_minor_iv_is_named_and_spelled_in_major_key() -> None:
    chord = ChordEvent(0, 16, "Fm", 3, (5, 8, 0), (48, 53, 56))
    lesson = explain_chord(_seed(), _candidate(chord), 0, key="C major")

    assert lesson.roman_numeral == "iv"
    assert lesson.harmony_source == "Borrowed from the parallel minor"
    assert lesson.function_name == "Borrowed predominant"
    assert chord_tone_names(chord) == ("F", "Ab", "C")


def test_secondary_dominant_explanation_uses_applied_function() -> None:
    chord = ChordEvent(0, 16, "D7", 1, (2, 6, 9, 0), (50, 54, 57, 60))
    lesson = explain_chord(_seed(), _candidate(chord), 0, key="C major")

    assert lesson.roman_numeral == "V/V"
    assert lesson.function_name == "Applied dominant"
    assert lesson.chord_tones == ("D", "F#", "A", "C")


def test_melody_fit_explains_allowed_passing_tone() -> None:
    chord = ChordEvent(0, 16, "C", 0, (0, 4, 7), (48, 52, 55))
    lesson = explain_chord(_seed(), _candidate(chord), 0, key="C major")

    assert "D4 is short, weak-beat passing or neighbor motion" in lesson.melody_explanation
    assert "support the harmony directly" in lesson.melody_explanation
    assert lesson.melody_fit_score > 80


def test_progression_explains_authentic_cadence_and_harmonic_rhythm() -> None:
    dominant = ChordEvent(0, 8, "G7", 4, (7, 11, 2, 5), (50, 53, 55, 59))
    tonic = ChordEvent(8, 8, "C", 0, (0, 4, 7), (48, 52, 55))
    lesson = explain_progression(_candidate(dominant, tonic, closing=True), key="C major")

    assert lesson.roman_progression == "V7 – I"
    assert lesson.harmonic_rhythm == "2 chords per bar"
    assert lesson.cadence_explanation.startswith("Authentic cadence")


def test_open_progression_does_not_claim_a_cadence() -> None:
    chord = ChordEvent(0, 16, "C", 0, (0, 4, 7), (48, 52, 55))
    lesson = explain_progression(_candidate(chord, closing=False), key="C major")

    assert "was not scored" in lesson.cadence_explanation


def test_leading_tone_seventh_gets_dominant_specific_language() -> None:
    leading_tone = ChordEvent(0, 8, "F#m7b5", 6, (6, 9, 0, 4), (48, 52, 54, 57))
    tonic = ChordEvent(8, 8, "G", 0, (7, 11, 2), (47, 50, 55))
    candidate = _candidate(leading_tone, tonic)

    lesson = explain_chord(_seed(), candidate, 0, key="G major")

    assert lesson.roman_numeral == "viiø7"
    assert "leading tone" in lesson.sound
    assert "leads next to I (tonic)" in lesson.movement_explanation
    assert "/100" not in lesson.movement_explanation


def test_voicing_names_inversion_order_and_shared_tone() -> None:
    previous = ChordEvent(0, 16, "Am7", 0, (9, 0, 4, 7), (48, 52, 55, 57))
    selected = ChordEvent(16, 16, "Bm7b5", 1, (11, 2, 5, 9), (50, 53, 57, 59))

    lesson = explain_chord(_seed(), _candidate(previous, selected), 1, key="A minor")

    assert "D3–F3–A3–B3 from low to high" in lesson.voicing_explanation
    assert "D3 is the chord's third" in lesson.voicing_explanation
    assert "this is first inversion" in lesson.voicing_explanation
    assert "keeps A from the previous Am7 chord" in lesson.voicing_explanation
