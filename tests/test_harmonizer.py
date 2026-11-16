from pocs.melodyt5.harmonizer import (
    _chord_palette,
    _slot_fit,
    _voicing,
    chord_editor_options,
    chord_lane_svg,
    harmony_candidate_from_symbols,
    harmonize_melody,
    replace_harmony_chords,
    rescore_harmony_candidate,
)
from src.study.models import MusicalMaterial, NoteEvent


def _seed() -> MusicalMaterial:
    return MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=2,
        notes=tuple(
            NoteEvent(f"n{index}", index * 4, 4, pitch, origin="participant-seed")
            for index, pitch in enumerate((67, 60, 62, 60, 62, 60, 62, 60))
        ),
    )


def test_harmonizer_returns_three_ranked_in_key_candidates() -> None:
    candidates = harmonize_melody(_seed(), key="C major", chords_per_bar=2)

    assert len(candidates) == 3
    assert candidates[0].overall >= candidates[1].overall >= candidates[2].overall
    assert all(len(candidate.chords) == 4 for candidate in candidates)
    assert all(
        pitch_class in set(range(12))
        for candidate in candidates
        for chord in candidate.chords
        for pitch_class in chord.pitch_classes
    )


def test_harmony_material_and_lane_are_aligned_to_seed() -> None:
    candidate = harmonize_melody(_seed(), key="A minor", chords_per_bar=1)[0]
    material = candidate.material(bar_count=2)
    svg = chord_lane_svg(candidate.chords)

    assert len(candidate.chords) == 2
    assert len(material.notes) == 6
    assert max(note.onset_step + note.duration_steps for note in material.notes) == 32
    assert "Chord lane" in svg
    assert candidate.chords[0].symbol in svg


def test_harmonizer_accepts_a_long_continuation_handoff() -> None:
    short = _seed()
    long_seed = MusicalMaterial(
        material_id="ten-bar-melody",
        start_bar=0,
        bar_count=10,
        notes=tuple(
            NoteEvent(
                f"long-{bar}-{index}",
                bar * 16 + note.onset_step,
                note.duration_steps,
                note.pitch,
                origin="participant-edit",
            )
            for bar in range(10)
            for index, note in enumerate(short.notes[:4])
        ),
    )

    candidates = harmonize_melody(
        long_seed,
        key="C major",
        chords_per_bar=2,
    )

    assert len(candidates) == 3
    assert all(len(candidate.chords) == 20 for candidate in candidates)
    assert candidates[0].chords[-1].start_step == 152


def test_cadence_only_contributes_when_melody_is_marked_as_closing() -> None:
    open_candidate = harmonize_melody(_seed(), key="C major", closing=False)[0]
    closing_candidate = harmonize_melody(_seed(), key="C major", closing=True)[0]

    assert "cadence" not in open_candidate.components
    assert "cadence" not in open_candidate.weights
    assert "cadence" in closing_candidate.components
    assert closing_candidate.weights["cadence"] == .15
    assert sum(open_candidate.weights.values()) == 1.0
    assert sum(closing_candidate.weights.values()) == 1.0


def test_short_weak_stepwise_passing_tone_is_allowed() -> None:
    passing = MusicalMaterial(
        material_id="passing",
        start_bar=0,
        bar_count=1,
        notes=(
            NoteEvent("c", 0, 2, 60),
            NoteEvent("d", 2, 1, 62),
            NoteEvent("e", 3, 1, 64),
        ),
    )
    unsupported = MusicalMaterial(
        material_id="unsupported",
        start_bar=0,
        bar_count=1,
        notes=(
            NoteEvent("c", 0, 2, 60),
            NoteEvent("f-sharp", 2, 1, 66),
            NoteEvent("e", 3, 1, 64),
        ),
    )

    assert _slot_fit(passing, 0, 16, (0, 4, 7)) > _slot_fit(
        unsupported, 0, 16, (0, 4, 7)
    )


def test_harmony_colors_expand_the_rule_palette_conservatively() -> None:
    familiar = _chord_palette("C major", "FAMILIAR")
    colorful = _chord_palette("C major", "COLORFUL")
    adventurous = _chord_palette("C major", "ADVENTUROUS")

    assert len(familiar) == 7
    assert len(colorful) > len(familiar)
    assert len(adventurous) > len(colorful)
    assert {option.symbol for option in adventurous} >= {"Fm", "Ab", "Bb", "D7"}
    assert len(_voicing((0, 4, 7, 11), None)) == 4


def test_generated_candidate_reports_selected_harmony_controls() -> None:
    candidate = harmonize_melody(
        _seed(),
        key="C major",
        harmony_color="ADVENTUROUS",
        closing=True,
    )[0]

    assert candidate.harmony_color == "ADVENTUROUS"
    assert candidate.closing is True


def test_chord_editor_palette_contains_playable_metadata() -> None:
    options = chord_editor_options("C major", "COLORFUL")

    assert {option["symbol"] for option in options} >= {"C", "Dm", "G7"}
    assert all(option["midi_pitches"] for option in options)
    assert all(len(option["pitch_classes"]) >= 3 for option in options)


def test_edited_progression_rebuilds_symbols_and_smooth_voicings() -> None:
    candidate = harmonize_melody(
        _seed(),
        key="C major",
        chords_per_bar=2,
        harmony_color="COLORFUL",
    )[0]

    edited = replace_harmony_chords(
        candidate,
        ["C", "Dm", "G7", "C"],
        key="C major",
    )

    assert [chord.symbol for chord in edited.chords] == ["C", "Dm", "G7", "C"]
    assert all(chord.midi_pitches for chord in edited.chords)
    assert edited.candidate_id.endswith("-edited")


def test_harmony_extension_preserves_the_existing_prefix() -> None:
    original = harmonize_melody(
        _seed(),
        key="C major",
        chords_per_bar=2,
        harmony_color="COLORFUL",
    )[0]
    extended_melody = MusicalMaterial(
        material_id="extended",
        start_bar=0,
        bar_count=4,
        notes=tuple(
            list(_seed().notes)
            + [
                NoteEvent("later-c", 32, 8, 60, origin="participant-edit"),
                NoteEvent("later-g", 40, 8, 67, origin="participant-edit"),
                NoteEvent("ending-e", 48, 16, 64, origin="participant-edit"),
            ]
        ),
    )

    extended = harmonize_melody(
        extended_melody,
        key="C major",
        chords_per_bar=2,
        harmony_color="COLORFUL",
        locked_chords=original.chords,
    )

    prefix = [chord.symbol for chord in original.chords]
    assert all([chord.symbol for chord in candidate.chords[:4]] == prefix for candidate in extended)
    assert all(len(candidate.chords) == 8 for candidate in extended)


def test_harmony_extension_can_change_rhythm_after_the_locked_prefix() -> None:
    original = harmonize_melody(
        _seed(),
        key="C major",
        chords_per_bar=1,
        harmony_color="FAMILIAR",
    )[0]
    extended_melody = MusicalMaterial(
        material_id="mixed-rhythm-extension",
        start_bar=0,
        bar_count=4,
        notes=tuple(
            list(_seed().notes)
            + [
                NoteEvent("later-c", 32, 16, 60, origin="participant-edit"),
                NoteEvent("later-g", 48, 16, 67, origin="participant-edit"),
            ]
        ),
    )

    extended = harmonize_melody(
        extended_melody,
        key="C major",
        chords_per_bar=2,
        locked_chords=original.chords,
    )[0]

    assert extended.chords[:2] == original.chords
    assert [(chord.start_step, chord.duration_steps) for chord in extended.chords] == [
        (0, 16),
        (16, 16),
        (32, 8),
        (40, 8),
        (48, 8),
        (56, 8),
    ]


def test_harmony_extension_keeps_chords_outside_the_new_palette() -> None:
    original = harmony_candidate_from_symbols(
        _seed(),
        ("Cmaj7", "Am7", "Dm7", "G7/B"),
        key="C major",
        chords_per_bar=2,
        candidate_id="saved-colorful-harmony",
        harmony_color="COLORFUL",
    )
    extended_melody = MusicalMaterial(
        material_id="extended-across-palette",
        start_bar=0,
        bar_count=4,
        notes=tuple(
            list(_seed().notes)
            + [
                NoteEvent("later-c", 32, 16, 60, origin="participant-edit"),
                NoteEvent("later-g", 48, 16, 67, origin="participant-edit"),
            ]
        ),
    )

    extended = harmonize_melody(
        extended_melody,
        key="C major",
        chords_per_bar=2,
        harmony_color="FAMILIAR",
        locked_chords=original.chords,
    )

    saved = [chord.symbol for chord in original.chords]
    assert all([chord.symbol for chord in candidate.chords[:4]] == saved for candidate in extended)


def test_rescoring_after_a_melody_edit_keeps_the_chords() -> None:
    candidate = harmonize_melody(_seed(), key="C major", chords_per_bar=2)[0]
    edited_melody = MusicalMaterial(
        material_id="edited-melody",
        start_bar=0,
        bar_count=2,
        notes=(NoteEvent("chromatic", 0, 32, 66, origin="participant-edit"),),
    )

    rescored = rescore_harmony_candidate(edited_melody, candidate)

    assert [chord.symbol for chord in rescored.chords] == [
        chord.symbol for chord in candidate.chords
    ]
    assert rescored.components["melody_fit"] != candidate.components["melody_fit"]
