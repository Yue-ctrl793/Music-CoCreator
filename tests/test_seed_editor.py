from __future__ import annotations

import unittest

from src.study.seed_editor import (
    cells_to_material,
    editor_notes_to_material,
    material_to_editor_notes,
    parse_number_notation,
)


def test_piano_roll_default_range_reaches_c3() -> None:
    from inspect import signature

    from src.study.piano_roll_component import piano_roll_editor

    assert signature(piano_roll_editor).parameters["min_pitch"].default == 48


def test_chord_editor_accepts_melody_and_transport_settings() -> None:
    from inspect import signature

    from src.study.chord_editor_component import chord_progression_editor

    parameters = signature(chord_progression_editor).parameters
    assert "melody_notes" in parameters
    assert "slot_duration" in parameters
    assert "slot_events" in parameters
    assert "bpm" in parameters


def test_piano_roll_supports_both_resize_edges_and_seek_dragging() -> None:
    from src.study import piano_roll_component

    assert '"data-resize": "left"' in piano_roll_component._JS
    assert '"data-resize": "right"' in piano_roll_component._JS
    assert 'mode === "resize-left"' in piano_roll_component._JS
    assert "seekingPointerId" in piano_roll_component._JS
    assert '"data-seek": "true"' in piano_roll_component._JS


def test_inline_editors_use_the_same_piano_like_harmonic_profile_as_wav_preview() -> None:
    from src.study import chord_editor_component, piano_roll_component

    harmonic_profile = "[[1, 1], [2, .28], [3, .10]]"
    assert harmonic_profile in piano_roll_component._JS
    assert harmonic_profile in chord_editor_component._JS


class SeedEditorTests(unittest.TestCase):
    def test_compact_number_notation_maps_to_scale_degrees(self):
        cells, onsets = parse_number_notation(
            "1235|5321",
            key="C major",
            note_steps=4,
            return_onsets=True,
        )
        material = cells_to_material(cells, forced_onsets=onsets)

        self.assertEqual(
            [note.pitch for note in material.notes],
            [60, 62, 64, 67, 67, 64, 62, 60],
        )
        self.assertEqual([note.onset_step for note in material.notes], list(range(0, 32, 4)))

    def test_rest_hold_accidental_and_octave_are_supported(self):
        cells = parse_number_notation("1-0#4'", key="C major", note_steps=4)
        material = cells_to_material(cells)

        self.assertEqual(material.notes[0].pitch, 60)
        self.assertEqual(material.notes[0].duration_steps, 8)
        self.assertEqual(material.notes[1].pitch, 78)
        self.assertEqual(material.notes[1].onset_step, 12)

    def test_notation_cannot_exceed_two_bars(self):
        with self.assertRaisesRegex(ValueError, "longer than 2 bars"):
            parse_number_notation("123456712", note_steps=4)

    def test_graphical_editor_payload_roundtrips_movable_resizable_notes(self):
        records = [
            {"id": "dragged", "onset": 7, "duration": 5, "pitch": 68, "velocity": 91},
            {"id": "later", "onset": 12, "duration": 2, "pitch": 72, "velocity": 80},
        ]

        material = editor_notes_to_material(records)

        self.assertEqual(material.notes[0].onset_step, 7)
        self.assertEqual(material.notes[0].duration_steps, 5)
        self.assertEqual(material.notes[0].pitch, 68)
        self.assertEqual(material_to_editor_notes(material), records)

    def test_graphical_editor_resolves_overlaps_into_one_melody_line(self):
        records = [
            {"id": "held", "onset": 4, "duration": 8, "pitch": 60, "velocity": 82},
            {"id": "next", "onset": 8, "duration": 4, "pitch": 64, "velocity": 82},
            {"id": "same-onset", "onset": 8, "duration": 4, "pitch": 72, "velocity": 120},
        ]

        material = editor_notes_to_material(records)

        self.assertEqual([note.note_id for note in material.notes], ["held", "next"])
        self.assertEqual(material.notes[0].duration_steps, 4)


if __name__ == "__main__":
    unittest.main()
