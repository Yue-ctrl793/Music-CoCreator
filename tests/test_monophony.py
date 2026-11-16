from __future__ import annotations

import unittest

from src.study.models import MusicalMaterial, NoteEvent
from src.study.monophony import is_monophonic, make_monophonic


class MonophonyTests(unittest.TestCase):
    def test_shared_onset_prefers_nearest_pitch_after_first_note(self):
        material = MusicalMaterial(
            material_id="polyphonic",
            start_bar=0,
            bar_count=1,
            notes=(
                NoteEvent("first", 0, 8, 60, 80),
                NoteEvent("near", 4, 4, 64, 70),
                NoteEvent("loud-far", 4, 4, 76, 120),
            ),
        )

        cleaned = make_monophonic(material)

        self.assertEqual([note.note_id for note in cleaned.notes], ["first", "near"])
        self.assertEqual(cleaned.notes[0].duration_steps, 4)
        self.assertTrue(is_monophonic(cleaned.notes))

    def test_first_shared_onset_prefers_velocity_deterministically(self):
        material = MusicalMaterial(
            material_id="opening-chord",
            start_bar=0,
            bar_count=1,
            notes=(
                NoteEvent("quiet", 0, 4, 60, 70),
                NoteEvent("loud", 0, 4, 67, 100),
            ),
        )

        cleaned = make_monophonic(material)

        self.assertEqual([note.note_id for note in cleaned.notes], ["loud"])
        self.assertTrue(is_monophonic(cleaned.notes))


if __name__ == "__main__":
    unittest.main()
