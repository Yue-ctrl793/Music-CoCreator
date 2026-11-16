"""Unit coverage for M1 v2 key normalization; no model checkpoint is loaded."""
import unittest

from pocs.melodyt5.abc_codec import abc_to_material
from pocs.melodyt5.m1_v2 import (
    canonical_material_to_abc,
    key_adherence,
    model_key_and_shift,
    normalize_row,
    transpose_material,
)
from src.study.models import MusicalMaterial, NoteEvent


def source_row(key="C# major", pitches=None):
    pitches = pitches or [61, 63, 65, 66, 68, 70, 72, 73,
                          61, 63, 65, 66, 68, 70, 72, 73]
    notes = [
        {"onset_step": index * 4, "duration_steps": 4, "pitch": pitch, "velocity": 80}
        for index, pitch in enumerate(pitches)
    ]
    return {
        "id": "fixture:2+2",
        "clip": "fixture",
        "song_id": "song",
        "split": "train",
        "emotion": "Q1",
        "key": key,
        "seed_bars": 2,
        "target_bars": 2,
        "content_sha256": "source-hash",
        "notes": notes,
        "quality": {},
    }


class M1V2Tests(unittest.TestCase):
    def test_major_and_minor_normalization_shift(self):
        self.assertEqual(model_key_and_shift("C# major"), ("C major", -1))
        self.assertEqual(model_key_and_shift("F minor"), ("A minor", 4))

    def test_normalized_abc_uses_key_signature_not_explicit_diatonics(self):
        normalized, reason = normalize_row(source_row(), min_key_adherence=0.90)
        self.assertIsNone(reason)
        self.assertEqual(normalized["source_key"], "C# major")
        self.assertEqual(normalized["model_key"], "C major")
        self.assertEqual(normalized["transpose_to_model"], -1)
        self.assertIn("K:C\n", normalized["seed_abc"])
        self.assertNotIn("^", normalized["seed_abc"] + normalized["target_abc"])
        self.assertNotIn("_", normalized["seed_abc"] + normalized["target_abc"])
        self.assertNotIn("=", normalized["seed_abc"] + normalized["target_abc"])

        parsed = abc_to_material(
            "X:1\n" + normalized["seed_abc"] + normalized["target_abc"],
            material_id="roundtrip",
            bar_count=4,
        )
        self.assertEqual(
            [(note.onset_step, note.duration_steps, note.pitch) for note in parsed.notes],
            [(note["onset_step"], note["duration_steps"], note["pitch"])
             for note in normalized["notes"]],
        )

    def test_chromatic_window_is_rejected(self):
        row = source_row(key="C major", pitches=[61] * 16)
        normalized, reason = normalize_row(row, min_key_adherence=0.90)
        self.assertIsNone(normalized)
        self.assertEqual(reason, "seed_below_key_adherence_threshold")

    def test_inverse_transposition_restores_material(self):
        material = MusicalMaterial(
            "fixture",
            0,
            1,
            (NoteEvent("n", 0, 4, 61, 80, "test"),),
        )
        normalized = transpose_material(material, -1)
        restored = transpose_material(normalized, 1)
        self.assertEqual(restored.notes[0].pitch, 61)

    def test_key_adherence_is_transposition_invariant(self):
        source = [{"pitch": pitch} for pitch in (61, 63, 65, 66, 68, 70, 72)]
        model = [{"pitch": pitch - 1} for pitch in (61, 63, 65, 66, 68, 70, 72)]
        self.assertEqual(key_adherence(source, "C# major"), 1.0)
        self.assertEqual(key_adherence(model, "C major"), 1.0)

    def test_repeated_chromatic_and_cancellation_roundtrip(self):
        material = MusicalMaterial(
            "chromatic",
            0,
            1,
            (
                NoteEvent("a", 0, 4, 68, 80, "test"),
                NoteEvent("b", 4, 4, 68, 80, "test"),
                NoteEvent("c", 8, 4, 67, 80, "test"),
                NoteEvent("d", 12, 4, 68, 80, "test"),
            ),
        )
        abc = canonical_material_to_abc(material, model_key="C major")
        self.assertIn("^G4 ^G4 =G4 ^G4", abc)
        parsed = abc_to_material("X:1\n" + abc, material_id="parsed", bar_count=1)
        self.assertEqual([note.pitch for note in parsed.notes], [68, 68, 67, 68])


if __name__ == "__main__":
    unittest.main()
