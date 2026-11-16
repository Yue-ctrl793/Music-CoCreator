from __future__ import annotations

import unittest

from src.study import MusicalMaterial, NoteEvent
from src.study.continuity import (
    _motif_similarity,
    build_faithful_variation,
    score_continuation,
)


def make_phrase(
    material_id: str,
    start_bar: int,
    pitches: tuple[int, ...],
    positions: tuple[int, ...] | None = None,
) -> MusicalMaterial:
    positions = positions or tuple(index * 4 for index in range(len(pitches)))
    start_step = start_bar * 16
    return MusicalMaterial(
        material_id=material_id,
        start_bar=start_bar,
        bar_count=4,
        notes=tuple(
            NoteEvent(
                note_id=f"{material_id}:{index}",
                onset_step=start_step + position,
                duration_steps=4,
                pitch=pitch,
                velocity=82,
            )
            for index, (position, pitch) in enumerate(zip(positions, pitches))
        ),
    )


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.seed = make_phrase(
            "seed",
            0,
            (60, 62, 64, 67, 65, 64, 62, 60),
            (0, 4, 8, 12, 16, 24, 32, 48),
        )

    def test_motif_preserving_phrase_outranks_unrelated_repetitive_phrase(self):
        coherent = make_phrase(
            "coherent",
            4,
            (62, 64, 66, 69, 67, 66, 64, 62),
            (0, 4, 8, 12, 16, 24, 32, 48),
        )
        unrelated = make_phrase(
            "unrelated",
            4,
            (84, 84, 84, 72, 84, 84, 72, 84),
            (1, 3, 5, 7, 9, 11, 13, 15),
        )

        coherent_score = score_continuation(
            self.seed.notes,
            coherent,
            steps_per_bar=16,
        )
        unrelated_score = score_continuation(
            self.seed.notes,
            unrelated,
            steps_per_bar=16,
        )

        self.assertGreater(coherent_score["overall"], unrelated_score["overall"])
        self.assertGreater(
            coherent_score["components"]["motif_similarity"],
            unrelated_score["components"]["motif_similarity"],
        )
        self.assertGreater(
            coherent_score["components"]["rhythm_similarity"],
            unrelated_score["components"]["rhythm_similarity"],
        )

    def test_motif_similarity_is_transposition_invariant(self):
        transposed = make_phrase(
            "transposed",
            4,
            tuple(pitch + 5 for pitch in (60, 62, 64, 67, 65, 64, 62, 60)),
            (0, 4, 8, 12, 16, 24, 32, 48),
        )

        self.assertAlmostEqual(_motif_similarity(self.seed.notes, transposed.notes), 1.0)

    def test_motif_similarity_rewards_order_not_only_interval_vocabulary(self):
        reference = make_phrase(
            "ordered-reference",
            0,
            (60, 62, 64, 67, 65, 64),
            (0, 4, 8, 12, 16, 20),
        )
        transposed = make_phrase(
            "ordered-transposition",
            4,
            (65, 67, 69, 72, 70, 69),
            (0, 4, 8, 12, 16, 20),
        )
        reordered = make_phrase(
            "reordered",
            4,
            (60, 63, 65, 64, 66, 64),
            (0, 4, 8, 12, 16, 20),
        )

        self.assertGreater(
            _motif_similarity(reference.notes, transposed.notes),
            _motif_similarity(reference.notes, reordered.notes),
        )

    def test_faithful_variation_preserves_rhythm_and_changes_some_pitches(self):
        variation, metadata = build_faithful_variation(
            self.seed.notes,
            material_id="faithful",
            target_start_bar=4,
            target_bar_count=8,
            steps_per_bar=16,
            segment_bars=4,
            creativity="MED",
            random_seed=42,
        )

        first_segment = variation.notes[: len(self.seed.notes)]
        seed_local_onsets = [note.onset_step for note in self.seed.notes]
        variation_local_onsets = [note.onset_step - 64 for note in first_segment]
        self.assertEqual(variation_local_onsets, seed_local_onsets)
        self.assertEqual(
            [note.duration_steps for note in first_segment],
            [note.duration_steps for note in self.seed.notes],
        )
        self.assertGreater(metadata["changed_pitch_count"], 0)

    def test_two_bar_faithful_variation_stays_inside_two_bar_target(self):
        reference = MusicalMaterial(
            material_id="short-seed",
            start_bar=0,
            bar_count=2,
            notes=tuple(
                NoteEvent(
                    note_id=f"short-seed:{index}",
                    onset_step=onset,
                    duration_steps=duration,
                    pitch=pitch,
                )
                for index, (onset, duration, pitch) in enumerate(
                    [(0, 4, 60), (4, 4, 62), (16, 4, 64), (20, 4, 67)]
                )
            ),
        )

        variation, metadata = build_faithful_variation(
            reference.notes,
            material_id="short-variation",
            target_start_bar=2,
            target_bar_count=2,
            steps_per_bar=16,
            segment_bars=4,
            reference_bars=2,
            creativity="MED",
            random_seed=9,
        )

        self.assertEqual(variation.start_bar, 2)
        self.assertEqual(variation.bar_count, 2)
        self.assertTrue(all(32 <= note.onset_step < 64 for note in variation.notes))
        self.assertEqual(metadata["reference_bars"], 2)
        self.assertTrue(
            all(note.origin == "rule:faithful-variation-v1" for note in variation.notes)
        )


if __name__ == "__main__":
    unittest.main()
