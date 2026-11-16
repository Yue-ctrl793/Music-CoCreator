from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch
import unittest

from pocs.melodyt5.adapter import (
    CONTINUITY_QUALITY_WEIGHTS,
    MelodyT5ContinuationAdapter,
    _candidate_selection_key,
    _breathing_preference,
    _density_control,
    _enforce_melodic_cadence,
    _key_filter,
    _variation_target_match,
)
from src.study import CandidateScope, GenerationRequest, MusicalMaterial, NoteEvent


class FakeMelodyT5Runtime:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return f"abc-{len(self.calls)}"


def make_request() -> GenerationRequest:
    seed = MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=2,
        notes=(
            NoteEvent("seed-1", 0, 4, 67, origin="participant-seed"),
            NoteEvent("seed-2", 4, 4, 60, origin="participant-seed"),
            NoteEvent("seed-3", 16, 4, 62, origin="participant-seed"),
        ),
    )
    return GenerationRequest(
        request_id="melodyt5-request",
        session_id="session",
        protocol_id="protocol",
        condition_id="full_draft_first",
        model_id="melodyt5-zero-shot-continuation-v1",
        candidate_scope=CandidateScope.FULL_DRAFT,
        phrase_index=None,
        context_materials=(seed,),
        target_start_bar=2,
        target_bar_count=2,
        beats_per_bar=4,
        steps_per_beat=4,
        candidate_count=3,
        controls={"key": "C major", "density": "MED", "variation": "LOW"},
        regeneration_request_number=0,
    )


def make_iterative_request() -> GenerationRequest:
    seed = MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=2,
        notes=(NoteEvent("seed-1", 0, 4, 60, origin="participant-seed"),),
    )
    accepted = MusicalMaterial(
        material_id="accepted-phrase",
        start_bar=2,
        bar_count=2,
        notes=(NoteEvent("accepted-1", 32, 4, 71, origin="ai:melodyt5"),),
    )
    return GenerationRequest(
        request_id="melodyt5-iterative-request",
        session_id="session",
        protocol_id="protocol",
        condition_id="phrase_interleaved",
        model_id="melodyt5-zero-shot-continuation-v1",
        candidate_scope=CandidateScope.PHRASE,
        phrase_index=1,
        context_materials=(seed, accepted),
        target_start_bar=4,
        target_bar_count=2,
        beats_per_bar=4,
        steps_per_beat=4,
        candidate_count=3,
        controls={"key": "C major", "density": "MED", "variation": "LOW"},
        regeneration_request_number=0,
    )


def fake_material(abc, *, material_id, bar_count):
    index = int(abc.split("-")[-1])
    continuation_pitch = (60, 62, 64, 65, 67, 69)[(index - 1) % 6]
    return MusicalMaterial(
        material_id=material_id,
        start_bar=0,
        bar_count=bar_count,
        notes=(
            NoteEvent(f"seed-{index}", 0, 4, 67, origin="ai:melodyt5"),
            NoteEvent(
                f"continuation-{index}",
                32,
                4,
                continuation_pitch,
                origin="ai:melodyt5",
            ),
        ),
    )


def fake_iterative_material(abc, *, material_id, bar_count):
    index = int(abc.split("-")[-1])
    continuation_pitch = (60, 62, 64, 65, 67, 69)[(index - 1) % 6]
    return MusicalMaterial(
        material_id=material_id,
        start_bar=0,
        bar_count=bar_count,
        notes=(
            NoteEvent(f"seed-{index}", 0, 4, 60, origin="ai:melodyt5"),
            NoteEvent(f"accepted-{index}", 32, 4, 71, origin="ai:melodyt5"),
            NoteEvent(f"continuation-{index}", 64, 4, continuation_pitch, origin="ai:melodyt5"),
        ),
    )


class MelodyT5AdapterTests(unittest.TestCase):
    def test_final_segment_ends_with_dominant_then_tonic(self):
        material = MusicalMaterial(
            material_id="ending",
            start_bar=2,
            bar_count=2,
            notes=(
                NoteEvent("lead-in", 48, 16, 67, origin="ai:melodyt5"),
                NoteEvent("old-ending", 61, 2, 66, origin="ai:melodyt5"),
            ),
        )

        closed = _enforce_melodic_cadence(material, key="C major")

        cadence = sorted(closed.notes, key=lambda note: note.onset_step)[-2:]
        self.assertEqual(
            [(note.onset_step, note.duration_steps) for note in cadence],
            [(56, 4), (60, 4)],
        )
        self.assertEqual([note.pitch % 12 for note in cadence], [7, 0])
        self.assertTrue(
            all(note.onset_step + note.duration_steps <= 56 for note in closed.notes[:-2])
        )

    def test_final_generation_enforces_cadence_on_every_returned_candidate(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)
        request = replace(make_request(), is_final_segment=True)

        with patch("pocs.melodyt5.adapter.abc_to_material", side_effect=fake_material):
            candidates = adapter.generate(request)

        for candidate in candidates:
            cadence = sorted(candidate.material.notes, key=lambda note: note.onset_step)[-2:]
            self.assertEqual([note.onset_step for note in cadence], [56, 60])
            self.assertEqual([note.pitch % 12 for note in cadence], [7, 0])
            self.assertTrue(candidate.model_metadata["melodic_cadence_enforced"])

    def test_product_control_can_leave_a_final_segment_open(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)
        request = replace(
            make_request(),
            is_final_segment=True,
            controls={**make_request().controls, "closing": False},
        )

        with patch("pocs.melodyt5.adapter.abc_to_material", side_effect=fake_material):
            candidates = adapter.generate(request)

        self.assertTrue(
            all(not candidate.model_metadata["melodic_cadence_enforced"] for candidate in candidates)
        )

    def test_generates_six_samples_and_returns_three_ranked_candidates(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)

        with patch("pocs.melodyt5.adapter.abc_to_material", side_effect=fake_material):
            candidates = adapter.generate(make_request())

        self.assertEqual(len(runtime.calls), 6)
        self.assertEqual(len(candidates), 3)
        self.assertTrue(all(candidate.material.start_bar == 2 for candidate in candidates))
        self.assertEqual(
            [candidate.model_metadata["presentation_rank"] for candidate in candidates],
            [1, 2, 3],
        )
        self.assertTrue(
            all(candidate.model_metadata["reranking"]["model_pool_size"] == 6 for candidate in candidates)
        )

    def test_low_variation_uses_conservative_sampling(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)

        with patch("pocs.melodyt5.adapter.abc_to_material", side_effect=fake_material):
            adapter.generate(make_request())

        self.assertEqual(runtime.calls[0]["temperature"], 0.9)
        self.assertEqual(runtime.calls[0]["top_p"], 0.75)
        self.assertEqual(runtime.calls[0]["top_k"], 6)

    def test_iterative_round_uses_seed_and_committed_phrases_as_model_context(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)

        with patch(
            "pocs.melodyt5.adapter.abc_to_material",
            side_effect=fake_iterative_material,
        ):
            candidates = adapter.generate(make_iterative_request())

        prompt = str(runtime.calls[0]["prompt"])
        self.assertEqual(prompt.count(" |"), 4)
        self.assertIn("B4", prompt)
        self.assertEqual(runtime.calls[0]["target_bars"], 2)
        self.assertTrue(all(candidate.material.start_bar == 4 for candidate in candidates))

    def test_reranking_metadata_is_auditable(self):
        runtime = FakeMelodyT5Runtime()
        adapter = MelodyT5ContinuationAdapter(runtime=runtime)

        with patch("pocs.melodyt5.adapter.abc_to_material", side_effect=fake_material):
            candidate = adapter.generate(make_request())[0]

        ranking = candidate.model_metadata["reranking"]
        self.assertEqual(
            ranking["ranking_method"],
            "continuity_quality_plus_variation_match_v5",
        )
        self.assertAlmostEqual(sum(ranking["weights"].values()), 1.0)
        self.assertIn("motif_similarity", ranking["components"])
        self.assertIn("continuity_quality", ranking)
        self.assertIn("variation_target_match", ranking)
        self.assertIn("observed_change", ranking["variation_control"])
        self.assertNotIn("density_target_fit", ranking["components"])
        self.assertNotIn("density_target_fit", ranking["weights"])
        self.assertIn("key_adherence", ranking["components"])
        self.assertIn("target_band", ranking["density_control"])

    def test_density_control_uses_explicit_ratio_bands(self):
        medium = _density_control(4.0, 4.2, "MED")
        too_dense = _density_control(4.0, 5.0, "MED")

        self.assertTrue(medium["in_target_band"])
        self.assertEqual(medium["target_band"], (0.90, 1.10))
        self.assertFalse(too_dense["in_target_band"])
        self.assertGreater(too_dense["distance_to_band"], 0)

    def test_density_band_precedes_overall_score_during_selection(self):
        def candidate(candidate_id, *, in_band, distance, overall):
            return type(
                "RankedCandidate",
                (),
                {
                    "model_metadata": {
                        "reranking": {
                            "density_control": {
                                "in_target_band": in_band,
                                "distance_to_band": distance,
                            },
                            "overall": overall,
                        }
                    }
                },
            )()

        in_band = candidate("in", in_band=True, distance=0.0, overall=0.60)
        out_of_band = candidate("out", in_band=False, distance=0.01, overall=0.95)

        self.assertGreater(
            _candidate_selection_key(in_band),
            _candidate_selection_key(out_of_band),
        )

    def test_continuity_quality_weights_are_fixed_and_normalized(self):
        self.assertAlmostEqual(sum(CONTINUITY_QUALITY_WEIGHTS.values()), 1.0)
        self.assertEqual(CONTINUITY_QUALITY_WEIGHTS["motif_similarity"], 0.30)

    def test_variation_match_rewards_the_requested_amount_of_change(self):
        close = {
            "motif_similarity": 0.85,
            "rhythm_similarity": 0.85,
            "pitch_class_similarity": 0.85,
            "register_similarity": 0.90,
        }
        changed = {
            "motif_similarity": 0.30,
            "rhythm_similarity": 0.40,
            "pitch_class_similarity": 0.45,
            "register_similarity": 0.60,
        }

        self.assertGreater(
            _variation_target_match(close, "LOW")["fit"],
            _variation_target_match(close, "HIGH")["fit"],
        )
        self.assertGreater(
            _variation_target_match(changed, "HIGH")["fit"],
            _variation_target_match(changed, "LOW")["fit"],
        )

    def test_key_filter_allows_one_chromatic_note_in_a_short_continuation(self):
        material = MusicalMaterial(
            material_id="short",
            start_bar=2,
            bar_count=2,
            notes=(
                NoteEvent("c", 32, 4, 60),
                NoteEvent("chromatic", 36, 4, 61),
            ),
        )

        result = _key_filter(material, key="C major")

        self.assertTrue(result["passes"])
        self.assertEqual(result["allowed_out_of_key_notes"], 1)
        self.assertEqual(result["out_of_key_note_count"], 1)

    def test_key_filter_rejects_too_many_chromatic_notes(self):
        material = MusicalMaterial(
            material_id="long",
            start_bar=2,
            bar_count=8,
            notes=(
                NoteEvent("chromatic-1", 32, 4, 61),
                NoteEvent("chromatic-2", 36, 4, 63),
                NoteEvent("chromatic-3", 40, 4, 66),
            ),
        )

        result = _key_filter(material, key="C major")

        self.assertFalse(result["passes"])
        self.assertEqual(result["allowed_out_of_key_notes"], 2)

    def test_sixteen_bar_continuation_is_supported(self):
        adapter = MelodyT5ContinuationAdapter(runtime=FakeMelodyT5Runtime())
        request = replace(make_request(), target_bar_count=16)

        adapter._validate_request(request)

    def test_breathing_preference_is_soft_and_only_targets_unbroken_quarters(self):
        reference = tuple(
            NoteEvent(f"seed-{index}", index * 4, 4, 60 + index % 3)
            for index in range(8)
        )
        no_rest = MusicalMaterial(
            material_id="no-rest",
            start_bar=2,
            bar_count=4,
            notes=tuple(
                NoteEvent(f"note-{index}", 32 + index * 4, 4, 60 + index % 4)
                for index in range(16)
            ),
        )
        with_rest = replace(
            no_rest,
            material_id="with-rest",
            notes=tuple(note for index, note in enumerate(no_rest.notes) if index != 7),
        )

        plain = _breathing_preference(
            reference,
            no_rest,
            steps_per_bar=16,
            reference_bars=2,
        )
        breathing = _breathing_preference(
            reference,
            with_rest,
            steps_per_bar=16,
            reference_bars=2,
        )

        self.assertTrue(plain["active"])
        self.assertEqual(plain["weight"], 0.02)
        self.assertEqual(plain["score"], 0.0)
        self.assertGreater(breathing["score"], plain["score"])


if __name__ == "__main__":
    unittest.main()
