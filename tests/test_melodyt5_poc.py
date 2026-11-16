from __future__ import annotations

import unittest

from pocs.melodyt5.abc_codec import (
    build_harmonization_prompt,
    build_generation_prompt,
    key_to_abc,
    material_to_abc_prefix,
    midi_pitch_to_abc,
)
from pocs.melodyt5.engine import _is_legacy_attention_buffer, split_prompt
from src.study.models import MusicalMaterial, NoteEvent


class MelodyT5PocTests(unittest.TestCase):
    def setUp(self):
        self.seed = MusicalMaterial(
            material_id="seed",
            start_bar=0,
            bar_count=2,
            notes=(
                NoteEvent("c", 0, 8, 60),
                NoteEvent("e", 8, 4, 64),
                NoteEvent("g", 16, 4, 67),
            ),
        )

    def test_pitch_and_key_conversion(self):
        self.assertEqual(midi_pitch_to_abc(60), "C")
        self.assertEqual(midi_pitch_to_abc(72), "c")
        self.assertEqual(midi_pitch_to_abc(48), "C,")
        self.assertEqual(key_to_abc("Eb minor"), "Ebm")

    def test_material_prefix_contains_two_complete_bars(self):
        prefix = material_to_abc_prefix(self.seed, key="C major")

        self.assertIn("L:1/16\nM:4/4\nK:C", prefix)
        self.assertEqual(prefix.count(" |"), 2)
        self.assertIn("C8 E4 z4", prefix)

    def test_flat_key_prefix_preserves_natural_and_flat_pitches(self):
        material = MusicalMaterial(
            material_id="ab-seed",
            start_bar=0,
            bar_count=1,
            notes=(
                NoteEvent("db", 0, 4, 61),
                NoteEvent("d-natural", 4, 4, 62),
            ),
        )

        prefix = material_to_abc_prefix(material, key="Ab major")

        self.assertIn("K:Ab", prefix)
        self.assertIn("D4 =D4", prefix)

    def test_prefix_cancels_a_chromatic_accidental_within_the_bar(self):
        material = MusicalMaterial(
            material_id="chromatic-seed",
            start_bar=0,
            bar_count=1,
            notes=(
                NoteEvent("c-sharp", 0, 4, 61),
                NoteEvent("c-natural", 4, 4, 60),
            ),
        )

        prefix = material_to_abc_prefix(material, key="C major")

        self.assertIn("^C4 =C4", prefix)

    def test_generation_prompt_roundtrips_through_splitter(self):
        prompt = build_generation_prompt(self.seed, key="C major")

        encoder, decoder = split_prompt(prompt)

        self.assertEqual(encoder, "%%generation\n")
        self.assertTrue(decoder.startswith("L:1/16"))
        self.assertTrue(decoder.rstrip().endswith("|"))

    def test_harmonization_prompt_allows_an_empty_decoder(self):
        prompt = build_harmonization_prompt(self.seed, key="C major")

        encoder, decoder = split_prompt(prompt, expected_task="harmonization")

        self.assertTrue(encoder.startswith("%%harmonization\n"))
        self.assertEqual(decoder, "")

    def test_only_known_legacy_attention_buffers_are_ignored(self):
        self.assertTrue(
            _is_legacy_attention_buffer("patch_level_decoder.base.encoder.h.0.attn.bias")
        )
        self.assertTrue(
            _is_legacy_attention_buffer(
                "patch_level_decoder.base.decoder.transformer.h.0.crossattention.masked_bias"
            )
        )
        self.assertFalse(
            _is_legacy_attention_buffer("char_level_decoder.base.transformer.wte.weight")
        )


if __name__ == "__main__":
    unittest.main()
