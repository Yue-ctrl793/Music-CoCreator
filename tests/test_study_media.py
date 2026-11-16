from __future__ import annotations

import struct
import unittest

from src.study import MusicalMaterial, NoteEvent
from src.study.media import (
    piano_roll_svg,
    render_midi_bytes,
    render_multitrack_midi_bytes,
    render_wav_bytes,
)


def materials():
    seed = MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=1,
        notes=(NoteEvent("seed-note", 0, 4, 60, origin="participant"),),
    )
    generated = MusicalMaterial(
        material_id="generated",
        start_bar=1,
        bar_count=1,
        notes=(NoteEvent("ai-note", 16, 4, 64, origin="ai:yellow_medium"),),
    )
    return seed, generated


class StudyMediaTests(unittest.TestCase):
    def test_midi_renderer_writes_a_valid_format_zero_header(self):
        midi = render_midi_bytes(materials(), bpm=100)

        self.assertEqual(midi[:4], b"MThd")
        self.assertEqual(struct.unpack(">IHHH", midi[4:14]), (6, 0, 1, 480))
        self.assertIn(b"MTrk", midi)
        self.assertTrue(midi.endswith(b"\x00\xFF\x2F\x00"))

    def test_wav_renderer_writes_playable_pcm(self):
        wav = render_wav_bytes(materials(), bpm=120, sample_rate=8000)

        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(wav[8:12], b"WAVE")
        self.assertGreater(len(wav), 10_000)

    def test_multitrack_renderer_keeps_melody_and_chords_separate(self):
        seed, generated = materials()

        midi = render_multitrack_midi_bytes(
            (("Melody", (seed,)), ("Chords", (generated,))),
            bpm=100,
        )

        self.assertEqual(struct.unpack(">IHHH", midi[4:14]), (6, 1, 2, 480))
        self.assertEqual(midi.count(b"MTrk"), 2)
        self.assertIn(b"Melody", midi)
        self.assertIn(b"Chords", midi)

    def test_piano_roll_distinguishes_seed_and_continuation_notes(self):
        svg = piano_roll_svg(materials())

        self.assertIn("#60a5fa", svg)
        self.assertIn("#fb923c", svg)
        self.assertIn("Continuation", svg)
        self.assertIn("seed-note", svg)
        self.assertIn("ai-note", svg)

    def test_rule_based_continuation_is_not_colored_like_the_seed(self):
        seed, _ = materials()
        rule_based = MusicalMaterial(
            material_id="rule-based",
            start_bar=1,
            bar_count=1,
            notes=(
                NoteEvent(
                    "rule-note",
                    16,
                    4,
                    62,
                    origin="rule:faithful-variation-v1",
                ),
            ),
        )

        svg = piano_roll_svg((seed, rule_based))

        rule_note_start = svg.index("rule-note")
        rule_rect_start = svg.rfind("<rect", 0, rule_note_start)
        self.assertIn('fill="#fb923c"', svg[rule_rect_start:rule_note_start])


if __name__ == "__main__":
    unittest.main()
