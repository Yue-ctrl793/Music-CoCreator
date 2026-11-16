"""POP909 timing and silence regression cases. No pretrained model required."""
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from scripts.prepare_pop909_m1 import (
    read_grid, read_splits, window_key, prepare_song, deduplicate,
    write_json, write_jsonl, json_scalar, timing_rejection,
)
from scripts.prepare_emopia_melody import section_activity


class Pop909PreparationTests(unittest.TestCase):
    def test_prepare_song_retains_both_sides_of_short_bar(self):
        import pretty_midi
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "001"
            folder.mkdir()
            downs = {0, 4, 8, 12, 16, 18, 22, 26, 30, 34}
            (folder / "beat_midi.txt").write_text("\n".join(
                f"{i*.5} 0 {int(i in downs)}" for i in range(35)))
            (folder / "key_audio.txt").write_text("0 17 C:maj\n")
            midi = pretty_midi.PrettyMIDI(initial_tempo=120)
            midi.time_signature_changes = [pretty_midi.TimeSignature(2, 4, 0)]
            melody = pretty_midi.Instrument(0, name="MELODY")
            for beat in range(34):
                melody.notes.append(pretty_midi.Note(80, (60,62,64,67)[beat%4], beat*.5, (beat+1)*.5))
            midi.instruments.append(melody)
            midi.write(str(folder / "001.mid"))
            args = SimpleNamespace(target_bars=[2,4], stride=2, allow_silent_bars=False,
                                   max_overlap_beats=.25, max_offgrid_fraction=.2,
                                   max_mean_error=.04, min_key_adherence=.9)
            rows, audit = prepare_song(folder, "train", args)
            self.assertEqual([r["source_window_seconds"] for r in rows], [[0,8],[9,17]])
            self.assertEqual([r["start_bar_in_source"] for r in rows], [0,5])
            self.assertEqual([r["source_start_beat_offset"] for r in rows], [0,18])
            self.assertEqual(rows[1]["source_notes"][0]["onset_step"], 0)
            self.assertEqual(rows[1]["source_notes"][0]["pitch"], 64)
            self.assertEqual(audit["annotated_bar_beat_counts"], {4:8, 2:1})

    def test_windows_restart_after_irregular_bar_without_splicing(self):
        import pretty_midi
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "beat_midi.txt"
            downs = {0, 4, 8, 12, 16, 18, 22, 26, 30, 34}
            path.write_text("\n".join(f"{i*.5} 0 {int(i in downs)}" for i in range(35)))
            grid = read_grid(path)
            self.assertEqual(grid.bars, 8)
            self.assertEqual(list(grid.windows(4, 2)), [(0, 0), (5, 18)])
            self.assertEqual(list(grid.windows(6, 2)), [])
            midi = pretty_midi.PrettyMIDI(initial_tempo=120)
            midi.time_signature_changes = [pretty_midi.TimeSignature(2, 4, 0)]
            self.assertIsNone(timing_rejection(midi, grid, 0, 4))
            midi.time_signature_changes.append(pretty_midi.TimeSignature(3, 4, 9))
            self.assertIsNone(timing_rejection(midi, grid, 0, 4))
            self.assertEqual(timing_rejection(midi, grid, 18, 4), "unsupported_meter_in_window")
            midi.time_signature_changes = []
            wrong_tempo = pretty_midi.PrettyMIDI(initial_tempo=60)
            self.assertEqual(timing_rejection(wrong_tempo, grid, 0, 4), "annotation_midi_beat_mismatch")

    def test_numpy_audit_values_remain_json_numbers_and_booleans(self):
        import numpy as np
        # Reproduce the original route: summing NumPy comparison results.
        trimmed = sum(v > 0 for v in (np.float64(.2), np.float64(0)))
        row = {"song_id": "001", "notes_trimmed": trimmed,
               "quality": {"error": np.float32(.125), "kept": np.bool_(True)},
               "values": [np.int32(2), np.uint64(3)]}
        expected = {"song_id": "001", "notes_trimmed": 1,
                    "quality": {"error": .125, "kept": True}, "values": [2, 3]}
        with tempfile.TemporaryDirectory() as d:
            report, audit = Path(d) / "summary.json", Path(d) / "audit.jsonl"
            write_json(report, row)
            write_jsonl(audit, [row, {"notes_trimmed": np.int64(0)}])
            self.assertEqual(json.loads(report.read_text()), expected)
            lines = [json.loads(line) for line in audit.read_text().splitlines()]
            self.assertEqual(lines, [expected, {"notes_trimmed": 0}])
            self.assertIs(type(lines[0]["notes_trimmed"]), int)
            self.assertIs(type(lines[0]["quality"]["kept"]), bool)

    def test_json_does_not_silently_stringify_unknown_objects(self):
        with self.assertRaises(TypeError):
            json.dumps({"invalid": object()}, default=json_scalar)

    def test_third_column_is_downbeat_and_offset_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "beat_midi.txt"
            path.write_text("\n".join(f"{.055 + i * .5} {int(i % 2 == 0)} {int(i % 4 == 0)}" for i in range(9)))
            grid = read_grid(path)
            self.assertEqual(grid.bars, 2)
            self.assertAlmostEqual(grid.bar_time(1), 2.055)
            self.assertAlmostEqual(grid.to_beat(.305), .5)

    def test_tempo_change_uses_each_beat(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "beat_midi.txt"
            times = [0, .5, 1, 1.5, 2, 3, 4, 5, 6]
            path.write_text("\n".join(f"{t} 0 {int(i % 4 == 0)}" for i, t in enumerate(times)))
            grid = read_grid(path)
            self.assertAlmostEqual(grid.to_beat(2.5), 4.5)

    def test_three_four_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "beat_midi.txt"
            path.write_text("\n".join(f"{i * .5} 0 {int(i % 3 == 0)}" for i in range(10)))
            with self.assertRaises(ValueError):
                read_grid(path)

    def test_sustained_note_is_not_an_empty_bar(self):
        activity = section_activity([{"onset": 0, "end": 32}], 0, 2)
        self.assertEqual(activity["silent_bars"], 0)
        self.assertEqual(activity["sounding_coverage"], 1)

    def test_key_change_and_annotation_gap_are_not_bridged(self):
        keys = [(0, 4, "C major"), (4, 10, "G major")]
        self.assertEqual(window_key(keys, 0, 4), "C major")
        self.assertIsNone(window_key(keys, 2, 6))
        self.assertIsNone(window_key(keys, -1, 2))

    def test_split_conflicts_fail_instead_of_reshuffling(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "splits.csv"
            path.write_text("song_id,split\n001,train\n001,test\n")
            with self.assertRaises(ValueError):
                read_splits(path, ["001"])

    def test_cross_split_content_duplicates_are_all_removed(self):
        rows = [{"id": "a", "split": "train", "content_sha256": "same"},
                {"id": "b", "split": "test", "content_sha256": "same"}]
        kept, stats = deduplicate(rows)
        self.assertEqual(kept, [])
        self.assertEqual(stats["cross_split_duplicate_windows_removed"], 2)

    def test_silent_bar_excludes_windows_without_splicing_music(self):
        import pretty_midi
        from music21 import converter
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "001"
            folder.mkdir()
            (folder / "beat_midi.txt").write_text("\n".join(
                f"{i * .5} {int(i % 2 == 0)} {int(i % 4 == 0)}" for i in range(33)))
            (folder / "key_audio.txt").write_text("0 16 C:maj\n")
            midi = pretty_midi.PrettyMIDI(initial_tempo=120)
            melody = pretty_midi.Instrument(0, name="MELODY")
            for bar in (1, 2, 4, 5, 6, 7):
                for beat, pitch in enumerate((60, 62, 64, 67)):
                    start = bar * 2 + beat * .5
                    melody.notes.append(pretty_midi.Note(80, pitch, start, start + .5))
            midi.instruments.append(melody)
            midi.write(str(folder / "001.mid"))
            args = SimpleNamespace(target_bars=[2], stride=1, allow_silent_bars=False,
                                   max_overlap_beats=.25, max_offgrid_fraction=.2,
                                   max_mean_error=.04, min_key_adherence=.9)
            rows, audit = prepare_song(folder, "train", args)
            self.assertEqual(audit["leading_empty_bars_skipped"], 1)
            self.assertEqual([r["start_bar_in_source"] for r in rows], [4])
            self.assertGreater(audit["window_rejections_nonexclusive"]["full_silent_bar"], 0)
            row = rows[0]
            score = converter.parseData("X:1\n" + row["seed_abc"] + row["target_abc"], format="abc")
            actual = [(round(n.offset * 4), round(n.quarterLength * 4), n.pitch.midi)
                      for n in score.stripTies().flatten().notes]
            expected = [(n["onset_step"], n["duration_steps"], n["pitch"]) for n in row["notes"]]
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
