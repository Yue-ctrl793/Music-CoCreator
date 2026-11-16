from io import BytesIO

import mido

from pocs.melodyt5.midi_seed import parse_midi_seed_tracks
from src.study.monophony import is_monophonic


def _midi_bytes() -> bytes:
    midi = mido.MidiFile(ticks_per_beat=480)
    melody = mido.MidiTrack()
    melody.append(mido.MetaMessage("track_name", name="Lead", time=0))
    melody.append(mido.Message("note_on", note=64, velocity=90, time=240))
    melody.append(mido.Message("note_off", note=64, velocity=0, time=480))
    melody.append(mido.Message("note_on", note=67, velocity=84, time=0))
    melody.append(mido.Message("note_off", note=67, velocity=0, time=480))
    midi.tracks.append(melody)
    output = BytesIO()
    midi.save(file=output)
    return output.getvalue()


def test_midi_import_quantizes_shifts_and_labels_track() -> None:
    tracks = parse_midi_seed_tracks(_midi_bytes())

    assert len(tracks) == 1
    assert tracks[0].label == "Lead · 2 notes"
    assert [note.onset_step for note in tracks[0].material.notes] == [0, 4]
    assert [note.duration_steps for note in tracks[0].material.notes] == [4, 4]
    assert tracks[0].material.bar_count == 1
    assert is_monophonic(tracks[0].material.notes)


def test_midi_import_uses_the_uploaded_track_length() -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    melody = mido.MidiTrack()
    melody.append(mido.Message("note_on", note=60, velocity=90, time=0))
    melody.append(mido.Message("note_off", note=60, velocity=0, time=480))
    melody.append(mido.Message("note_on", note=67, velocity=90, time=3360))
    melody.append(mido.Message("note_off", note=67, velocity=0, time=480))
    midi.tracks.append(melody)
    output = BytesIO()
    midi.save(file=output)

    track = parse_midi_seed_tracks(output.getvalue())[0]

    assert track.material.bar_count == 3
    assert [note.onset_step for note in track.material.notes] == [0, 32]


def test_midi_import_rejects_empty_file() -> None:
    try:
        parse_midi_seed_tracks(b"")
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    else:
        raise AssertionError("Expected an empty MIDI file to be rejected")
