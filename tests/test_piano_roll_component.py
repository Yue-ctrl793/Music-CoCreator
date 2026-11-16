from src.study.piano_roll_component import sanitize_piano_roll_notes


def test_sanitizer_discards_stale_notes_after_roll_shrinks() -> None:
    notes = [
        {"id": "inside", "onset": 28, "duration": 8, "pitch": 60, "velocity": 82},
        {"id": "old-bar", "onset": 48, "duration": 4, "pitch": 64, "velocity": 82},
    ]

    sanitized = sanitize_piano_roll_notes(
        notes,
        bars=2,
        steps_per_bar=16,
        min_pitch=48,
        max_pitch=84,
    )

    assert sanitized == [
        {"id": "inside", "onset": 28, "duration": 4, "pitch": 60, "velocity": 82}
    ]


def test_sanitizer_clamps_browser_values_to_editor_limits() -> None:
    notes = [
        {"id": "edge", "onset": -2, "duration": 5, "pitch": 120, "velocity": 300}
    ]

    sanitized = sanitize_piano_roll_notes(
        notes,
        bars=2,
        steps_per_bar=16,
        min_pitch=48,
        max_pitch=84,
    )

    assert sanitized == [
        {"id": "edge", "onset": 0, "duration": 5, "pitch": 84, "velocity": 127}
    ]
