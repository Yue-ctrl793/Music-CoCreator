from __future__ import annotations

from pocs.melodyt5.abc_codec import build_harmonization_prompt
from pocs.melodyt5.harmonization_adapter import (
    MelodyT5HarmonizationAdapter,
    MelodyT5HarmonizationSettings,
    extract_slot_chords,
)
from pocs.melodyt5.harmonizer import harmony_candidate_from_symbols
from src.study.models import MusicalMaterial, NoteEvent


def _melody() -> MusicalMaterial:
    return MusicalMaterial(
        material_id="seed",
        start_bar=0,
        bar_count=2,
        notes=(
            NoteEvent("c", 0, 4, 60),
            NoteEvent("d", 4, 4, 62),
            NoteEvent("e", 8, 8, 64),
            NoteEvent("g", 16, 8, 67),
            NoteEvent("c2", 24, 8, 72),
        ),
    )


def _abc(symbols: tuple[str, str, str, str]) -> str:
    return (
        "X:1\nL:1/16\nM:4/4\nK:C\n"
        f'|"{symbols[0]}" C4 D4 "{symbols[1]}" E8 '
        f'|"{symbols[2]}" G8 "{symbols[3]}" c8 |\n'
    )


def _abc_four_bars(symbols: tuple[str, ...]) -> str:
    bars = []
    for index in range(0, 8, 2):
        bars.append(f'"{symbols[index]}" C8 "{symbols[index + 1]}" G8')
    return "X:1\nL:1/16\nM:4/4\nK:C\n|" + " |".join(bars) + " |\n"


class _FakeRuntime:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, object]] = []

    def generate(self, prompt: str, **kwargs: object) -> str:
        self.calls.append({"prompt": prompt, **kwargs})
        return self.outputs.pop(0)


def test_harmonization_prompt_uses_named_task_without_decoder_prefix() -> None:
    prompt = build_harmonization_prompt(_melody(), key="C major")

    assert prompt.startswith("%%input\n%%harmonization\n")
    assert "%%output" not in prompt
    assert "K:C" in prompt


def test_free_harmonic_rhythm_is_reduced_to_fixed_ui_slots() -> None:
    abc = (
        'X:1\nL:1/16\nM:4/4\nK:C\n|"C" C4 "Am" D4 E8 '
        '|"F" G4 A4 "G7" B8 |\n'
    )

    assert extract_slot_chords(abc, bar_count=2, chords_per_bar=2) == (
        "C", "Am", "F", "G7"
    )


def test_model_symbols_support_sevenths_and_slash_inversions() -> None:
    candidate = harmony_candidate_from_symbols(
        _melody(),
        ("C/E", "Am7", "Dm7", "G7/B"),
        key="C major",
        chords_per_bar=2,
        candidate_id="model-harmony",
    )

    assert candidate.source == "melodyt5"
    assert candidate.chords[0].midi_pitches[0] % 12 == 4
    assert candidate.chords[-1].midi_pitches[0] % 12 == 11
    assert candidate.components["melody_fit"] >= 0


def test_adapter_samples_distinct_outputs_and_rule_reranks_them() -> None:
    runtime = _FakeRuntime(
        [
            _abc(("C", "Am", "F", "G7")),
            _abc(("C/E", "F", "G7", "C")),
            _abc(("Am7", "Dm7", "G7", "Cmaj7")),
        ]
    )
    adapter = MelodyT5HarmonizationAdapter(
        MelodyT5HarmonizationSettings(pool_multiplier=1, max_attempt_multiplier=1),
        runtime=runtime,
    )

    candidates = adapter.generate(_melody(), key="C major", candidate_count=3)

    assert len(candidates) == 3
    assert all(candidate.source == "melodyt5" for candidate in candidates)
    assert all(call["task"] == "harmonization" for call in runtime.calls)
    assert [candidate.overall for candidate in candidates] == sorted(
        (candidate.overall for candidate in candidates), reverse=True
    )


def test_model_harmonization_preserves_a_one_chord_prefix_then_uses_two() -> None:
    locked = harmony_candidate_from_symbols(
        _melody(),
        ("C", "G7"),
        key="C major",
        chords_per_bar=1,
        candidate_id="locked",
    )
    extended = MusicalMaterial(
        material_id="extended",
        start_bar=0,
        bar_count=4,
        notes=tuple(
            list(_melody().notes)
            + [NoteEvent("later-c", 32, 16, 60), NoteEvent("later-g", 48, 16, 67)]
        ),
    )
    runtime = _FakeRuntime(
        [_abc_four_bars(("Am", "F", "Dm", "G7", "C", "Am", "F", "G7"))]
    )
    adapter = MelodyT5HarmonizationAdapter(
        MelodyT5HarmonizationSettings(pool_multiplier=1, max_attempt_multiplier=1),
        runtime=runtime,
    )

    candidate = adapter.generate(
        extended,
        key="C major",
        chords_per_bar=2,
        candidate_count=1,
        locked_chords=locked.chords,
    )[0]

    assert candidate.chords[:2] == locked.chords
    assert [(chord.start_step, chord.duration_steps) for chord in candidate.chords] == [
        (0, 16),
        (16, 16),
        (32, 8),
        (40, 8),
        (48, 8),
        (56, 8),
    ]
