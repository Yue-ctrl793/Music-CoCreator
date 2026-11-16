import json
from types import SimpleNamespace

import pytest

from pocs.melodyt5.llm_learning import (
    DEFAULT_KIMI_MODEL,
    KimiLearningExplainer,
    LearningLLMError,
    build_learning_facts,
)
from pocs.melodyt5.learning import ChordLesson, ProgressionLesson


class FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


class FakeClient:
    def __init__(self, content: str) -> None:
        self.completions = FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def _valid_output() -> str:
    return json.dumps(
        {
            "short_explanation": "A borrowed iv adds contrast before tonic.",
            "why_it_fits": "The verified chord tones support the melody.",
            "what_to_listen_for": "Listen for Ab resolving toward G.",
            "advanced_note": "This is modal mixture from the parallel minor.",
        }
    )


def test_kimi_explainer_requests_grounded_json() -> None:
    client = FakeClient(_valid_output())
    result = KimiLearningExplainer(client=client).explain({"key": "C major"})

    assert result.short_explanation.startswith("A borrowed iv")
    assert client.completions.kwargs["model"] == DEFAULT_KIMI_MODEL
    assert client.completions.kwargs["response_format"] == {"type": "json_object"}
    assert "extra_body" not in client.completions.kwargs
    assert "authoritative" in client.completions.kwargs["messages"][0]["content"]


def test_kimi_k2_disables_thinking() -> None:
    client = FakeClient(_valid_output())
    KimiLearningExplainer(client=client, model="kimi-k2.6").explain(
        {"key": "C major"}
    )

    assert client.completions.kwargs["extra_body"] == {
        "thinking": {"type": "disabled"}
    }


def test_kimi_explainer_rejects_missing_fields() -> None:
    client = FakeClient('{"short_explanation": "Incomplete"}')

    with pytest.raises(LearningLLMError, match="why_it_fits"):
        KimiLearningExplainer(client=client).explain({"key": "C major"})


def test_kimi_explainer_accepts_fenced_json() -> None:
    client = FakeClient(f"```json\n{_valid_output()}\n```")

    result = KimiLearningExplainer(client=client).explain({"key": "C major"})

    assert result.what_to_listen_for.startswith("Listen for Ab")


def test_kimi_explainer_accepts_json_with_brief_wrapper_text() -> None:
    client = FakeClient(f"Here is the requested object:\n{_valid_output()}\nDone.")

    result = KimiLearningExplainer(client=client).explain({"key": "C major"})

    assert result.advanced_note.startswith("This is modal mixture")


def test_build_learning_facts_serializes_rule_lessons() -> None:
    chord = ChordLesson(
        symbol="C",
        roman_numeral="I",
        chord_tones=("C", "E", "G"),
        function_name="Tonic",
        function_explanation="Home",
        sound="Stable",
        common_use="Arrival",
        harmony_source="Diatonic triad",
        melody_fit_score=90,
        melody_explanation="Chord tones",
        movement_explanation="Moves to IV",
        voicing_explanation="Root position",
    )
    progression = ProgressionLesson(
        roman_progression="I – IV",
        harmonic_rhythm="1 chord per bar",
        palette_explanation="Familiar",
        functional_arc="Tonic to predominant",
        cadence_explanation="Open",
        voice_leading_explanation="Smooth",
    )

    facts = build_learning_facts(
        key="C major",
        chord=chord,
        progression=progression,
        learner_level="beginner",
    )

    assert facts["selected_chord"]["roman_numeral"] == "I"
    assert facts["progression"]["roman_progression"] == "I – IV"
