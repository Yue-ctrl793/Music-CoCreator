import json
from types import SimpleNamespace

from pocs.melodyt5.preference_judge import (
    PreferenceJudge,
    build_pair_payload,
    evidence_measurements,
    system_prompt,
)
from scripts.judge_melodyt5_preference_pool import consolidate_pair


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


def valid_response(preferred: str = "A") -> str:
    return json.dumps(
        {
            "preferred": preferred,
            "a_acceptable": True,
            "b_acceptable": False,
            "confidence": 0.8,
            "summary": "A develops the seed more coherently.",
            "metric_evidence": ["A has stronger motif continuity."],
            "additional_observations": ["A shapes the repeated contour into a phrase."],
            "limitations": ["Symbolic notation does not represent performance expression."],
        }
    )


def test_evidence_removes_existing_aggregate_score_and_weights() -> None:
    evidence = evidence_measurements(
        {
            "continuity_overall": 0.99,
            "notes_per_bar": 4.0,
            "key_adherence": 1.0,
            "continuity_components": {
                "motif_similarity": 0.5,
                "rhythm_similarity": 0.7,
            },
            "weights": {"motif_similarity": 1.0},
        }
    )

    assert evidence == {
        "notes_per_bar": 4.0,
        "key_adherence": 1.0,
        "motif_similarity": 0.5,
        "rhythm_similarity": 0.7,
    }


def test_payload_reuses_metrics_without_aggregate_rank() -> None:
    request = {
        "seed_id": "seed_001",
        "seed_abc": "K:C\nC4|",
        "source_key": "C major",
        "model_key": "C major",
        "seed_bars": 1,
        "target_bars": 1,
    }
    candidate = {
        "candidate_id": "candidate_a",
        "generated_full_abc": "K:C\nC4|D4|",
        "measurements": {
            "continuity_overall": 0.9,
            "continuity_components": {"motif_similarity": 0.6},
        },
    }
    payload = build_pair_payload(
        request,
        candidate,
        {**candidate, "candidate_id": "candidate_b"},
    )

    assert "continuity_overall" not in json.dumps(payload)
    assert payload["candidate_a"]["computed_evidence"]["motif_similarity"] == 0.6


def test_judge_allows_abc_grounded_observations_beyond_metrics() -> None:
    client = FakeClient(valid_response())
    judge = PreferenceJudge(client=client)
    decision = judge.compare({"seed_id": "seed_001"})

    assert decision.preferred == "A"
    assert decision.additional_observations
    prompt = client.completions.kwargs["messages"][0]["content"]
    assert "qualitative musical observations" in prompt
    assert "concrete ABC pattern" in prompt
    assert client.completions.kwargs["temperature"] == 0.0


def test_prompt_treats_metrics_as_evidence_not_fixed_weights() -> None:
    prompt = system_prompt()
    assert "supporting evidence, not a fixed weighted score" in prompt
    assert "Do not invent metric values or notes" in prompt


def test_swapped_consistent_calls_create_preference_pair() -> None:
    calls = [
        {
            "seed_id": "seed_001",
            "a_id": "candidate_01",
            "b_id": "candidate_02",
            "decision": json.loads(valid_response("A")),
        },
        {
            "seed_id": "seed_001",
            "a_id": "candidate_02",
            "b_id": "candidate_01",
            "decision": {
                **json.loads(valid_response("B")),
                "a_acceptable": False,
                "b_acceptable": True,
            },
        },
    ]
    result = consolidate_pair(
        "pair_001",
        calls,
        min_confidence=0.65,
        swap_order=True,
    )

    assert result["preference_consistent"] is True
    assert result["preferred_candidate_id"] == "candidate_01"
    assert result["rejected_candidate_id"] == "candidate_02"
    assert result["eligible_for_preference_training"] is True
