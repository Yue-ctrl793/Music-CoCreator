"""Loading and validation for the provisional study protocol."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .models import CandidateScope, MusicalMaterial, StudyCondition


@dataclass(frozen=True)
class GridConfig:
    beats_per_bar: int
    steps_per_beat: int

    @property
    def steps_per_bar(self) -> int:
        return self.beats_per_bar * self.steps_per_beat


@dataclass(frozen=True)
class ConditionPolicy:
    candidate_scope: CandidateScope
    intervention_policy: str


@dataclass(frozen=True)
class StudyProtocol:
    schema_version: int
    protocol_id: str
    status: str
    seed_bars: int
    target_bars: int
    phrase_bars: int
    grid: GridConfig
    initial_candidates_per_review: int
    max_regeneration_requests_per_task: int
    budget_enforcement: str
    shared_controls: tuple[str, ...]
    conditions: dict[str, ConditionPolicy]
    event_schema_version: int
    anonymous_session_ids: bool
    logging_persistence: str
    unresolved_design_decisions: tuple[str, ...]

    @property
    def phrase_count(self) -> int:
        return self.target_bars // self.phrase_bars

    def policy_for(self, condition: StudyCondition | str) -> ConditionPolicy:
        condition_id = condition.value if isinstance(condition, StudyCondition) else condition
        try:
            return self.conditions[condition_id]
        except KeyError as exc:
            raise ValueError(f"Protocol does not define condition: {condition_id}") from exc

    def validate(self) -> None:
        if self.schema_version <= 0 or self.event_schema_version <= 0:
            raise ValueError("Schema versions must be positive")
        if not self.protocol_id:
            raise ValueError("protocol_id must not be empty")
        if min(self.seed_bars, self.target_bars, self.phrase_bars) <= 0:
            raise ValueError("Bar counts must be positive")
        if self.target_bars % self.phrase_bars != 0:
            raise ValueError("target_bars must divide evenly into phrase_bars")
        if self.grid.beats_per_bar <= 0 or self.grid.steps_per_beat <= 0:
            raise ValueError("Grid values must be positive")
        if self.initial_candidates_per_review <= 0:
            raise ValueError("initial_candidates_per_review must be positive")
        if self.max_regeneration_requests_per_task < 0:
            raise ValueError("max_regeneration_requests_per_task must be non-negative")
        if not self.anonymous_session_ids:
            raise ValueError("P0 protocol requires anonymous session IDs")
        if not self.conditions:
            raise ValueError("Protocol must define at least one study condition")
        for condition_id, policy in self.conditions.items():
            if not condition_id:
                raise ValueError("Condition IDs must not be empty")
            if not policy.intervention_policy:
                raise ValueError(f"Condition {condition_id} requires an intervention policy")

    def validate_material_region(self, material: MusicalMaterial) -> None:
        start_step = material.start_bar * self.grid.steps_per_bar
        end_step = (material.start_bar + material.bar_count) * self.grid.steps_per_bar
        for note in material.notes:
            if not start_step <= note.onset_step < end_step:
                raise ValueError(
                    f"Note {note.note_id} onset is outside material {material.material_id}"
                )
            if note.onset_step + note.duration_steps > end_step:
                raise ValueError(
                    f"Note {note.note_id} extends beyond material {material.material_id}"
                )


def _condition_policies(raw: dict[str, Any]) -> dict[str, ConditionPolicy]:
    policies: dict[str, ConditionPolicy] = {}
    for condition_name, policy in raw.items():
        policies[str(condition_name)] = ConditionPolicy(
            candidate_scope=CandidateScope(policy["candidate_scope"]),
            intervention_policy=str(policy["intervention_policy"]),
        )
    return policies


def load_study_protocol(path: str | Path) -> StudyProtocol:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    task = raw["task"]
    generation = raw["generation"]
    logging = raw["logging"]
    protocol = StudyProtocol(
        schema_version=int(raw["schema_version"]),
        protocol_id=str(raw["protocol_id"]),
        status=str(raw["status"]),
        seed_bars=int(task["seed_bars"]),
        target_bars=int(task["target_bars"]),
        phrase_bars=int(task["phrase_bars"]),
        grid=GridConfig(
            beats_per_bar=int(task["grid"]["beats_per_bar"]),
            steps_per_beat=int(task["grid"]["steps_per_beat"]),
        ),
        initial_candidates_per_review=int(generation["initial_candidates_per_review"]),
        max_regeneration_requests_per_task=int(generation["max_regeneration_requests_per_task"]),
        budget_enforcement=str(generation["budget_enforcement"]),
        shared_controls=tuple(str(item) for item in generation["shared_controls"]),
        conditions=_condition_policies(raw["conditions"]),
        event_schema_version=int(logging["event_schema_version"]),
        anonymous_session_ids=bool(logging["anonymous_session_ids"]),
        logging_persistence=str(logging["persistence"]),
        unresolved_design_decisions=tuple(str(item) for item in raw["unresolved_design_decisions"]),
    )
    protocol.validate()
    return protocol
