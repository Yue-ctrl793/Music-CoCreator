"""Model-neutral generation boundary for the study workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .models import Candidate, CandidateScope, EventRecord, MusicalMaterial, WorkflowState
from .state_machine import StudyStateMachine, WorkflowError


@dataclass(frozen=True)
class GenerationRequest:
    """Canonical request passed to any local, pretrained, or remote model adapter."""

    request_id: str
    session_id: str
    protocol_id: str
    condition_id: str
    model_id: str
    candidate_scope: CandidateScope
    phrase_index: int | None
    context_materials: tuple[MusicalMaterial, ...]
    target_start_bar: int
    target_bar_count: int
    beats_per_bar: int
    steps_per_beat: int
    candidate_count: int
    controls: dict[str, str | int | float]
    regeneration_request_number: int
    is_final_segment: bool = False

    def __post_init__(self) -> None:
        identifiers = (
            self.request_id,
            self.session_id,
            self.protocol_id,
            self.condition_id,
            self.model_id,
        )
        if not all(identifiers):
            raise ValueError("Generation request identifiers must not be empty")
        if not self.context_materials:
            raise ValueError("Generation requests require at least the seed context")
        if self.target_start_bar < 0 or self.target_bar_count <= 0:
            raise ValueError("Generation target region must be positive")
        if self.beats_per_bar <= 0 or self.steps_per_beat <= 0:
            raise ValueError("Generation grid values must be positive")
        if self.candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        if self.regeneration_request_number < 0:
            raise ValueError("regeneration_request_number must be non-negative")
        if self.candidate_scope is CandidateScope.PHRASE and self.phrase_index is None:
            raise ValueError("Phrase generation requests require phrase_index")
        if self.candidate_scope is CandidateScope.FULL_DRAFT and self.phrase_index is not None:
            raise ValueError("Full-draft requests must not set phrase_index")


class ContinuationModelAdapter(Protocol):
    """Interface implemented once for each selected generation model."""

    @property
    def model_id(self) -> str:
        ...

    def generate(self, request: GenerationRequest) -> Sequence[Candidate]:
        ...


@dataclass(frozen=True)
class GenerationBatch:
    request: GenerationRequest
    candidates: tuple[Candidate, ...]
    presentation_event: EventRecord


class StudyGenerationService:
    """Build requests, call an adapter, and return candidates to the state machine."""

    def __init__(self, adapter: ContinuationModelAdapter) -> None:
        self.adapter = adapter

    def build_request(self, machine: StudyStateMachine) -> GenerationRequest:
        session = machine.session
        protocol = machine.protocol
        if session.state is not WorkflowState.GENERATING:
            raise WorkflowError("A generation request can only be built in generating state")
        if session.seed_material is None:
            raise WorkflowError("A generation request requires seed material")
        if self.adapter.model_id != session.model_id:
            raise WorkflowError("The selected adapter does not match the session model_id")

        policy = protocol.policy_for(session.condition)
        if policy.candidate_scope is CandidateScope.FULL_DRAFT:
            phrase_index = None
            target_start_bar = protocol.seed_bars
            target_bar_count = protocol.target_bars
            accepted_context: list[MusicalMaterial] = []
            is_final_segment = True
        else:
            phrase_index = session.current_phrase_index
            target_start_bar = protocol.seed_bars + phrase_index * protocol.phrase_bars
            target_bar_count = protocol.phrase_bars
            accepted_context = [
                session.candidate_history[candidate_id].material
                for candidate_id in session.accepted_candidate_ids
            ]
            is_final_segment = phrase_index == protocol.phrase_count - 1

        generation_round = sum(
            event.event_type in {"generation_requested", "regeneration_requested"}
            for event in session.events
        )
        return GenerationRequest(
            request_id=f"{session.session_id}:generation:{generation_round:02d}",
            session_id=session.session_id,
            protocol_id=session.protocol_id,
            condition_id=session.condition,
            model_id=session.model_id,
            candidate_scope=policy.candidate_scope,
            phrase_index=phrase_index,
            context_materials=(session.seed_material, *accepted_context),
            target_start_bar=target_start_bar,
            target_bar_count=target_bar_count,
            beats_per_bar=protocol.grid.beats_per_bar,
            steps_per_beat=protocol.grid.steps_per_beat,
            candidate_count=protocol.initial_candidates_per_review,
            controls=dict(session.controls),
            regeneration_request_number=session.regeneration_requests,
            is_final_segment=is_final_segment,
        )

    def generate_and_register(self, machine: StudyStateMachine) -> GenerationBatch:
        request = self.build_request(machine)
        candidates = tuple(self.adapter.generate(request))
        event = machine.register_candidates(candidates)
        return GenerationBatch(
            request=request,
            candidates=candidates,
            presentation_event=event,
        )
