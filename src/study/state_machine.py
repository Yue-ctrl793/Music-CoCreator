"""Headless workflow enforcement for the two study conditions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timezone

from .models import (
    Candidate,
    CandidateScope,
    EventRecord,
    MusicalMaterial,
    StudyCondition,
    StudySession,
    WorkflowState,
)
from .protocol import StudyProtocol


class WorkflowError(RuntimeError):
    pass


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StudyStateMachine:
    def __init__(
        self,
        protocol: StudyProtocol,
        session_id: str,
        condition: StudyCondition | str,
        model_id: str,
        controls: dict[str, str | int | float],
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.protocol = protocol
        expected_controls = set(protocol.shared_controls)
        if set(controls) != expected_controls:
            missing = sorted(expected_controls - set(controls))
            extra = sorted(set(controls) - expected_controls)
            raise ValueError(f"Controls must match the protocol; missing={missing}, extra={extra}")
        condition_id = condition.value if isinstance(condition, StudyCondition) else condition
        protocol.policy_for(condition_id)
        self.session = StudySession(
            session_id=session_id,
            protocol_id=protocol.protocol_id,
            condition=condition_id,
            model_id=model_id,
            controls=dict(controls),
        )
        self._clock = clock

    def allowed_actions(self) -> frozenset[str]:
        actions = {
            WorkflowState.CREATED: {"load_seed"},
            WorkflowState.READY: {
                "request_generation",
                "update_controls",
                "record_context_edit",
            },
            WorkflowState.GENERATING: {"register_candidates"},
            WorkflowState.REVIEWING: {
                "audition_candidate",
                "accept_candidate",
                "reject_candidate",
                "request_regeneration",
            },
            WorkflowState.REFINING: {
                "record_edit",
                "undo",
                "finalize",
                "reopen_last_review",
            },
            WorkflowState.COMPLETED: set(),
        }
        return frozenset(actions[self.session.state])

    def load_seed(self, material: MusicalMaterial) -> EventRecord:
        self._require_state(WorkflowState.CREATED)
        if material.start_bar != 0 or material.bar_count != self.protocol.seed_bars:
            raise WorkflowError(
                f"Seed must start at bar 0 and contain {self.protocol.seed_bars} bars"
            )
        self.protocol.validate_material_region(material)
        before = self.session.state
        self.session.seed_material = material
        self.session.state = WorkflowState.READY
        return self._record("seed_loaded", before, {"material_id": material.material_id})

    def request_generation(self) -> EventRecord:
        self._require_state(WorkflowState.READY)
        before = self.session.state
        self.session.state = WorkflowState.GENERATING
        policy = self.protocol.policy_for(self.session.condition)
        return self._record(
            "generation_requested",
            before,
            {
                "candidate_scope": policy.candidate_scope.value,
                "condition_id": self.session.condition,
                "phrase_index": self._requested_phrase_index(),
                "model_id": self.session.model_id,
                "controls": dict(self.session.controls),
            },
        )

    def update_controls(
        self,
        controls: dict[str, str | int | float],
    ) -> EventRecord:
        """Update steering controls between phrase-generation rounds."""

        self._require_state(WorkflowState.READY)
        expected_controls = set(self.protocol.shared_controls)
        if set(controls) != expected_controls:
            missing = sorted(expected_controls - set(controls))
            extra = sorted(set(controls) - expected_controls)
            raise ValueError(
                f"Controls must match the protocol; missing={missing}, extra={extra}"
            )
        before = self.session.state
        previous = dict(self.session.controls)
        self.session.controls = dict(controls)
        return self._record(
            "controls_updated",
            before,
            {"previous": previous, "controls": dict(controls)},
        )

    def record_context_edit(
        self,
        edit_type: str,
        payload: dict | None = None,
    ) -> EventRecord:
        """Record edits to committed phrases before the next phrase is generated."""

        self._require_state(WorkflowState.READY)
        policy = self.protocol.policy_for(self.session.condition)
        if policy.candidate_scope is not CandidateScope.PHRASE:
            raise WorkflowError("Intermediate edits require a phrase-based condition")
        if self.session.current_phrase_index == 0:
            raise WorkflowError("No committed phrase is available to edit")
        if not edit_type:
            raise WorkflowError("edit_type must not be empty")
        before = self.session.state
        return self._record(
            "composition_edited",
            before,
            {"edit_type": edit_type, "stage": "between_phrases", **(payload or {})},
        )

    def register_candidates(self, candidates: Iterable[Candidate]) -> EventRecord:
        self._require_state(WorkflowState.GENERATING)
        received = list(candidates)
        expected_count = self.protocol.initial_candidates_per_review
        if len(received) != expected_count:
            raise WorkflowError(f"Expected {expected_count} candidates, received {len(received)}")
        if len({candidate.candidate_id for candidate in received}) != len(received):
            raise WorkflowError("Candidate IDs must be unique within a review set")

        for candidate in received:
            self._validate_candidate(candidate)
            if candidate.candidate_id in self.session.candidate_history:
                raise WorkflowError(f"Candidate ID was already used: {candidate.candidate_id}")

        before = self.session.state
        self.session.active_candidates = {
            candidate.candidate_id: candidate for candidate in received
        }
        self.session.candidate_history.update(self.session.active_candidates)
        self.session.rejected_candidate_ids.difference_update(self.session.active_candidates)
        self.session.state = WorkflowState.REVIEWING
        return self._record(
            "candidates_presented",
            before,
            {
                "candidate_ids": [candidate.candidate_id for candidate in received],
                "candidate_scope": received[0].scope.value,
                "phrase_index": self._requested_phrase_index(),
            },
        )

    def audition_candidate(self, candidate_id: str) -> EventRecord:
        self._require_state(WorkflowState.REVIEWING)
        self._active_candidate(candidate_id)
        before = self.session.state
        self.session.auditioned_candidate_ids.add(candidate_id)
        return self._record("candidate_auditioned", before, {"candidate_id": candidate_id})

    def reject_candidate(self, candidate_id: str) -> EventRecord:
        self._require_state(WorkflowState.REVIEWING)
        self._active_candidate(candidate_id)
        before = self.session.state
        self.session.rejected_candidate_ids.add(candidate_id)
        return self._record("candidate_rejected", before, {"candidate_id": candidate_id})

    def request_regeneration(
        self,
        controls: dict[str, str | int | float] | None = None,
    ) -> EventRecord:
        self._require_state(WorkflowState.REVIEWING)
        if self.session.regeneration_requests >= self.protocol.max_regeneration_requests_per_task:
            raise WorkflowError("The provisional regeneration request limit has been reached")
        previous_controls = dict(self.session.controls)
        if controls is not None:
            expected_controls = set(self.protocol.shared_controls)
            if set(controls) != expected_controls:
                missing = sorted(expected_controls - set(controls))
                extra = sorted(set(controls) - expected_controls)
                raise ValueError(
                    f"Controls must match the protocol; missing={missing}, extra={extra}"
                )
            self.session.controls = dict(controls)
        before = self.session.state
        replaced_ids = list(self.session.active_candidates)
        self.session.regeneration_requests += 1
        self.session.active_candidates.clear()
        self.session.state = WorkflowState.GENERATING
        return self._record(
            "regeneration_requested",
            before,
            {
                "replaced_candidate_ids": replaced_ids,
                "regeneration_request_number": self.session.regeneration_requests,
                "budget_enforcement": self.protocol.budget_enforcement,
                "previous_controls": previous_controls,
                "controls": dict(self.session.controls),
            },
        )

    def accept_candidate(self, candidate_id: str) -> EventRecord:
        self._require_state(WorkflowState.REVIEWING)
        candidate = self._active_candidate(candidate_id)
        if candidate_id in self.session.rejected_candidate_ids:
            raise WorkflowError("A rejected candidate cannot be accepted without a new review set")

        before = self.session.state
        self.session.accepted_candidate_ids.append(candidate_id)
        self.session.active_candidates.clear()

        policy = self.protocol.policy_for(self.session.condition)
        if policy.candidate_scope is CandidateScope.FULL_DRAFT:
            self.session.final_continuation = candidate.material
            self.session.current_phrase_index = self.protocol.phrase_count
            self.session.state = WorkflowState.REFINING
        else:
            self.session.current_phrase_index += 1
            if self.session.current_phrase_index < self.protocol.phrase_count:
                self.session.state = WorkflowState.READY
            else:
                self.session.final_continuation = self._assemble_accepted_phrases()
                self.session.state = WorkflowState.REFINING

        return self._record(
            "candidate_accepted",
            before,
            {
                "candidate_id": candidate_id,
                "committed_phrase_count": self.session.current_phrase_index,
            },
        )

    def record_edit(self, edit_type: str, payload: dict | None = None) -> EventRecord:
        self._require_state(WorkflowState.REFINING)
        if not edit_type:
            raise WorkflowError("edit_type must not be empty")
        before = self.session.state
        return self._record(
            "composition_edited",
            before,
            {"edit_type": edit_type, **(payload or {})},
        )

    def undo(self) -> EventRecord:
        self._require_state(WorkflowState.REFINING)
        before = self.session.state
        return self._record("undo_requested", before, {})

    def finalize(self) -> EventRecord:
        self._require_state(WorkflowState.REFINING)
        if self.session.final_continuation is None:
            raise WorkflowError("Cannot finalize without a committed continuation")
        before = self.session.state
        self.session.state = WorkflowState.COMPLETED
        return self._record(
            "session_completed",
            before,
            {"final_material_id": self.session.final_continuation.material_id},
        )

    def reopen_last_review(self) -> EventRecord:
        """Return from the committed result to the most recent candidate set."""

        self._require_state(WorkflowState.REFINING)
        if not self.session.accepted_candidate_ids:
            raise WorkflowError("No accepted candidate is available to reconsider")
        before = self.session.state
        accepted_id = self.session.accepted_candidate_ids.pop()
        accepted = self.session.candidate_history[accepted_id]
        review_candidates = {
            candidate_id: candidate
            for candidate_id, candidate in self.session.candidate_history.items()
            if candidate.generation_id == accepted.generation_id
        }
        if not review_candidates:
            raise WorkflowError("The previous candidate set is no longer available")
        self.session.active_candidates = review_candidates
        self.session.rejected_candidate_ids.difference_update(review_candidates)
        self.session.final_continuation = None
        policy = self.protocol.policy_for(self.session.condition)
        if policy.candidate_scope is CandidateScope.FULL_DRAFT:
            self.session.current_phrase_index = 0
        else:
            self.session.current_phrase_index -= 1
        self.session.state = WorkflowState.REVIEWING
        return self._record(
            "selection_reopened",
            before,
            {"candidate_id": accepted_id, "candidate_ids": list(review_candidates)},
        )

    def _validate_candidate(self, candidate: Candidate) -> None:
        policy = self.protocol.policy_for(self.session.condition)
        if candidate.scope is not policy.candidate_scope:
            raise WorkflowError(
                f"{self.session.condition} requires {policy.candidate_scope.value} candidates"
            )
        if candidate.model_id != self.session.model_id:
            raise WorkflowError("Candidate model_id does not match the study session")
        if candidate.controls != self.session.controls:
            raise WorkflowError("Candidate controls do not match the study session")
        self.protocol.validate_material_region(candidate.material)

        if candidate.scope is CandidateScope.FULL_DRAFT:
            expected_start = self.protocol.seed_bars
            expected_bars = self.protocol.target_bars
        else:
            expected_start = (
                self.protocol.seed_bars
                + self.session.current_phrase_index * self.protocol.phrase_bars
            )
            expected_bars = self.protocol.phrase_bars
            if candidate.phrase_index != self.session.current_phrase_index:
                raise WorkflowError("Phrase candidate does not match the current phrase index")

        if candidate.material.start_bar != expected_start or candidate.material.bar_count != expected_bars:
            raise WorkflowError(
                f"Candidate material must start at bar {expected_start} and span {expected_bars} bars"
            )

    def _assemble_accepted_phrases(self) -> MusicalMaterial:
        candidates = [
            self.session.candidate_history[candidate_id]
            for candidate_id in self.session.accepted_candidate_ids
        ]
        if len(candidates) != self.protocol.phrase_count:
            raise WorkflowError("Cannot assemble continuation before every phrase is committed")
        notes = tuple(note for candidate in candidates for note in candidate.material.notes)
        return MusicalMaterial(
            material_id=f"{self.session.session_id}:committed-continuation",
            start_bar=self.protocol.seed_bars,
            bar_count=self.protocol.target_bars,
            notes=notes,
        )

    def _active_candidate(self, candidate_id: str) -> Candidate:
        try:
            return self.session.active_candidates[candidate_id]
        except KeyError as exc:
            raise WorkflowError(f"Candidate is not active: {candidate_id}") from exc

    def _requested_phrase_index(self) -> int | None:
        policy = self.protocol.policy_for(self.session.condition)
        if policy.candidate_scope is CandidateScope.PHRASE:
            return self.session.current_phrase_index
        return None

    def _require_state(self, expected: WorkflowState) -> None:
        if self.session.state is not expected:
            raise WorkflowError(
                f"Action requires state {expected.value}; current state is {self.session.state.value}"
            )

    def _record(
        self,
        event_type: str,
        state_before: WorkflowState,
        payload: dict,
    ) -> EventRecord:
        self.session.event_sequence += 1
        event = EventRecord(
            schema_version=self.protocol.event_schema_version,
            event_id=f"{self.session.session_id}:{self.session.event_sequence:04d}",
            session_id=self.session.session_id,
            sequence_number=self.session.event_sequence,
            timestamp_utc=self._clock().astimezone(timezone.utc).isoformat(),
            event_type=event_type,
            state_before=state_before,
            state_after=self.session.state,
            payload=payload,
        )
        self.session.events.append(event)
        return event
