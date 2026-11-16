"""Canonical research objects that do not depend on a model or dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StudyCondition(str, Enum):
    FULL_DRAFT_FIRST = "full_draft_first"
    PHRASE_INTERLEAVED = "phrase_interleaved"


class WorkflowState(str, Enum):
    CREATED = "created"
    READY = "ready"
    GENERATING = "generating"
    REVIEWING = "reviewing"
    REFINING = "refining"
    COMPLETED = "completed"


class CandidateScope(str, Enum):
    PHRASE = "phrase"
    FULL_DRAFT = "full_draft"


@dataclass(frozen=True)
class NoteEvent:
    """One quantized MIDI note on the composition-wide study grid."""

    note_id: str
    onset_step: int
    duration_steps: int
    pitch: int
    velocity: int = 80
    origin: str = "unknown"

    def __post_init__(self) -> None:
        if not self.note_id:
            raise ValueError("note_id must not be empty")
        if self.onset_step < 0:
            raise ValueError("onset_step must be non-negative")
        if self.duration_steps <= 0:
            raise ValueError("duration_steps must be positive")
        if not 0 <= self.pitch <= 127:
            raise ValueError("pitch must be a MIDI value from 0 to 127")
        if not 1 <= self.velocity <= 127:
            raise ValueError("velocity must be from 1 to 127")


@dataclass(frozen=True)
class MusicalMaterial:
    """A contiguous bar region and its notes in composition-wide coordinates."""

    material_id: str
    start_bar: int
    bar_count: int
    notes: tuple[NoteEvent, ...]

    def __post_init__(self) -> None:
        if not self.material_id:
            raise ValueError("material_id must not be empty")
        if self.start_bar < 0:
            raise ValueError("start_bar must be non-negative")
        if self.bar_count <= 0:
            raise ValueError("bar_count must be positive")
        note_ids = [note.note_id for note in self.notes]
        if len(note_ids) != len(set(note_ids)):
            raise ValueError("note_id values must be unique within one material")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    generation_id: str
    scope: CandidateScope
    material: MusicalMaterial
    model_id: str
    sampling_seed: int
    controls: dict[str, str | int | float]
    phrase_index: int | None = None
    model_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.generation_id or not self.model_id:
            raise ValueError("candidate, generation, and model IDs must not be empty")
        if self.scope is CandidateScope.PHRASE and self.phrase_index is None:
            raise ValueError("phrase candidates require phrase_index")
        if self.scope is CandidateScope.FULL_DRAFT and self.phrase_index is not None:
            raise ValueError("full-draft candidates must not set phrase_index")


@dataclass(frozen=True)
class EventRecord:
    schema_version: int
    event_id: str
    session_id: str
    sequence_number: int
    timestamp_utc: str
    event_type: str
    state_before: WorkflowState
    state_after: WorkflowState
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "session_id": self.session_id,
            "sequence_number": self.sequence_number,
            "timestamp_utc": self.timestamp_utc,
            "event_type": self.event_type,
            "state_before": self.state_before.value,
            "state_after": self.state_after.value,
            "payload": self.payload,
        }


@dataclass
class StudySession:
    session_id: str
    protocol_id: str
    condition: str
    model_id: str
    controls: dict[str, str | int | float]
    state: WorkflowState = WorkflowState.CREATED
    seed_material: MusicalMaterial | None = None
    current_phrase_index: int = 0
    active_candidates: dict[str, Candidate] = field(default_factory=dict)
    candidate_history: dict[str, Candidate] = field(default_factory=dict)
    auditioned_candidate_ids: set[str] = field(default_factory=set)
    rejected_candidate_ids: set[str] = field(default_factory=set)
    accepted_candidate_ids: list[str] = field(default_factory=list)
    final_continuation: MusicalMaterial | None = None
    regeneration_requests: int = 0
    event_sequence: int = 0
    events: list[EventRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be an anonymous non-empty identifier")
        if not self.protocol_id:
            raise ValueError("protocol_id must not be empty")
        if not self.model_id:
            raise ValueError("model_id must not be empty")
