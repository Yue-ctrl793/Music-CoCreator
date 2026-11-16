"""Dataset-independent study workflow primitives."""

from .generation import (
    ContinuationModelAdapter,
    GenerationBatch,
    GenerationRequest,
    StudyGenerationService,
)
from .models import (
    Candidate,
    CandidateScope,
    EventRecord,
    MusicalMaterial,
    NoteEvent,
    StudyCondition,
    StudySession,
    WorkflowState,
)
from .protocol import StudyProtocol, load_study_protocol
from .monophony import is_monophonic, make_monophonic
from .state_machine import StudyStateMachine, WorkflowError

__all__ = [
    "Candidate",
    "CandidateScope",
    "ContinuationModelAdapter",
    "EventRecord",
    "GenerationBatch",
    "GenerationRequest",
    "MusicalMaterial",
    "NoteEvent",
    "StudyCondition",
    "StudyGenerationService",
    "StudyProtocol",
    "StudySession",
    "StudyStateMachine",
    "WorkflowError",
    "WorkflowState",
    "is_monophonic",
    "load_study_protocol",
    "make_monophonic",
]
