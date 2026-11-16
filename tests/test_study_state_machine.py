from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import unittest

from src.study import (
    Candidate,
    CandidateScope,
    MusicalMaterial,
    NoteEvent,
    StudyCondition,
    StudyStateMachine,
    WorkflowError,
    WorkflowState,
    load_study_protocol,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = PROJECT_ROOT / "configs/study_protocol_v0_1.json"
FIXED_TIME = datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc)
MODEL_ID = "baseline-test-model"
CONTROLS = {
    "density": "MED",
    "register": "MED",
    "pitch_range": "MED",
    "rhythmic_activity": "MED",
    "creativity": "MED",
}


def material(material_id: str, start_bar: int, bar_count: int) -> MusicalMaterial:
    onset = start_bar * 16
    return MusicalMaterial(
        material_id=material_id,
        start_bar=start_bar,
        bar_count=bar_count,
        notes=(
            NoteEvent(
                note_id=f"{material_id}:note-1",
                onset_step=onset,
                duration_steps=4,
                pitch=60 + start_bar,
                velocity=80,
                origin="test",
            ),
        ),
    )


def candidates(
    prefix: str,
    scope: CandidateScope,
    start_bar: int,
    bar_count: int,
    phrase_index: int | None,
    controls: dict[str, str] | None = None,
) -> list[Candidate]:
    return [
        Candidate(
            candidate_id=f"{prefix}-{index}",
            generation_id=f"generation-{prefix}",
            scope=scope,
            material=material(f"material-{prefix}-{index}", start_bar, bar_count),
            model_id=MODEL_ID,
            sampling_seed=40 + index,
            controls=dict(controls or CONTROLS),
            phrase_index=phrase_index,
        )
        for index in range(1, 4)
    ]


class StudyStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = load_study_protocol(PROTOCOL_PATH)
        self.seed = material("seed", start_bar=0, bar_count=4)
        self.clock = lambda: FIXED_TIME

    def test_protocol_is_explicitly_provisional(self) -> None:
        self.assertEqual(self.protocol.status, "provisional")
        self.assertEqual(self.protocol.phrase_count, 2)
        self.assertTrue(self.protocol.unresolved_design_decisions)
        self.assertIn("not_for_data_collection", self.protocol.budget_enforcement)
        self.assertEqual(
            self.protocol.conditions["full_draft_first"].candidate_scope,
            CandidateScope.FULL_DRAFT,
        )
        self.assertEqual(
            self.protocol.conditions["phrase_interleaved"].candidate_scope,
            CandidateScope.PHRASE,
        )

    def test_phrase_interleaved_commits_each_phrase_before_next_generation(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-a",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        first = candidates("p0", CandidateScope.PHRASE, 4, 4, phrase_index=0)
        machine.register_candidates(first)
        machine.audition_candidate("p0-1")
        machine.accept_candidate("p0-1")

        self.assertEqual(machine.session.state, WorkflowState.READY)
        self.assertEqual(machine.session.current_phrase_index, 1)

        machine.request_generation()
        second = candidates("p1", CandidateScope.PHRASE, 8, 4, phrase_index=1)
        machine.register_candidates(second)
        machine.accept_candidate("p1-2")

        self.assertEqual(machine.session.state, WorkflowState.REFINING)
        self.assertEqual(machine.session.final_continuation.start_bar, 4)
        self.assertEqual(machine.session.final_continuation.bar_count, 8)
        machine.finalize()
        self.assertEqual(machine.session.state, WorkflowState.COMPLETED)

    def test_phrase_controls_can_change_between_generation_rounds(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-controls",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        updated = {**CONTROLS, "creativity": "HIGH"}

        event = machine.update_controls(updated)

        self.assertEqual(machine.session.controls, updated)
        self.assertEqual(event.event_type, "controls_updated")
        self.assertEqual(event.payload["previous"], CONTROLS)

    def test_phrase_context_edits_are_recorded_between_rounds(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-context-edit",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        machine.register_candidates(
            candidates("edit-p0", CandidateScope.PHRASE, 4, 4, phrase_index=0)
        )
        machine.accept_candidate("edit-p0-1")

        event = machine.record_context_edit("piano_roll_edit", {"note_count": 3})

        self.assertEqual(event.event_type, "composition_edited")
        self.assertEqual(event.payload["stage"], "between_phrases")

    def test_final_selection_can_return_to_its_candidate_set(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-reopen",
            condition=StudyCondition.FULL_DRAFT_FIRST,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        drafts = candidates("reopen", CandidateScope.FULL_DRAFT, 4, 8, phrase_index=None)
        machine.register_candidates(drafts)
        machine.accept_candidate("reopen-2")

        event = machine.reopen_last_review()

        self.assertEqual(machine.session.state, WorkflowState.REVIEWING)
        self.assertEqual(set(machine.session.active_candidates), {"reopen-1", "reopen-2", "reopen-3"})
        self.assertIsNone(machine.session.final_continuation)
        self.assertEqual(event.event_type, "selection_reopened")

    def test_full_draft_first_rejects_phrase_candidates(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-b",
            condition=StudyCondition.FULL_DRAFT_FIRST,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        phrase_candidates = candidates(
            "wrong-scope", CandidateScope.PHRASE, 4, 4, phrase_index=0
        )
        with self.assertRaisesRegex(WorkflowError, "requires full_draft"):
            machine.register_candidates(phrase_candidates)

        self.assertEqual(machine.session.state, WorkflowState.GENERATING)
        self.assertFalse(machine.session.events[-1].event_type == "candidates_presented")

    def test_full_draft_first_reviews_only_complete_continuations(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-c",
            condition=StudyCondition.FULL_DRAFT_FIRST,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        drafts = candidates("draft", CandidateScope.FULL_DRAFT, 4, 8, phrase_index=None)
        machine.register_candidates(drafts)
        machine.accept_candidate("draft-3")

        self.assertEqual(machine.session.state, WorkflowState.REFINING)
        self.assertEqual(machine.session.final_continuation.material_id, "material-draft-3")
        self.assertEqual(machine.session.current_phrase_index, 2)

    def test_invalid_action_does_not_create_an_event(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-d",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        with self.assertRaises(WorkflowError):
            machine.audition_candidate("missing")
        self.assertEqual(machine.session.events, [])

    def test_regeneration_limit_is_enforced_and_logged(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-e",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        first = candidates("regen-a", CandidateScope.PHRASE, 4, 4, phrase_index=0)
        machine.register_candidates(first)
        updated_controls = {**CONTROLS, "creativity": "HIGH"}
        event = machine.request_regeneration(controls=updated_controls)
        self.assertEqual(event.event_type, "regeneration_requested")
        self.assertEqual(machine.session.state, WorkflowState.GENERATING)
        self.assertEqual(machine.session.controls, updated_controls)
        self.assertEqual(event.payload["previous_controls"], CONTROLS)
        self.assertEqual(event.payload["controls"], updated_controls)

        second = candidates(
            "regen-b",
            CandidateScope.PHRASE,
            4,
            4,
            phrase_index=0,
            controls=updated_controls,
        )
        machine.register_candidates(second)
        with self.assertRaisesRegex(WorkflowError, "limit"):
            machine.request_regeneration()

    def test_event_records_are_ordered_and_anonymous(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-f",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        event = machine.load_seed(self.seed)
        self.assertEqual(event.event_id, "anonymous-session-f:0001")
        self.assertEqual(event.sequence_number, 1)
        self.assertEqual(event.timestamp_utc, "2026-08-18T12:00:00+00:00")
        self.assertNotIn("participant_name", event.to_dict())

    def test_candidates_must_use_the_session_model_and_controls(self) -> None:
        machine = StudyStateMachine(
            self.protocol,
            session_id="anonymous-session-g",
            condition=StudyCondition.PHRASE_INTERLEAVED,
            model_id=MODEL_ID,
            controls=CONTROLS,
            clock=self.clock,
        )
        machine.load_seed(self.seed)
        machine.request_generation()
        wrong = candidates("wrong-model", CandidateScope.PHRASE, 4, 4, phrase_index=0)
        wrong[0] = Candidate(
            candidate_id=wrong[0].candidate_id,
            generation_id=wrong[0].generation_id,
            scope=wrong[0].scope,
            material=wrong[0].material,
            model_id="different-model",
            sampling_seed=wrong[0].sampling_seed,
            controls=wrong[0].controls,
            phrase_index=wrong[0].phrase_index,
        )
        with self.assertRaisesRegex(WorkflowError, "model_id"):
            machine.register_candidates(wrong)


if __name__ == "__main__":
    unittest.main()
