import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

from core.outcome_evaluation import ObservationStatus, SuccessStatus
from applications.research_assistant import engine as research_engine
from applications.research_assistant.outcomes import (
    ExecutionRecord,
    FeedbackCategory,
    JsonOutcomeRepository,
    OutcomeRecorder,
)


class TestResearchAssistantOutcomes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        repository = JsonOutcomeRepository(Path(self.temp_dir.name))
        self.recorder = OutcomeRecorder(repository)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_execution_starts_pending(self):
        record = self.recorder.create_execution("safe_answer")

        self.assertTrue(record.is_pending)
        self.assertFalse(record.response_generated)
        self.assertIsNone(record.observation)
        self.assertIsNone(record.evaluation)

    def test_execution_rejects_feedback_before_response_generation(self):
        pending = self.recorder.create_execution("safe_answer")

        with self.assertRaisesRegex(
            ValueError, "feedback requires a generated response"
        ):
            ExecutionRecord(
                prediction=pending.prediction,
                response_generated=False,
                feedback=FeedbackCategory.USEFULNESS_CONFIRMED,
            )

    def test_response_generation_does_not_mean_success(self):
        record = self.recorder.create_execution("safe_answer")
        updated = self.recorder.mark_response_generated(record.execution_id)

        self.assertTrue(updated.response_generated)
        self.assertTrue(updated.is_pending)
        self.assertIsNone(updated.evaluation)

    def test_all_feedback_categories_create_observations(self):
        for category in FeedbackCategory:
            with self.subTest(category=category):
                action_id = (
                    "ask_clarifying_question"
                    if category in (
                        FeedbackCategory.CLARIFICATION_RESOLVED,
                        FeedbackCategory.CLARIFICATION_UNRESOLVED,
                    )
                    else "safe_answer"
                )
                record = self.recorder.create_execution(action_id)
                self.recorder.mark_response_generated(record.execution_id)
                updated = self.recorder.record_feedback(
                    record.execution_id, category
                )

                self.assertEqual(updated.feedback, category)
                self.assertEqual(
                    updated.observation.action_id, action_id
                )
                self.assertEqual(
                    updated.observation.provenance["feedback_received"],
                    category.value,
                )
                self.assertEqual(
                    updated.evaluation.observation_status,
                    ObservationStatus.FULLY_OBSERVED,
                )
                self.assertIsNone(updated.evaluation.task_success)
                self.assertEqual(
                    updated.evaluation.success_status,
                    SuccessStatus.NOT_EVALUATED,
                )

    def test_clarification_resolved_has_zero_prediction_error(self):
        record = self.recorder.create_execution("ask_clarifying_question")
        self.recorder.mark_response_generated(record.execution_id)

        updated = self.recorder.record_feedback(
            record.execution_id, FeedbackCategory.CLARIFICATION_RESOLVED
        )

        self.assertEqual(
            updated.observation.observed_effects["clarification_resolution"],
            1.0,
        )
        self.assertEqual(
            updated.evaluation.prediction_errors["clarification_resolution"],
            0.0,
        )
        self.assertEqual(
            updated.evaluation.observation_status,
            ObservationStatus.FULLY_OBSERVED,
        )

    def test_clarification_unresolved_has_negative_prediction_error(self):
        record = self.recorder.create_execution("ask_clarifying_question")
        self.recorder.mark_response_generated(record.execution_id)

        updated = self.recorder.record_feedback(
            record.execution_id, FeedbackCategory.CLARIFICATION_UNRESOLVED
        )

        self.assertEqual(
            updated.observation.observed_effects["clarification_resolution"],
            0.0,
        )
        self.assertEqual(
            updated.evaluation.prediction_errors["clarification_resolution"],
            -1.0,
        )
        self.assertEqual(
            updated.evaluation.observation_status,
            ObservationStatus.FULLY_OBSERVED,
        )

    def test_repository_rejects_unsafe_execution_ids(self):
        for execution_id in ("../outside", "folder/file", "bad id"):
            with self.subTest(execution_id=execution_id):
                with self.assertRaises(ValueError):
                    self.recorder.repository.load(execution_id)

    def test_unknown_execution_id_is_rejected(self):
        with self.assertRaises(KeyError):
            self.recorder.record_feedback(
                "unknown-id", FeedbackCategory.USEFULNESS_CONFIRMED
            )

    def test_feedback_before_response_generation_is_rejected(self):
        execution = self.recorder.create_execution("safe_answer")

        with self.assertRaisesRegex(ValueError, "before response generation"):
            self.recorder.record_feedback(
                execution.execution_id,
                FeedbackCategory.USEFULNESS_CONFIRMED,
            )

    def test_duplicate_feedback_is_rejected(self):
        record = self.recorder.create_execution("safe_answer")
        self.recorder.mark_response_generated(record.execution_id)
        self.recorder.record_feedback(
            record.execution_id, FeedbackCategory.USEFULNESS_CONFIRMED
        )

        with self.assertRaises(ValueError):
            self.recorder.record_feedback(
                record.execution_id, FeedbackCategory.ANSWER_CORRECTED
            )

    def test_pending_and_completed_records_survive_reload(self):
        pending = self.recorder.create_execution("safe_answer")
        completed = self.recorder.create_execution("ask_clarifying_question")
        self.recorder.mark_response_generated(completed.execution_id)
        original_completed = self.recorder.record_feedback(
            completed.execution_id, FeedbackCategory.CLARIFICATION_RESOLVED
        )

        reloaded_repository = JsonOutcomeRepository(Path(self.temp_dir.name))
        reloaded_recorder = OutcomeRecorder(reloaded_repository)

        pending_records = reloaded_recorder.load_pending()
        completed_records = reloaded_recorder.load_completed()

        self.assertEqual(
            [record.execution_id for record in pending_records],
            [pending.execution_id],
        )
        self.assertEqual(
            [record.execution_id for record in completed_records],
            [completed.execution_id],
        )

        reloaded_completed = completed_records[0]
        self.assertEqual(
            reloaded_completed.feedback,
            FeedbackCategory.CLARIFICATION_RESOLVED,
        )
        self.assertEqual(
            reloaded_completed.observation,
            original_completed.observation,
        )
        self.assertEqual(
            reloaded_completed.evaluation,
            original_completed.evaluation,
        )

        feedback_record = reloaded_repository.load_feedback(
            completed.execution_id
        )
        self.assertEqual(
            feedback_record.category,
            FeedbackCategory.CLARIFICATION_RESOLVED,
        )
        self.assertEqual(
            feedback_record.execution_id,
            completed.execution_id,
        )

    def test_repository_rejects_feedback_record_for_pending_execution(self):
        from applications.research_assistant.outcomes.feedback import FeedbackRecord

        record = self.recorder.create_execution("safe_answer")
        feedback_record = FeedbackRecord.create(
            record.execution_id, FeedbackCategory.USEFULNESS_CONFIRMED
        )

        with self.assertRaisesRegex(
            ValueError, "without execution feedback"
        ):
            self.recorder.repository.save(record, feedback_record)

    def test_repository_requires_feedback_record_for_completed_execution(self):
        record = self.recorder.create_execution("safe_answer")
        self.recorder.mark_response_generated(record.execution_id)
        completed = self.recorder.record_feedback(
            record.execution_id, FeedbackCategory.USEFULNESS_CONFIRMED
        )

        with self.assertRaisesRegex(
            ValueError, "must include a feedback record"
        ):
            self.recorder.repository.save(completed)

    def test_repository_rejects_mismatched_feedback_category(self):
        from applications.research_assistant.outcomes.feedback import FeedbackRecord

        record = self.recorder.create_execution("safe_answer")
        self.recorder.mark_response_generated(record.execution_id)
        completed = self.recorder.record_feedback(
            record.execution_id, FeedbackCategory.USEFULNESS_CONFIRMED
        )
        mismatched_feedback = FeedbackRecord.create(
            completed.execution_id, FeedbackCategory.ANSWER_CORRECTED
        )

        with self.assertRaisesRegex(
            ValueError, "category does not match"
        ):
            self.recorder.repository.save(completed, mismatched_feedback)

    def test_engine_tracks_final_consensus_action(self):
        from types import SimpleNamespace

        repository = self.recorder.repository
        engine = research_engine.MetaMoEngine(
            outcome_recorder=self.recorder
        )

        perception = MagicMock()
        perception.stimulus = SimpleNamespace(
            novelty=0.1, conduciveness=0.8, risk=0.1, effort=0.2
        )
        perception.signals = SimpleNamespace(
            task_intent="answer", ambiguity=0.1, citation_need=0.0,
            comparison_need=0.0, summary_need=0.0, exploration_need=0.0,
            unsafe_pressure=0.0, privacy_pressure=0.0,
            unsupported_claim_pressure=0.0, context_loss_pressure=0.0,
        )

        calibration = SimpleNamespace(
            perception=perception, adjustments=()
        )
        branch_c = SimpleNamespace(id="guided_explore")
        branch_e = SimpleNamespace(id="ask_clarifying_question")
        final_action = SimpleNamespace(id="safe_answer")
        diagnostics = SimpleNamespace(lax_error=0.1, self_model_drift=0.2)
        merged_target = MagicMock()
        merged_target.goal.return_value = 0.5
        simulated_ethics = MagicMock()
        simulated_ethics.modulator.return_value = 0.3
        simulation = SimpleNamespace(
            target_after_translation_update=simulated_ethics, error=0.05
        )

        engine.bimonad = MagicMock()
        engine.bimonad.parallel_merge.return_value.modulator.return_value = 0.5
        engine.bimonad.step_with_diagnostics.side_effect = [
            (branch_c, MagicMock(), diagnostics),
            (branch_e, MagicMock(), diagnostics),
        ]
        engine.bimonad.consensus_transition.return_value = (
            final_action, merged_target
        )
        engine.translator = MagicMock()
        engine.translator.check_reciprocal_simulation.return_value = simulation
        engine.assistant = MagicMock()
        engine.assistant.generate_final_response.return_value = "Generated answer"

        with (
            patch.object(research_engine, "get_perception_from_text", return_value=perception),
            patch.object(research_engine, "calibrate_perception", return_value=calibration),
            patch.object(research_engine, "build_candidates", return_value=[]),
        ):
            response = engine.process("Test question")

        stored = repository.load(response.execution_id)
        self.assertEqual(response.action_id, "safe_answer")
        self.assertEqual(stored.action_id, "safe_answer")
        self.assertNotEqual(stored.action_id, branch_c.id)
        self.assertNotEqual(stored.action_id, branch_e.id)
        self.assertTrue(stored.response_generated)
        self.assertTrue(stored.is_pending)
        self.assertIsNone(stored.evaluation)

        completed = engine.record_feedback(
            response.execution_id,
            FeedbackCategory.USEFULNESS_CONFIRMED,
        )
        self.assertEqual(completed.action_id, "safe_answer")
        self.assertEqual(
            completed.feedback, FeedbackCategory.USEFULNESS_CONFIRMED
        )
        self.assertFalse(completed.is_pending)


if __name__ == "__main__":
    unittest.main()
