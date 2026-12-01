from uuid import uuid4

from core.outcomes import ActionObservation, ActionPrediction
from core.outcome_evaluation import evaluate_outcome

from .feedback import FeedbackRecord
from .records import ExecutionRecord, FeedbackCategory
from .repository import JsonOutcomeRepository


class OutcomeRecorder:
    """Manage Research Assistant executions and explicit outcome feedback."""

    def __init__(self, repository: JsonOutcomeRepository | None = None):
        self.repository = (
            repository if repository is not None else JsonOutcomeRepository()
        )

    def create_execution(self, action_id: str) -> ExecutionRecord:
        """Start tracking the final action selected by consensus."""
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")

        execution_id = uuid4().hex
        prediction = ActionPrediction(
            execution_id=execution_id,
            action_id=action_id,
            expected_effects={"feedback_received": 1.0},
        )
        record = ExecutionRecord(prediction=prediction)
        self.repository.save(record)
        return record

    def mark_response_generated(self, execution_id: str) -> ExecutionRecord:
        """Record response generation without implying task success."""
        record = self.repository.load(execution_id)
        if record is None:
            raise KeyError(f"Unknown execution ID: {execution_id}")

        updated = ExecutionRecord(
            prediction=record.prediction,
            response_generated=True,
            feedback=record.feedback,
            observation=record.observation,
            evaluation=record.evaluation,
        )
        self.repository.save(updated, self.repository.load_feedback(execution_id))
        return updated

    def record_feedback(
        self,
        execution_id: str,
        feedback: FeedbackCategory | str,
    ) -> ExecutionRecord:
        """Attach explicit user feedback to an execution."""
        record = self.repository.load(execution_id)
        if record is None:
            raise KeyError(f"Unknown execution ID: {execution_id}")

        if record.feedback is not None:
            raise ValueError(f"Feedback already recorded for execution: {execution_id}")

        if not record.response_generated:
            raise ValueError(
                f"Cannot record feedback before response generation: {execution_id}"
            )

        try:
            category = (
                feedback
                if isinstance(feedback, FeedbackCategory)
                else FeedbackCategory(feedback)
            )
        except (ValueError, TypeError):
            raise ValueError(f"Unsupported feedback category: {feedback!r}") from None

        observation = ActionObservation(
            execution_id=execution_id,
            action_id=record.action_id,
            observed_effects={"feedback_received": 1.0},
            context_ids=record.prediction.context_ids,
            provenance={"feedback_received": category.value},
        )

        evaluation = evaluate_outcome(record.prediction, observation)
        updated = ExecutionRecord(
            prediction=record.prediction,
            response_generated=record.response_generated,
            feedback=category,
            observation=observation,
            evaluation=evaluation,
        )

        feedback_record = FeedbackRecord.create(execution_id, category)
        self.repository.save(updated, feedback_record)
        return updated

    def load_pending(self) -> list[ExecutionRecord]:
        """Return executions waiting for explicit feedback."""
        return self.repository.load_pending()

    def load_completed(self) -> list[ExecutionRecord]:
        """Return executions with explicit feedback."""
        return self.repository.load_completed()
