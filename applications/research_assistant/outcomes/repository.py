import json
import re
from pathlib import Path
from typing import Any

from core.outcomes import ActionObservation, ActionPrediction
from core.outcome_evaluation import (
    ObservationStatus,
    OutcomeEvaluation,
    SuccessStatus,
)

from .feedback import FeedbackRecord
from .records import ExecutionRecord, FeedbackCategory


class JsonOutcomeRepository:
    """Persist Research Assistant execution and feedback records."""

    def __init__(self, storage_dir: str | Path = ".research_assistant_outcomes"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _record_path(self, execution_id: str) -> Path:
        if (
            not isinstance(execution_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", execution_id)
        ):
            raise ValueError("execution_id contains invalid characters")

        return self.storage_dir / f"{execution_id}.json"

    @staticmethod
    def _serialize_execution(record: ExecutionRecord) -> dict[str, Any]:
        prediction = record.prediction

        observation = None
        if record.observation is not None:
            observation = {
                "execution_id": record.observation.execution_id,
                "action_id": record.observation.action_id,
                "observed_effects": dict(record.observation.observed_effects),
                "context_ids": list(record.observation.context_ids),
                "provenance": dict(record.observation.provenance),
            }

        evaluation = None
        if record.evaluation is not None:
            evaluation = {
                "execution_id": record.evaluation.execution_id,
                "action_id": record.evaluation.action_id,
                "prediction_errors": dict(record.evaluation.prediction_errors),
                "missing_metrics": list(record.evaluation.missing_metrics),
                "unexpected_metrics": list(record.evaluation.unexpected_metrics),
                "observation_status": record.evaluation.observation_status.value,
                "task_success": record.evaluation.task_success,
                "success_status": record.evaluation.success_status.value,
            }

        return {
            "prediction": {
                "execution_id": prediction.execution_id,
                "action_id": prediction.action_id,
                "expected_effects": dict(prediction.expected_effects),
                "context_ids": list(prediction.context_ids),
            },
            "response_generated": record.response_generated,
            "feedback": record.feedback.value if record.feedback else None,
            "observation": observation,
            "evaluation": evaluation,
        }

    @staticmethod
    def _deserialize_execution(data: dict[str, Any]) -> ExecutionRecord:
        prediction_data = data["prediction"]
        prediction = ActionPrediction(
            execution_id=prediction_data["execution_id"],
            action_id=prediction_data["action_id"],
            expected_effects=prediction_data["expected_effects"],
            context_ids=tuple(prediction_data["context_ids"]),
        )

        observation_data = data["observation"]
        observation = None
        if observation_data is not None:
            observation = ActionObservation(
                execution_id=observation_data["execution_id"],
                action_id=observation_data["action_id"],
                observed_effects=observation_data["observed_effects"],
                context_ids=tuple(observation_data["context_ids"]),
                provenance=observation_data["provenance"],
            )

        evaluation_data = data["evaluation"]
        evaluation = None
        if evaluation_data is not None:
            evaluation = OutcomeEvaluation(
                execution_id=evaluation_data["execution_id"],
                action_id=evaluation_data["action_id"],
                prediction_errors=evaluation_data["prediction_errors"],
                missing_metrics=tuple(evaluation_data["missing_metrics"]),
                unexpected_metrics=tuple(evaluation_data["unexpected_metrics"]),
                observation_status=ObservationStatus(
                    evaluation_data["observation_status"]
                ),
                task_success=evaluation_data["task_success"],
                success_status=SuccessStatus(evaluation_data["success_status"]),
            )

        feedback_value = data["feedback"]
        feedback = (
            FeedbackCategory(feedback_value)
            if feedback_value is not None
            else None
        )

        return ExecutionRecord(
            prediction=prediction,
            response_generated=data["response_generated"],
            feedback=feedback,
            observation=observation,
            evaluation=evaluation,
        )

    def save(
        self,
        record: ExecutionRecord,
        feedback_record: FeedbackRecord | None = None,
    ) -> None:
        if not isinstance(record, ExecutionRecord):
            raise ValueError("record must be an ExecutionRecord")

        if record.feedback is None:
            if feedback_record is not None:
                raise ValueError(
                    "feedback record cannot be saved without execution feedback"
                )
        else:
            if feedback_record is None:
                raise ValueError(
                    "completed execution must include a feedback record"
                )
            if not isinstance(feedback_record, FeedbackRecord):
                raise ValueError("feedback_record must be a FeedbackRecord")
            if feedback_record.execution_id != record.execution_id:
                raise ValueError("feedback record does not match execution")
            if feedback_record.category != record.feedback:
                raise ValueError(
                    "feedback record category does not match execution feedback"
                )

        data = self._serialize_execution(record)
        data["feedback_record"] = (
            {
                "execution_id": feedback_record.execution_id,
                "category": feedback_record.category.value,
                "recorded_at": feedback_record.recorded_at,
            }
            if feedback_record is not None
            else None
        )

        path = self._record_path(record.execution_id)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        temporary_path.replace(path)

    def load(self, execution_id: str) -> ExecutionRecord | None:
        path = self._record_path(execution_id)
        if not path.exists():
            return None

        data = json.loads(path.read_text(encoding="utf-8"))
        return self._deserialize_execution(data)

    def load_feedback(self, execution_id: str) -> FeedbackRecord | None:
        path = self._record_path(execution_id)
        if not path.exists():
            return None

        data = json.loads(path.read_text(encoding="utf-8"))
        feedback_data = data.get("feedback_record")
        if feedback_data is None:
            return None

        return FeedbackRecord(
            execution_id=feedback_data["execution_id"],
            category=FeedbackCategory(feedback_data["category"]),
            recorded_at=feedback_data["recorded_at"],
        )

    def list_records(self) -> list[ExecutionRecord]:
        """Load all persisted execution records."""
        records = []
        for path in sorted(self.storage_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            records.append(self._deserialize_execution(data))
        return records

    def load_pending(self) -> list[ExecutionRecord]:
        """Load executions still waiting for explicit feedback."""
        return [record for record in self.list_records() if record.is_pending]

    def load_completed(self) -> list[ExecutionRecord]:
        """Load executions that have received explicit feedback."""
        return [record for record in self.list_records() if not record.is_pending]
