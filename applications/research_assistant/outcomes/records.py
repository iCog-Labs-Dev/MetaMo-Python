from dataclasses import dataclass
from enum import Enum

from core.outcomes import ActionObservation, ActionPrediction
from core.outcome_evaluation import OutcomeEvaluation


class FeedbackCategory(str, Enum):
    """Explicit feedback supplied about a Research Assistant response."""

    CLARIFICATION_RESOLVED = "clarification_resolved"
    CLARIFICATION_UNRESOLVED = "clarification_unresolved"
    ANSWER_CORRECTED = "answer_corrected"
    USEFULNESS_CONFIRMED = "usefulness_confirmed"


@dataclass(frozen=True)
class ExecutionRecord:
    """Tracks one final consensus action and its subsequent outcome evidence."""

    prediction: ActionPrediction
    response_generated: bool = False
    feedback: FeedbackCategory | None = None
    observation: ActionObservation | None = None
    evaluation: OutcomeEvaluation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prediction, ActionPrediction):
            raise ValueError("prediction must be an ActionPrediction")

        if not isinstance(self.response_generated, bool):
            raise ValueError("response_generated must be a boolean")

        if self.feedback is not None and not self.response_generated:
            raise ValueError("feedback requires a generated response")

        if self.feedback is None:
            if self.observation is not None or self.evaluation is not None:
                raise ValueError(
                    "observation and evaluation require explicit feedback"
                )
            return

        if not isinstance(self.feedback, FeedbackCategory):
            raise ValueError("feedback must be a FeedbackCategory")

        if not isinstance(self.observation, ActionObservation):
            raise ValueError("feedback requires an ActionObservation")

        if not isinstance(self.evaluation, OutcomeEvaluation):
            raise ValueError("feedback requires an OutcomeEvaluation")

        execution_id = self.prediction.execution_id
        action_id = self.prediction.action_id

        if (
            self.observation.execution_id != execution_id
            or self.observation.action_id != action_id
        ):
            raise ValueError("observation does not match the execution prediction")

        if (
            self.evaluation.execution_id != execution_id
            or self.evaluation.action_id != action_id
        ):
            raise ValueError("evaluation does not match the execution prediction")

    @property
    def execution_id(self) -> str:
        return self.prediction.execution_id

    @property
    def action_id(self) -> str:
        return self.prediction.action_id

    @property
    def is_pending(self) -> bool:
        """Whether this execution is still waiting for explicit feedback."""
        return self.feedback is None
