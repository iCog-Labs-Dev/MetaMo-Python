"""Research Assistant execution and explicit outcome feedback.

Example:
    from applications.research_assistant.engine import MetaMoEngine
    from applications.research_assistant.outcomes import FeedbackCategory

    engine = MetaMoEngine()
    response = engine.process("Help me compare these options.")

    # A generated response remains pending until explicit feedback arrives.
    pending = engine.outcome_recorder.load_pending()

    engine.record_feedback(
        response.execution_id,
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    completed = engine.outcome_recorder.load_completed()
"""
from .feedback import FeedbackRecord
from .records import ExecutionRecord, FeedbackCategory
from .recorder import OutcomeRecorder
from .repository import JsonOutcomeRepository

__all__ = [
    "ExecutionRecord",
    "FeedbackCategory",
    "FeedbackRecord",
    "JsonOutcomeRepository",
    "OutcomeRecorder",
]
