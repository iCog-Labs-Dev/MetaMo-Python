from dataclasses import dataclass
from datetime import datetime, timezone

from .records import FeedbackCategory


@dataclass(frozen=True)
class FeedbackRecord:
    execution_id: str
    category: FeedbackCategory
    recorded_at: str

    @classmethod
    def create(
        cls,
        execution_id: str,
        category: FeedbackCategory,
    ) -> "FeedbackRecord":
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")

        if not isinstance(category, FeedbackCategory):
            raise ValueError("category must be a FeedbackCategory")

        return cls(
            execution_id=execution_id,
            category=category,
            recorded_at=datetime.now(timezone.utc).isoformat(),
        )
