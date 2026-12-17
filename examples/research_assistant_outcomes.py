"""Demonstrate pending outcomes and explicit feedback in the Research Assistant.

Run from the repository root with:
    python -m examples.research_assistant_outcomes
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from applications.research_assistant.outcomes import (
    FeedbackCategory,
    JsonOutcomeRepository,
    OutcomeRecorder,
)


with TemporaryDirectory() as temporary_directory:
    repository = JsonOutcomeRepository(Path(temporary_directory))
    recorder = OutcomeRecorder(repository)

    # Track the final action selected by consensus.
    execution = recorder.create_execution("safe_answer")

    # Generating a response does not establish task success.
    recorder.mark_response_generated(execution.execution_id)

    print("After response generation:")
    print("Execution ID:", execution.execution_id)
    print("Action ID:", execution.action_id)
    print("Pending:", execution.is_pending)
    print("Pending executions:", len(recorder.load_pending()))
    print("Completed executions:", len(recorder.load_completed()))

    # Record explicit feedback when it becomes available.
    completed = recorder.record_feedback(
        execution.execution_id,
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    print("\nAfter explicit feedback:")
    print("Feedback:", completed.feedback.value)
    print("Pending:", completed.is_pending)
    print("Observation status:", completed.evaluation.observation_status.value)
    print("Task success:", completed.evaluation.task_success)
    print("Success status:", completed.evaluation.success_status.value)

    # Demonstrate that the completed record can be loaded again.
    reloaded = OutcomeRecorder(
        JsonOutcomeRepository(Path(temporary_directory))
    )
    print("\nAfter reloading from persistence:")
    print("Pending executions:", len(reloaded.load_pending()))
    print("Completed executions:", len(reloaded.load_completed()))
