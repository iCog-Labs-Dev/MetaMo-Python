"""Research Assistant adapter for reusable action-effect learning."""

from collections.abc import Iterable

from learning.action_effects import (
    ActionEffectEstimate,
    ActionEffectLearner,
)

from .records import ExecutionRecord


def learn_completed_records(
    learner: ActionEffectLearner,
    records: Iterable[ExecutionRecord],
    context_category: str,
) -> int:
    """Learn from records that contain actual observations.

    Pending executions have no observation and are therefore excluded.
    The caller supplies the context category because the Research
    Assistant does not define a universal environment-state classifier.

    Returns the number of observations that contributed new estimates.
    """
    learned = 0

    for record in records:
        if record.observation is None:
            continue

        if learner.update(record.observation, context_category):
            learned += 1

    return learned


def get_research_assistant_action_effect_estimate(
    learner: ActionEffectLearner,
    action_id: str,
    context_category: str,
    metric_name: str,
) -> ActionEffectEstimate:
    """Retrieve a learned estimate for a Research Assistant action."""
    return learner.get_estimate(
        action_id,
        context_category,
        metric_name,
    )
