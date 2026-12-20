"""Gridworld adapter for reusable action-effect learning."""

from collections.abc import Mapping

from core.outcomes import ActionObservation
from learning.action_effects import (
    ActionEffectEstimate,
    ActionEffectLearner,
)


def classify_context(before_state: Mapping[str, float]) -> str:
    """Classify the situation in which a Gridworld action was selected.

    Precedence:
        critical_energy > near_lava > near_mineral > normal
    """
    if before_state["energy"] < 25:
        return "critical_energy"

    if before_state["lava_distance"] <= 1:
        return "near_lava"

    mineral_distance = (
        abs(before_state["dx_mineral"])
        + abs(before_state["dy_mineral"])
    )
    if mineral_distance <= 1:
        return "near_mineral"

    return "normal"


def learn_gridworld_observation(
    learner: ActionEffectLearner,
    observation: ActionObservation,
    before_state: Mapping[str, float],
) -> bool:
    """Submit one real Gridworld observation to the reusable learner.

    The context is derived from the state before the action occurred.
    Returns False when the observation has no measured effects or was
    already processed.
    """
    context_category = classify_context(before_state)
    return learner.update(observation, context_category)


def get_gridworld_action_effect_estimate(
    learner: ActionEffectLearner,
    action_id: str,
    before_state: Mapping[str, float],
    metric_name: str,
) -> ActionEffectEstimate:
    """Retrieve a learned estimate for an action in the given state."""
    context_category = classify_context(before_state)
    return learner.get_estimate(
        action_id,
        context_category,
        metric_name,
    )
