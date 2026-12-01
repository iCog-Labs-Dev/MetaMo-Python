"""Outcome prediction and evaluation for real Gridworld action executions."""

from core.outcomes import ActionObservation, ActionPrediction
from core.outcome_evaluation import OutcomeEvaluation, evaluate_outcome
from applications.gridworld.config import ACTION_IDS


def create_action_prediction(action: int, execution_id: str) -> ActionPrediction:
    """Create the expected effects before the action is executed."""
    return ActionPrediction(
        execution_id=execution_id,
        action_id=ACTION_IDS[action],
        expected_effects={
            "agent_displacement": 1.0,
            "energy_change": 0.0,
        },
        context_ids=(execution_id,),
    )


def observe_and_evaluate_action(
    prediction: ActionPrediction,
    before_state: dict,
    after_state: dict,
) -> tuple[ActionObservation, OutcomeEvaluation]:
    """Build an observation from the real transition and evaluate it."""
    before_pos = before_state["pos"]
    after_pos = after_state["pos"]

    displacement = (
        abs(after_pos[0] - before_pos[0])
        + abs(after_pos[1] - before_pos[1])
    )
    energy_change = after_state["energy"] - before_state["energy"]

    observation = ActionObservation(
        execution_id=prediction.execution_id,
        action_id=prediction.action_id,
        observed_effects={
            "agent_displacement": float(displacement),
            "energy_change": float(energy_change),
        },
        context_ids=prediction.context_ids,
        provenance={
            "agent_displacement": "gridworld_environment_transition",
            "energy_change": "gridworld_environment_transition",
        },
    )

    evaluation = evaluate_outcome(prediction, observation)
    return observation, evaluation
