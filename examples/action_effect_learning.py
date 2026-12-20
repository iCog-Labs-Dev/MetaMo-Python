"""Synthetic experiment comparing cold-start and learned effect estimates."""

from core.outcomes import ActionObservation
from learning.action_effects import ActionEffectLearner, COLD_START_MEAN


ACTION_ID = "MOVE_FORWARD"
CONTEXT_CATEGORY = "normal"
METRIC_NAME = "displacement"


def make_observation(execution_id: str, value: float) -> ActionObservation:
    """Create one synthetic observation with a measured effect."""
    return ActionObservation(
        execution_id=execution_id,
        action_id=ACTION_ID,
        observed_effects={METRIC_NAME: value},
        provenance={METRIC_NAME: "synthetic_experiment"},
    )


def mean_absolute_error(estimate: float, actual_values: list[float]) -> float:
    """Calculate the average absolute difference from held-out values."""
    return sum(
        abs(estimate - actual) for actual in actual_values
    ) / len(actual_values)


def main() -> None:
    learner = ActionEffectLearner()

    # Training data: used to calculate the learned estimate.
    training_values = [0.8, 1.0, 1.2]
    training_observations = [
        make_observation(f"training-{index}", value)
        for index, value in enumerate(training_values, start=1)
    ]

    learned_count = learner.update_many([
        (observation, CONTEXT_CATEGORY)
        for observation in training_observations
    ])

    learned_estimate = learner.get_estimate(
        ACTION_ID,
        CONTEXT_CATEGORY,
        METRIC_NAME,
    )

    # Held-out data: never submitted to the learner.
    held_out_values = [0.9, 1.1]

    cold_start_error = mean_absolute_error(
        COLD_START_MEAN,
        held_out_values,
    )
    learned_error = mean_absolute_error(
        learned_estimate.mean,
        held_out_values,
    )

    print("Action-effect learning experiment")
    print("---------------------------------")
    print(f"Training observations: {learned_count}")
    print(f"Learned observation count: {learned_estimate.count}")
    print(f"Cold-start estimate: {COLD_START_MEAN:.3f}")
    print(f"Learned estimate: {learned_estimate.mean:.3f}")
    print(f"Held-out observations: {held_out_values}")
    print(f"Cold-start MAE: {cold_start_error:.3f}")
    print(f"Learned MAE: {learned_error:.3f}")

    if cold_start_error > 0:
        improvement = (
            (cold_start_error - learned_error) / cold_start_error
        ) * 100
        print(f"Error reduction: {improvement:.1f}%")

    assert learned_error < cold_start_error, (
        "Learned estimate should outperform the cold-start baseline."
    )


if __name__ == "__main__":
    main()
