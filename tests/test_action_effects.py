import pytest

from core.outcomes import ActionObservation
from learning.action_effects import (
    ActionEffectEstimate,
    ActionEffectLearner,
    COLD_START_MEAN,
)


def make_observation(
    execution_id,
    action_id="move",
    observed_effects=None,
):
    observed_effects = observed_effects or {}
    return ActionObservation(
        execution_id=execution_id,
        action_id=action_id,
        observed_effects=observed_effects,
        provenance={
            metric: "test_observation"
            for metric in observed_effects
        },
    )


def test_cold_start_returns_documented_neutral_estimate():
    learner = ActionEffectLearner()

    estimate = learner.get_estimate("move", "normal", "distance")

    assert estimate == ActionEffectEstimate(
        count=0,
        mean=COLD_START_MEAN,
    )


def test_running_mean_moves_toward_observed_effects():
    learner = ActionEffectLearner()

    assert learner.update(
        make_observation("execution-1", observed_effects={"distance": 1.0}),
        "normal",
    )
    assert learner.update(
        make_observation("execution-2", observed_effects={"distance": 3.0}),
        "normal",
    )
    assert learner.update(
        make_observation("execution-3", observed_effects={"distance": 2.0}),
        "normal",
    )

    estimate = learner.get_estimate("move", "normal", "distance")

    assert estimate.count == 3
    assert estimate.mean == pytest.approx(2.0)


def test_different_actions_have_independent_estimates():
    learner = ActionEffectLearner()

    learner.update(
        make_observation("execution-1", "move", {"distance": 2.0}),
        "normal",
    )
    learner.update(
        make_observation("execution-2", "wait", {"distance": 0.0}),
        "normal",
    )

    assert learner.get_estimate("move", "normal", "distance").mean == 2.0
    assert learner.get_estimate("wait", "normal", "distance").mean == 0.0
    assert learner.get_estimate("wait", "normal", "distance").count == 1


def test_different_contexts_have_independent_estimates():
    learner = ActionEffectLearner()

    learner.update(
        make_observation("execution-1", observed_effects={"energy": 5.0}),
        "normal",
    )
    learner.update(
        make_observation("execution-2", observed_effects={"energy": -2.0}),
        "critical_energy",
    )

    assert learner.get_estimate("move", "normal", "energy").mean == 5.0
    assert learner.get_estimate(
        "move", "critical_energy", "energy"
    ).mean == -2.0


def test_different_metrics_have_independent_estimates():
    learner = ActionEffectLearner()

    learner.update(
        make_observation(
            "execution-1",
            observed_effects={
                "distance": 2.0,
                "energy": -1.0,
            },
        ),
        "normal",
    )

    assert learner.get_estimate("move", "normal", "distance").mean == 2.0
    assert learner.get_estimate("move", "normal", "energy").mean == -1.0


def test_duplicate_observation_does_not_change_estimate():
    learner = ActionEffectLearner()
    observation = make_observation(
        "execution-1",
        observed_effects={"distance": 4.0},
    )

    assert learner.update(observation, "normal") is True
    assert learner.update(observation, "normal") is False

    estimate = learner.get_estimate("move", "normal", "distance")
    assert estimate.count == 1
    assert estimate.mean == 4.0


def test_reusing_observation_id_with_different_data_raises_error():
    learner = ActionEffectLearner()

    learner.update(
        make_observation("execution-1", observed_effects={"distance": 4.0}),
        "normal",
    )

    with pytest.raises(ValueError, match="already used"):
        learner.update(
            make_observation("execution-1", observed_effects={"distance": 8.0}),
            "normal",
        )


def test_reusing_observation_id_with_different_context_raises_error():
    learner = ActionEffectLearner()
    observation = make_observation(
        "execution-1",
        observed_effects={"distance": 4.0},
    )

    learner.update(observation, "normal")

    with pytest.raises(ValueError, match="already used"):
        learner.update(observation, "near_lava")


def test_empty_observation_is_not_learned_as_zero():
    learner = ActionEffectLearner()
    observation = make_observation("execution-1")

    assert learner.update(observation, "normal") is False
    assert learner.update(observation, "normal") is False

    estimate = learner.get_estimate("move", "normal", "distance")
    assert estimate.count == 0
    assert estimate.mean == COLD_START_MEAN


def test_missing_metric_does_not_become_zero():
    learner = ActionEffectLearner()

    learner.update(
        make_observation(
            "execution-1",
            observed_effects={"distance": 3.0},
        ),
        "normal",
    )

    distance = learner.get_estimate("move", "normal", "distance")
    energy = learner.get_estimate("move", "normal", "energy")

    assert distance.count == 1
    assert distance.mean == 3.0
    assert energy.count == 0
    assert energy.mean == COLD_START_MEAN


def test_update_many_replays_observations_and_ignores_duplicates():
    learner = ActionEffectLearner()
    first = make_observation(
        "execution-1",
        observed_effects={"distance": 2.0},
    )
    second = make_observation(
        "execution-2",
        observed_effects={"distance": 4.0},
    )

    learned = learner.update_many([
        (first, "normal"),
        (second, "normal"),
        (first, "normal"),
    ])

    assert learned == 2

    estimate = learner.get_estimate("move", "normal", "distance")
    assert estimate.count == 2
    assert estimate.mean == pytest.approx(3.0)


def test_replaying_same_dataset_produces_identical_estimates():
    observations = [
        (
            make_observation(
                "execution-1",
                observed_effects={"distance": 2.0},
            ),
            "normal",
        ),
        (
            make_observation(
                "execution-2",
                observed_effects={"distance": 4.0},
            ),
            "normal",
        ),
    ]

    first_learner = ActionEffectLearner()
    second_learner = ActionEffectLearner()

    first_learner.update_many(observations)
    second_learner.update_many(observations)

    assert first_learner.get_estimate(
        "move", "normal", "distance"
    ) == second_learner.get_estimate(
        "move", "normal", "distance"
    )


def test_context_category_must_not_be_empty():
    learner = ActionEffectLearner()
    observation = make_observation(
        "execution-1",
        observed_effects={"distance": 1.0},
    )

    with pytest.raises(ValueError, match="context_category"):
        learner.update(observation, " ")
