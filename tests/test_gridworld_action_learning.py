from core.outcomes import ActionObservation
from learning.action_effects import ActionEffectLearner

from applications.gridworld.outcome_learning import (
    classify_context,
    learn_gridworld_observation,
    get_gridworld_action_effect_estimate,
)


def make_state(
    energy=100.0,
    lava_distance=5,
    dx_mineral=3,
    dy_mineral=3,
):
    return {
        "energy": energy,
        "lava_distance": lava_distance,
        "dx_mineral": dx_mineral,
        "dy_mineral": dy_mineral,
    }


def make_observation(
    execution_id,
    action_id="UP",
    observed_effects=None,
):
    observed_effects = (
        {"agent_displacement": 1.0}
        if observed_effects is None
        else observed_effects
    )
    return ActionObservation(
        execution_id=execution_id,
        action_id=action_id,
        observed_effects=observed_effects,
        provenance={
            metric: "gridworld_environment_transition"
            for metric in observed_effects
        },
    )


def test_classifies_normal_context():
    assert classify_context(make_state()) == "normal"


def test_classifies_critical_energy_context():
    assert classify_context(make_state(energy=24.0)) == "critical_energy"


def test_classifies_near_lava_context():
    assert classify_context(make_state(lava_distance=1)) == "near_lava"


def test_classifies_near_mineral_context():
    assert classify_context(
        make_state(dx_mineral=1, dy_mineral=0)
    ) == "near_mineral"


def test_critical_energy_has_highest_precedence():
    state = make_state(
        energy=10.0,
        lava_distance=0,
        dx_mineral=0,
        dy_mineral=0,
    )

    assert classify_context(state) == "critical_energy"


def test_near_lava_precedes_near_mineral():
    state = make_state(
        energy=50.0,
        lava_distance=1,
        dx_mineral=1,
        dy_mineral=0,
    )

    assert classify_context(state) == "near_lava"


def test_adapter_learns_observed_effect_in_classified_context():
    learner = ActionEffectLearner()
    observation = make_observation(
        "gridworld:execution:1",
        observed_effects={
            "agent_displacement": 0.0,
            "energy_change": -15.0,
        },
    )
    before_state = make_state(lava_distance=1)

    learned = learn_gridworld_observation(
        learner,
        observation,
        before_state,
    )

    assert learned is True
    assert learner.get_estimate(
        "UP", "near_lava", "agent_displacement"
    ).mean == 0.0
    assert learner.get_estimate(
        "UP", "near_lava", "agent_displacement"
    ).count == 1
    assert learner.get_estimate(
        "UP", "near_lava", "energy_change"
    ).mean == -15.0


def test_adapter_uses_state_before_action_and_does_not_mutate_it():
    learner = ActionEffectLearner()
    observation = make_observation("gridworld:execution:2")
    before_state = make_state(energy=20.0)
    original_state = before_state.copy()

    learn_gridworld_observation(learner, observation, before_state)

    assert before_state == original_state
    assert learner.get_estimate(
        "UP", "critical_energy", "agent_displacement"
    ).count == 1


def test_adapter_ignores_duplicate_observation():
    learner = ActionEffectLearner()
    observation = make_observation("gridworld:execution:3")
    before_state = make_state()

    assert learn_gridworld_observation(
        learner, observation, before_state
    ) is True
    assert learn_gridworld_observation(
        learner, observation, before_state
    ) is False

    estimate = learner.get_estimate(
        "UP", "normal", "agent_displacement"
    )
    assert estimate.count == 1


def test_gridworld_adapter_retrieves_estimate_for_classified_context():
    learner = ActionEffectLearner()
    observation = make_observation(
        "gridworld:execution:4",
        observed_effects={"energy_change": -15.0},
    )
    before_state = make_state(lava_distance=1)

    learn_gridworld_observation(learner, observation, before_state)

    estimate = get_gridworld_action_effect_estimate(
        learner,
        "UP",
        before_state,
        "energy_change",
    )

    assert estimate.count == 1
    assert estimate.mean == -15.0


def test_gridworld_adapter_returns_cold_start_for_unseen_estimate():
    learner = ActionEffectLearner()

    estimate = get_gridworld_action_effect_estimate(
        learner,
        "UP",
        make_state(energy=20.0),
        "energy_change",
    )

    assert estimate.count == 0
    assert estimate.mean == 0.0
