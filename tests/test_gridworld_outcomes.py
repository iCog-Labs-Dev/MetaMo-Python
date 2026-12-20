"""Integration tests for Gridworld action outcome tracking."""

from applications.gridworld.environment import GridWorld
from applications.gridworld.outcome_tracking import (
    create_action_prediction,
    observe_and_evaluate_action,
)
from core.outcome_evaluation import ObservationStatus


def make_environment(position=(5, 5), lava_cells=None):
    """Create a deterministic environment with controlled transition cells."""
    env = GridWorld(seed=42)
    env.agent_pos = list(position)
    env.lava_cells = set({(9, 9)} if lava_cells is None else lava_cells)
    env.mineral_pos = [0, 9]
    env.energy = 100.0
    env.step_count = 0
    env.done = False
    return env


def execute_and_evaluate(env, action, execution_id):
    """Record a prediction before execution and evaluate the real transition."""
    before_state = env._get_state()
    prediction = create_action_prediction(action, execution_id)

    after_state, _, _, info = env.step(action)

    observation, evaluation = observe_and_evaluate_action(
        prediction,
        before_state,
        after_state,
    )
    return prediction, observation, evaluation, info


def test_normal_movement_records_expected_and_observed_effects():
    env = make_environment(position=(5, 5))

    prediction, observation, evaluation, info = execute_and_evaluate(
        env, 0, "gridworld:test:normal:1"
    )

    assert info["event"] is None
    assert prediction.execution_id == observation.execution_id
    assert prediction.action_id == observation.action_id == "UP"
    assert prediction.expected_effects["agent_displacement"] == 1.0
    assert observation.observed_effects["agent_displacement"] == 1.0
    assert observation.observed_effects["energy_change"] == 0.0
    assert dict(evaluation.prediction_errors) == {
        "agent_displacement": 0.0,
        "energy_change": 0.0,
    }
    assert evaluation.observation_status is ObservationStatus.FULLY_OBSERVED


def test_boundary_collision_records_zero_displacement():
    env = make_environment(position=(0, 0))

    prediction, observation, evaluation, info = execute_and_evaluate(
        env, 0, "gridworld:test:boundary:1"
    )

    assert info["event"] == "boundary"
    assert prediction.action_id == observation.action_id == "UP"
    assert observation.observed_effects["agent_displacement"] == 0.0
    assert evaluation.prediction_errors["agent_displacement"] == -1.0
    assert evaluation.observation_status is ObservationStatus.FULLY_OBSERVED


def test_lava_transition_records_energy_loss():
    env = make_environment(position=(5, 5), lava_cells={(4, 5)})

    prediction, observation, evaluation, info = execute_and_evaluate(
        env, 0, "gridworld:test:lava:1"
    )

    assert info["event"] == "lava"
    assert prediction.action_id == observation.action_id == "UP"
    assert observation.observed_effects["agent_displacement"] == 1.0
    assert observation.observed_effects["energy_change"] == -15.0
    assert evaluation.prediction_errors["energy_change"] == -15.0
    assert evaluation.observation_status is ObservationStatus.FULLY_OBSERVED


def test_training_runner_records_every_executed_metamo_action(monkeypatch):
    from applications.gridworld.agents.metamo import MetaMoAgent
    from applications.gridworld.simulation import runner

    monkeypatch.setattr(runner, "MAX_STEPS_EP", 4)

    agent = MetaMoAgent(seed=0)
    episode_logs = runner.train_agent(
        agent,
        label="OutcomeTest",
        episodes=1,
        seed_offset=500,
    )

    assert len(episode_logs) == 1

    log = episode_logs[0]
    assert len(log.outcome_records) == 4
    assert len(log.outcome_evaluations) == 4

    execution_ids = [
        prediction.execution_id
        for prediction, _, _ in log.outcome_records
    ]
    assert len(set(execution_ids)) == 4

    for prediction, observation, evaluation in log.outcome_records:
        assert prediction.execution_id == observation.execution_id
        assert prediction.action_id == observation.action_id
        assert evaluation.execution_id == prediction.execution_id
        assert evaluation.action_id == prediction.action_id


def test_evaluation_runner_records_q_policy_actions():
    from applications.gridworld.evaluation.runner import (
        _run_episode,
        _variant_specs,
    )

    variant = _variant_specs()["QTrainQEval"]
    agent = variant.factory(123)
    agent.epsilon = 1.0  # Explicitly force exploratory actions.

    log = _run_episode(
        agent=agent,
        variant=variant,
        env_seed=456,
        agent_seed=123,
        regime="low",
        run_phase="evaluation",
        max_steps=3,
        danger_distance=1,
        danger_mineral_probability=0.0,
        train=False,
    )

    assert len(log.outcome_records) == log.total_steps
    assert len(log.outcome_evaluations) == log.total_steps
    assert len(log.exploration_flags) == log.total_steps
    assert all(log.exploration_flags)

    for prediction, observation, evaluation in log.outcome_records:
        assert prediction.execution_id == observation.execution_id
        assert prediction.action_id == observation.action_id
        assert evaluation.execution_id == prediction.execution_id
        assert evaluation.action_id == prediction.action_id



def test_execution_ids_differ_for_different_agent_and_run_settings():
    from applications.gridworld.evaluation.runner import (
        _run_episode,
        _variant_specs,
    )

    variant = _variant_specs()["QTrainQEval"]

    def get_execution_id(agent_seed, regime, run_phase, checkpoint=None):
        agent = variant.factory(agent_seed)
        log = _run_episode(
            agent=agent,
            variant=variant,
            env_seed=456,
            agent_seed=agent_seed,
            regime=regime,
            run_phase=run_phase,
            max_steps=1,
            danger_distance=1,
            danger_mineral_probability=0.0,
            train=(run_phase == "training"),
            checkpoint=checkpoint,
        )
        assert log.outcome_records
        return log.outcome_records[0][0].execution_id

    baseline_id = get_execution_id(123, "low", "evaluation")

    assert get_execution_id(124, "low", "evaluation") != baseline_id
    assert get_execution_id(123, "high", "evaluation") != baseline_id
    assert get_execution_id(123, "low", "training") != baseline_id

    checkpoint_10_id = get_execution_id(
        123, "low", "evaluation", checkpoint=10
    )
    checkpoint_25_id = get_execution_id(
        123, "low", "evaluation", checkpoint=25
    )
    assert checkpoint_10_id != checkpoint_25_id


def test_evaluate_agent_preserves_checkpoint_in_execution_id():
    from applications.gridworld.evaluation.runner import (
        _evaluate_agent,
        _variant_specs,
    )

    variant = _variant_specs()["QTrainQEval"]

    def get_execution_id(checkpoint):
        logs = _evaluate_agent(
            agent=variant.factory(123),
            variant=variant,
            agent_seed=123,
            regime="low",
            run_phase="learning_transfer_evaluation",
            episodes=1,
            seed_start=456,
            max_steps=1,
            danger_distance=1,
            danger_mineral_probability=0.0,
            audit_compositionality=False,
            checkpoint=checkpoint,
        )
        assert logs[0].outcome_records
        return logs[0].outcome_records[0][0].execution_id

    assert get_execution_id(10) != get_execution_id(25)


def test_simulation_runner_records_one_real_metamo_execution():
    from applications.gridworld.agents.metamo import MetaMoAgent
    from applications.gridworld.evaluation.metrics import EpisodeLog
    from applications.gridworld.simulation.runner import step_metamo

    env = GridWorld(seed=42)
    state = env.reset()
    agent = MetaMoAgent(seed=42)
    log = EpisodeLog()

    next_state, reward, lava, done, alpha = step_metamo(
        agent,
        env,
        state,
        log,
        reward_mm=0.0,
        lava_mm=0,
    )

    assert env.step_count == 1
    assert len(log.outcome_records) == 1
    assert len(log.outcome_evaluations) == 1

    prediction, observation, evaluation = log.outcome_records[0]

    assert prediction.execution_id == observation.execution_id
    assert prediction.action_id == observation.action_id
    assert evaluation.execution_id == prediction.execution_id
    assert evaluation.action_id == prediction.action_id
    assert observation.observed_effects["agent_displacement"] == (
        abs(next_state["pos"][0] - state["pos"][0])
        + abs(next_state["pos"][1] - state["pos"][1])
    )
    assert log.total_steps == 1


def test_outcome_tracking_does_not_change_agent_learning_or_rng():
    from applications.gridworld.agents.metamo import MetaMoAgent

    tracked_agent = MetaMoAgent(seed=77)
    plain_agent = MetaMoAgent(seed=77)

    tracked_env = GridWorld(seed=88)
    plain_env = GridWorld(seed=88)

    tracked_state = tracked_env.reset()
    plain_state = plain_env.reset()

    # Both real agents must select the same action from identical states.
    tracked_action, tracked_alpha = tracked_agent.select_action(tracked_state)
    plain_action, plain_alpha = plain_agent.select_action(plain_state)

    assert tracked_action == plain_action
    assert tracked_alpha == plain_alpha
    assert tracked_agent.rng.getstate() == plain_agent.rng.getstate()

    # Only one execution performs outcome tracking.
    prediction = create_action_prediction(
        tracked_action, "gridworld:test:tracking-neutrality:1"
    )

    tracked_next, tracked_reward, tracked_done, tracked_info = (
        tracked_env.step(tracked_action)
    )
    plain_next, plain_reward, plain_done, plain_info = (
        plain_env.step(plain_action)
    )

    observe_and_evaluate_action(
        prediction,
        tracked_state,
        tracked_next,
    )

    # The environments must have produced identical real transitions.
    assert tracked_next == plain_next
    assert tracked_reward == plain_reward
    assert tracked_done == plain_done
    assert tracked_info == plain_info

    # Apply the actual Q-learning update to both agents.
    tracked_agent.update(
        tracked_state,
        tracked_action,
        tracked_reward,
        tracked_next,
        tracked_done,
        tracked_info.get("event"),
        tracked_alpha,
    )
    plain_agent.update(
        plain_state,
        plain_action,
        plain_reward,
        plain_next,
        plain_done,
        plain_info.get("event"),
        plain_alpha,
    )

    # Tracking must not alter random-number behavior or learning results.
    assert tracked_agent.rng.getstate() == plain_agent.rng.getstate()
    assert tracked_agent.q_table.keys() == plain_agent.q_table.keys()
    assert tracked_agent.visit_counts.keys() == plain_agent.visit_counts.keys()

    for key in tracked_agent.q_table:
        assert tracked_agent.q_table[key].tolist() == (
            plain_agent.q_table[key].tolist()
        )
        assert tracked_agent.visit_counts[key].tolist() == (
            plain_agent.visit_counts[key].tolist()
        )

    import numpy as np

    for key, tracked_value in vars(tracked_agent.mot).items():
        plain_value = getattr(plain_agent.mot, key)

        if isinstance(tracked_value, np.ndarray):
            np.testing.assert_array_equal(tracked_value, plain_value)
        else:
            assert tracked_value == plain_value, f"Motivational state differs: {key}"
