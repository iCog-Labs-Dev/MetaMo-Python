import numpy as np
import pytest

from core.schema import DEFAULT_MOTIVATION_SCHEMA
from core.state import Action, MotivationalState, validate_goal_update

SCHEMA = DEFAULT_MOTIVATION_SCHEMA
N_GOALS = SCHEMA.num_goals
N_MODULATORS = SCHEMA.num_modulators
BAD_VALUES = [np.nan, np.inf, -np.inf]


def _goals():
    return np.full(N_GOALS, 0.5)


def _modulators():
    return np.full(N_MODULATORS, 0.5)


def test_valid_state_action_and_update_are_accepted():
    state = MotivationalState(G=_goals(), M=_modulators())
    assert np.all(np.isfinite(state.copy().G))

    action = Action(
        id="act",
        goal_correlations=np.zeros(N_GOALS),
        delta_g=np.zeros(N_GOALS),
    )
    assert action.id == "act"

    update = validate_goal_update(np.zeros(N_GOALS))
    assert np.array_equal(update, np.zeros(N_GOALS))


def test_plain_lists_are_still_accepted():
    state = MotivationalState(G=[0.5] * N_GOALS, M=[0.5] * N_MODULATORS)
    assert state.G.shape == (N_GOALS,)
    assert validate_goal_update([0.0] * N_GOALS).shape == (N_GOALS,)


@pytest.mark.parametrize("bad_val", BAD_VALUES)
@pytest.mark.parametrize("index", [0, -1])
def test_state_rejects_non_finite_goals(bad_val, index):
    goals = _goals()
    goals[index] = bad_val
    with pytest.raises(ValueError, match="Goal vector .*finite"):
        MotivationalState(G=goals, M=_modulators())


@pytest.mark.parametrize("bad_val", BAD_VALUES)
@pytest.mark.parametrize("index", [0, -1])
def test_state_rejects_non_finite_modulators(bad_val, index):
    modulators = _modulators()
    modulators[index] = bad_val
    with pytest.raises(ValueError, match="Modulator vector .*finite"):
        MotivationalState(G=_goals(), M=modulators)


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_action_rejects_non_finite_correlations(bad_val):
    correlations = np.zeros(N_GOALS)
    correlations[0] = bad_val
    with pytest.raises(ValueError, match="goal_correlations"):
        Action(id="bad", goal_correlations=correlations, delta_g=np.zeros(N_GOALS))


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_action_rejects_non_finite_delta_g(bad_val):
    delta = np.zeros(N_GOALS)
    delta[0] = bad_val
    with pytest.raises(ValueError, match="delta_g"):
        Action(id="bad", goal_correlations=np.zeros(N_GOALS), delta_g=delta)


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_validate_goal_update_rejects_non_finite(bad_val):
    delta = np.zeros(N_GOALS)
    delta[-1] = bad_val
    with pytest.raises(ValueError, match="delta_g"):
        validate_goal_update(delta)


def test_validate_goal_update_rejects_wrong_shape():
    with pytest.raises(ValueError, match="must have length"):
        validate_goal_update(np.zeros(N_GOALS + 1))
    with pytest.raises(ValueError, match="one-dimensional"):
        validate_goal_update(np.zeros((N_GOALS, 1)))


def test_existing_length_errors_keep_precedence():
    goals = np.full(N_GOALS + 1, np.nan)  # wrong length AND non-finite
    with pytest.raises(ValueError, match="Goal vector must have length"):
        MotivationalState(G=goals, M=_modulators())
    with pytest.raises(ValueError, match="Modulator vector must have length"):
        MotivationalState(G=_goals(), M=np.full(N_MODULATORS + 1, np.nan))
    with pytest.raises(ValueError, match="Correlations vector must have length"):
        Action(id="a", goal_correlations=np.zeros(N_GOALS + 1), delta_g=np.zeros(N_GOALS))