import numpy as np
import pytest

from core.schema import MagusGoalSchema, ModulatorSchema, MotivationSchema
from core.state import Action, MotivationalState
from magus.decision import MagusDecision
from magus.goal_change import GoalChangeCalculator
from magus.profile import DecisionProfile

SCHEMA = MotivationSchema(
    goals=MagusGoalSchema(primary_goals=("task",), anti_goals=("harm",)),
    modulators=ModulatorSchema(),
)
BAD_VALUES = [np.nan, np.inf, -np.inf]


class _FixedCalculator(GoalChangeCalculator):
    """A custom goal-change calculator whose output is chosen by the test."""

    def __init__(self, delta_g):
        self._delta_g = delta_g

    def delta_g(self, state, candidate, feedback=None, *, lambda_ind, lambda_trans):
        return self._delta_g


def _state():
    return MotivationalState(
        G=np.array([0.8, 0.4, 0.7, 0.5]),
        M=np.full(SCHEMA.num_modulators, 0.5),
        schema=SCHEMA,
    )


def _action():
    return Action(
        id="a",
        goal_correlations=np.array([0.0, 0.0, 0.5, 0.0]),
        delta_g=np.zeros(SCHEMA.num_goals),
        schema=SCHEMA,
        metadata={"risk": 0.2, "opportunity": 0.4},
    )


def _decision(calculator=None):
    return MagusDecision(
        DecisionProfile(name="test", schema=SCHEMA),
        goal_change_calculator=calculator,
    )


def test_default_calculator_still_produces_a_finite_update():
    result = _decision().decide(_state(), [_action()])

    assert result.action.id == "a"
    assert result.proposed_delta_g.shape == (SCHEMA.num_goals,)
    assert np.all(np.isfinite(result.proposed_delta_g))


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_decide_rejects_non_finite_update_from_custom_calculator(bad_val):
    delta = np.zeros(SCHEMA.num_goals)
    delta[-1] = bad_val
    decision = _decision(_FixedCalculator(delta))

    with pytest.raises(ValueError, match="delta_g"):
        decision.decide(_state(), [_action()])


def test_propose_delta_g_rejects_wrong_length_from_custom_calculator():
    decision = _decision(_FixedCalculator(np.zeros(SCHEMA.num_goals + 1)))

    with pytest.raises(ValueError, match="Delta G vector must have length"):
        decision.propose_delta_g(_state(), _action())