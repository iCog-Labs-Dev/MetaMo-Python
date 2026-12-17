import numpy as np
import pytest

from category.bimonad import MetaMoPseudoBimonad
from category.functors import AppraisalComonad, DecisionMonad
from category.laws import LawMode, RuntimeLawPolicy
from core.decision import CandidateScoreBreakdown, DecisionResult
from core.schema import MagusGoalSchema, ModulatorSchema, MotivationSchema
from core.state import Action, MotivationalState

SCHEMA = MotivationSchema(
    goals=MagusGoalSchema(primary_goals=("task",)),
    modulators=ModulatorSchema(),
)
BAD_VALUES = [np.nan, np.inf, -np.inf]


class _IdentityAppraisal(AppraisalComonad):
    """Appraisal stub that leaves the state unchanged."""

    def extract(self, state):
        return state

    def appraise(self, state, stimulus):
        return state.copy()


class _TupleDecision(DecisionMonad):
    """Third-party decision monad using the old (action, delta_g) tuple API."""

    def __init__(self, delta_g):
        self.delta_g = delta_g

    def unit(self, state):
        return state

    def decide(self, state, candidates, feedback=None):
        return candidates[0], self.delta_g


class _ResultDecision(DecisionMonad):
    """Decision monad that returns a DecisionResult with a test-chosen Delta G."""

    def __init__(self, delta_g):
        self.delta_g = delta_g

    def unit(self, state):
        return state

    def decide(self, state, candidates, feedback=None):
        action = candidates[0]
        breakdown = CandidateScoreBreakdown(
            action_id=action.id,
            primary_goal_contributions={},
            anti_goal_penalties={},
            individuation_adjustment=0.0,
            transcendence_adjustment=0.0,
            total_score=0.0,
        )
        return DecisionResult(
            action=action,
            proposed_delta_g=self.delta_g,
            chosen_score=breakdown,
            candidate_scores=(breakdown,),
        )


def _state():
    return MotivationalState(
        G=np.array([0.8, 0.4, 0.6]),
        M=np.full(SCHEMA.num_modulators, 0.5),
        schema=SCHEMA,
    )


def _candidates():
    return [
        Action(
            id="a",
            goal_correlations=np.zeros(SCHEMA.num_goals),
            delta_g=np.zeros(SCHEMA.num_goals),
            schema=SCHEMA,
        )
    ]


def _make_bimonad(decision):
    return MetaMoPseudoBimonad(
        _IdentityAppraisal(),
        decision,
        law_policy=RuntimeLawPolicy(
            lax_distributive=LawMode.OBSERVE,
            contractive=LawMode.DISABLED,
        ),
    )


def _spy_on_safety_steps(monkeypatch, bimonad):
    """Record calls to damping and projection while keeping their behavior."""
    calls = []
    policy_class = type(bimonad.stability_policy)
    original_damping = policy_class.apply_homeostatic_damping
    original_projection = policy_class.project_to_safe_region

    def damping(self, *args, **kwargs):
        calls.append("damping")
        return original_damping(self, *args, **kwargs)

    def projection(self, *args, **kwargs):
        calls.append("projection")
        return original_projection(self, *args, **kwargs)

    monkeypatch.setattr(policy_class, "apply_homeostatic_damping", damping)
    monkeypatch.setattr(policy_class, "project_to_safe_region", projection)
    return calls


def _bad_update(bad_val):
    delta = np.zeros(SCHEMA.num_goals)
    delta[-1] = bad_val
    return delta


def test_valid_goal_update_still_reaches_the_safety_steps(monkeypatch):
    bimonad = _make_bimonad(_TupleDecision(np.zeros(SCHEMA.num_goals)))
    calls = _spy_on_safety_steps(monkeypatch, bimonad)

    action, next_state = bimonad.step(
        _state(), object(), _candidates(), record_diagnostics=False
    )

    assert action.id == "a"
    assert np.all(np.isfinite(next_state.G))
    assert "damping" in calls and "projection" in calls


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_step_rejects_non_finite_tuple_decision_update_before_safety_steps(
    monkeypatch, bad_val
):
    bimonad = _make_bimonad(_TupleDecision(_bad_update(bad_val)))
    calls = _spy_on_safety_steps(monkeypatch, bimonad)

    with pytest.raises(ValueError, match="delta_g"):
        bimonad.step(_state(), object(), _candidates(), record_diagnostics=False)

    assert calls == []  # rejected before damping or projection ran


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_step_rejects_non_finite_decision_result_update_before_safety_steps(
    monkeypatch, bad_val
):
    bimonad = _make_bimonad(_ResultDecision(_bad_update(bad_val)))
    calls = _spy_on_safety_steps(monkeypatch, bimonad)

    with pytest.raises(ValueError, match="delta_g"):
        bimonad.step(_state(), object(), _candidates(), record_diagnostics=False)

    assert calls == []


@pytest.mark.parametrize("bad_val", BAD_VALUES)
def test_state_from_delta_rejects_non_finite_update_before_safety_steps(
    monkeypatch, bad_val
):
    bimonad = _make_bimonad(_TupleDecision(np.zeros(SCHEMA.num_goals)))
    calls = _spy_on_safety_steps(monkeypatch, bimonad)

    with pytest.raises(ValueError, match="delta_g"):
        bimonad._state_from_delta(_state(), _bad_update(bad_val))

    assert calls == []


def test_wrong_length_update_is_rejected_before_safety_steps(monkeypatch):
    bimonad = _make_bimonad(_TupleDecision(np.zeros(SCHEMA.num_goals + 1)))
    calls = _spy_on_safety_steps(monkeypatch, bimonad)

    with pytest.raises(ValueError, match="Delta G vector must have length"):
        bimonad.step(_state(), object(), _candidates(), record_diagnostics=False)

    assert calls == []