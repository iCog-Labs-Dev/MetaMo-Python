from learning.action_effects import ActionEffectLearner
from applications.research_assistant.outcomes.learning import (
    learn_completed_records,
    get_research_assistant_action_effect_estimate,
)
from applications.research_assistant.outcomes.recorder import OutcomeRecorder
from applications.research_assistant.outcomes.records import FeedbackCategory


def complete_execution(recorder, action_id, feedback):
    """Create an execution and attach explicit feedback."""
    record = recorder.create_execution(action_id)
    recorder.mark_response_generated(record.execution_id)
    return recorder.record_feedback(record.execution_id, feedback)


def test_pending_records_are_not_learned():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    pending = recorder.create_execution("safe_answer")

    learned = learn_completed_records(
        learner,
        [pending],
        "general",
    )

    assert learned == 0
    assert learner.observation_count == 0

    estimate = learner.get_estimate(
        "safe_answer",
        "general",
        "feedback_received",
    )
    assert estimate.count == 0
    assert estimate.mean == 0.0


def test_completed_record_updates_estimate():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    completed = complete_execution(
        recorder,
        "safe_answer",
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    learned = learn_completed_records(
        learner,
        [completed],
        "general",
    )

    assert learned == 1

    estimate = learner.get_estimate(
        "safe_answer",
        "general",
        "feedback_received",
    )
    assert estimate.count == 1
    assert estimate.mean == completed.observation.observed_effects[
        "feedback_received"
    ]


def test_different_actions_have_independent_estimates():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    safe_answer = complete_execution(
        recorder,
        "safe_answer",
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )
    ask_question = complete_execution(
        recorder,
        "ask_clarifying_question",
        FeedbackCategory.CLARIFICATION_RESOLVED,
    )

    learned = learn_completed_records(
        learner,
        [safe_answer, ask_question],
        "general",
    )

    assert learned == 2

    safe_estimate = learner.get_estimate(
        "safe_answer",
        "general",
        "feedback_received",
    )
    question_estimate = learner.get_estimate(
        "ask_clarifying_question",
        "general",
        "feedback_received",
    )
    clarification_estimate = learner.get_estimate(
        "ask_clarifying_question",
        "general",
        "clarification_resolution",
    )

    assert safe_estimate.count == 1
    assert question_estimate.count == 1
    assert clarification_estimate.count == 1
    assert clarification_estimate.mean == 1.0


def test_replaying_completed_record_does_not_double_count():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    completed = complete_execution(
        recorder,
        "safe_answer",
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    first_learned = learn_completed_records(
        learner,
        [completed],
        "general",
    )
    second_learned = learn_completed_records(
        learner,
        [completed],
        "general",
    )

    estimate = learner.get_estimate(
        "safe_answer",
        "general",
        "feedback_received",
    )

    assert first_learned == 1
    assert second_learned == 0
    assert estimate.count == 1
    assert learner.observation_count == 1


def test_pending_and_completed_records_can_be_processed_together():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    pending = recorder.create_execution("safe_answer")
    completed = complete_execution(
        recorder,
        "safe_answer",
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    learned = learn_completed_records(
        learner,
        [pending, completed],
        "general",
    )

    estimate = learner.get_estimate(
        "safe_answer",
        "general",
        "feedback_received",
    )

    assert learned == 1
    assert estimate.count == 1
    assert learner.observation_count == 1


def test_research_assistant_adapter_retrieves_learned_estimate():
    recorder = OutcomeRecorder()
    learner = ActionEffectLearner()

    completed = complete_execution(
        recorder,
        "safe_answer",
        FeedbackCategory.USEFULNESS_CONFIRMED,
    )

    learn_completed_records(learner, [completed], "general")

    estimate = get_research_assistant_action_effect_estimate(
        learner,
        "safe_answer",
        "general",
        "feedback_received",
    )

    assert estimate.count == 1
    assert estimate.mean == completed.observation.observed_effects[
        "feedback_received"
    ]


def test_research_assistant_adapter_returns_cold_start_for_unseen_estimate():
    learner = ActionEffectLearner()

    estimate = get_research_assistant_action_effect_estimate(
        learner,
        "safe_answer",
        "general",
        "feedback_received",
    )

    assert estimate.count == 0
    assert estimate.mean == 0.0
