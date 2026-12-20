"""Learn average action effects from previously observed outcomes.

The learner is application-independent. Applications provide a context
category when submitting each ActionObservation.

Cold start:
    An unseen action/context/metric group returns a mean of 0.0 and a
    count of 0 observations. The zero is only a neutral baseline; it
    is not treated as an observed effect.

Only explicitly observed metrics are learned. Missing metrics are never
interpreted as zero.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from core.outcomes import ActionObservation


COLD_START_MEAN = 0.0


@dataclass(frozen=True)
class ActionEffectEstimate:
    """Running estimate for one action, context, and metric."""

    count: int
    mean: float


class ActionEffectLearner:
    """Estimate observed action effects using per-group running means.

    Estimates are grouped independently by:
        (action_id, context_category, metric_name)

    Observation execution IDs are used as deduplication IDs. Replaying
    an identical observation is harmless. Reusing an ID with different
    observation data or a different context raises ValueError.
    """

    def __init__(self) -> None:
        self._estimates: dict[
            tuple[str, str, str], ActionEffectEstimate
        ] = {}
        self._seen_observations: dict[
            str, tuple[ActionObservation, str]
        ] = {}

    @staticmethod
    def _validate_context_category(context_category: str) -> None:
        if (
            not isinstance(context_category, str)
            or not context_category.strip()
        ):
            raise ValueError(
                "context_category must be a non-empty string"
            )

    def update(
        self,
        observation: ActionObservation,
        context_category: str,
    ) -> bool:
        """Learn from an observation.

        Returns True if measured effects were newly learned. Returns
        False for duplicate observations or observations with no effects.
        """
        if not isinstance(observation, ActionObservation):
            raise ValueError(
                "observation must be an ActionObservation"
            )

        self._validate_context_category(context_category)

        observation_id = observation.execution_id
        previous = self._seen_observations.get(observation_id)

        if previous is not None:
            previous_observation, previous_context = previous
            if (
                previous_observation != observation
                or previous_context != context_category
            ):
                raise ValueError(
                    "observation ID was already used with different data "
                    f"or context: {observation_id}"
                )
            return False

        # Empty observations contain no measured effects.
        # Remember their IDs for deduplication, but do not count them
        # as newly learned observations.
        if not observation.observed_effects:
            self._seen_observations[observation_id] = (
                observation,
                context_category,
            )
            return False

        for metric_name, value in observation.observed_effects.items():
            if not isinstance(metric_name, str) or not metric_name.strip():
                raise ValueError("metric names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"observed effect for {metric_name!r} must be numeric"
                )
            if not isfinite(value):
                raise ValueError(
                    f"observed effect for {metric_name!r} must be finite"
                )

        # Validate first, then update all metrics.
        for metric_name, value in observation.observed_effects.items():
            key = (
                observation.action_id,
                context_category,
                metric_name,
            )
            current = self._estimates.get(
                key,
                ActionEffectEstimate(
                    count=0,
                    mean=COLD_START_MEAN,
                ),
            )

            new_count = current.count + 1
            new_mean = current.mean + (
                float(value) - current.mean
            ) / new_count

            self._estimates[key] = ActionEffectEstimate(
                count=new_count,
                mean=new_mean,
            )

        self._seen_observations[observation_id] = (
            observation,
            context_category,
        )
        return True

    def update_many(
        self,
        observations: Iterable[tuple[ActionObservation, str]],
    ) -> int:
        """Replay observations with their context categories.

        Returns the number of newly learned observations. Duplicate
        observations are ignored.
        """
        learned = 0
        for observation, context_category in observations:
            if self.update(observation, context_category):
                learned += 1
        return learned

    def get_estimate(
        self,
        action_id: str,
        context_category: str,
        metric_name: str,
    ) -> ActionEffectEstimate:
        """Return the learned estimate or the documented cold-start value."""
        for value, field_name in (
            (action_id, "action_id"),
            (metric_name, "metric_name"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        self._validate_context_category(context_category)

        return self._estimates.get(
            (action_id, context_category, metric_name),
            ActionEffectEstimate(
                count=0,
                mean=COLD_START_MEAN,
            ),
        )

    @property
    def observation_count(self) -> int:
        """Number of unique observation IDs processed."""
        return len(self._seen_observations)
