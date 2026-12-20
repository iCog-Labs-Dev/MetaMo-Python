# Action-Effect Learning

## Overview

The `learning` module provides a reusable component that estimates the average effects of actions from observed outcomes.

Estimates are grouped by:

- Action ID
- Application-defined context category
- Metric name

Each estimate maintains an observation count and a running mean.

## Behavior

- Unseen groups return a cold-start mean of `0.0` with a count of `0`.
- Only explicitly observed metrics are learned.
- Missing metrics and pending executions are not treated as zero.
- Running means are updated incrementally as new observations arrive.
- Observation execution IDs prevent duplicate learning.
- Measured zero values are valid observations.

## Application Integrations

- **Gridworld:** Classifies the situation before an action and submits its observed effects.
- **Research Assistant:** Learns from completed execution records and skips pending ones.

## Synthetic Experiment

Run from the repository root:

```bash
python -m examples.action_effect_learning
```

The experiment trains on three observations and evaluates against two separate held-out observations.

| Measurement | Cold start | Learned |
|---|---:|---:|
| Mean absolute error | 1.0 | 0.1 |

In this synthetic experiment, the learned estimate achieves a 90% lower mean absolute error than the cold-start baseline on the held-out observations.

## Tests

Run the focused tests:

```bash
python -m pytest -q tests/test_action_effects.py tests/test_gridworld_action_learning.py tests/test_research_assistant_action_learning.py
```

## Scope

The learner estimates action effects only. It does not modify motivational weights, action rankings, or action selection.