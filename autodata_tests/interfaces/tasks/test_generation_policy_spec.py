# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :mod:`autodata_interfaces.tasks.generation_policy_spec`."""

import pytest

from autodata_interfaces.tasks.generation_policy_spec import GenerationPolicy


def test_generation_policy_defaults():
    p = GenerationPolicy()
    assert p.name == "demo"
    assert p.seed == 1
    assert p.num_trials == 10
    assert p.guarantee_success is True
    assert p.max_num_failures is None
    assert p.keep_failed is False
    assert p.source_dataset_path is None
    assert p.generation_path is None
    assert p.task_name is None
    assert p.use_skillgen is False
    assert p.use_navigation_controller is False
    assert p.reset_settling_steps == 0
    assert p.select_src_per_subtask is False
    assert p.select_src_per_arm is False
    assert p.transform_first_robot_pose is False
    assert p.interpolate_from_last_target_pose is True


def test_generation_policy_from_kwargs():
    p = GenerationPolicy(name="run", seed=42, num_trials=100, use_skillgen=True, reset_settling_steps=10)
    assert p.name == "run"
    assert p.seed == 42
    assert p.num_trials == 100
    assert p.use_skillgen is True
    assert p.reset_settling_steps == 10
    # Unspecified fields keep their defaults.
    assert p.guarantee_success is True
    assert p.interpolate_from_last_target_pose is True


def test_generation_policy_from_dict_unpacking():
    # This mirrors how TaskDescriptor.from_dict builds the policy: GenerationPolicy(**block).
    data = {"name": "x", "num_trials": 5, "keep_failed": True, "select_src_per_subtask": True}
    p = GenerationPolicy(**data)
    assert p.name == "x"
    assert p.num_trials == 5
    assert p.keep_failed is True
    assert p.select_src_per_subtask is True


def test_generation_policy_instances_are_independent():
    a = GenerationPolicy()
    b = GenerationPolicy()
    a.num_trials = 999
    assert b.num_trials == 10


@pytest.mark.parametrize(
    "guarantee_success, failure_budget, attempts, successes, pending, expected",
    [
        (True, None, 60, 0, 0, 5),
        (True, None, 60, 4, 1, 1),
        (True, 2, 7, 0, 0, 0),
        (True, 2, 6, 4, 0, 1),
        (True, 2, 4, 3, 2, 1),
        (False, None, 4, 0, 0, 1),
        (False, 2, 4, 0, 1, 0),
    ],
)
def test_attempt_limits_preserve_unlimited_retries_and_count_pending_episodes_only_against_attempts(
    guarantee_success, failure_budget, attempts, successes, pending, expected
):
    """An omitted cap preserves success retries; pending episodes count against attempt limits, not successes."""
    policy = GenerationPolicy(num_trials=5, guarantee_success=guarantee_success, max_num_failures=failure_budget)
    assert policy.remaining_attempts(attempts, successes, pending) == expected


@pytest.mark.parametrize("limit", [0, -1])
def test_navigation_hold_limit_must_be_positive(limit):
    with pytest.raises(AssertionError, match="max_navigation_hold_steps must be positive"):
        GenerationPolicy(max_navigation_hold_steps=limit)
