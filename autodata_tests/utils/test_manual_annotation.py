# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recreate bundled annotation boundaries through manual marking callbacks without a viewer."""

import ast
import h5py
import time
import torch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autodata_core.pool import DataGenInfoPool
from autodata_interfaces.tasks.segment_spec import SegmentEventPoint
from autodata_interfaces.tasks.task_descriptor import TaskDescriptor
from autodata_interfaces.tasks.task_descriptor_utils import resolve_task_algorithm
from autodata_tests.utils.constants import TestPaths


@pytest.fixture
def annotation_callbacks():
    """Load only callbacks so importing the entry point does not start Isaac Sim."""
    script = Path(TestPaths.scripts_dir) / "annotate_demos.py"
    tree = ast.parse(script.read_text())
    names = {
        "_build_signal_names",
        "mark_subtask_cb",
        "annotate_episode_in_manual_mode",
        "_play_recorded_step",
        "replay_episode",
    }
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *definitions],
        type_ignores=[],
    )
    namespace = {"torch": torch, "time": time, "SegmentEventPoint": SegmentEventPoint}
    exec(compile(ast.fix_missing_locations(module), str(script), "exec"), namespace)
    return namespace


@pytest.mark.parametrize(
    "dataset,descriptor",
    [
        ("annotated_dataset_franka_stack_mimicgen.hdf5", "franka_cube_stack.yaml"),
        ("annotated_dataset_franka_stack_skillgen.hdf5", "franka_cube_stack_skillgen.yaml"),
        ("annotated_dataset_gr1_pick_place_dexmimicgen.hdf5", "gr1_pick_place.yaml"),
        ("annotated_dataset_g1_pick_place_dexmimicgen.hdf5", "g1_pick_place.yaml"),
        ("annotated_dataset_franka_rope_softmimicgen.hdf5", "franka_rope_softmimicgen.yaml"),
        ("annotated_dataset_franka_rope_softmimicgen_newton.hdf5", "franka_rope_softmimicgen.yaml"),
        ("dataset_gr1t2_nut_pour_schedulegen_annotated.hdf5", "gr1t2_nut_pour_schedulegen.yaml"),
    ],
)
def test_manual_callbacks_recreate_bundled_annotations(dataset, descriptor, annotation_callbacks):
    namespace = annotation_callbacks
    task_path = str(Path(TestPaths.tasks_dir) / descriptor)
    task = TaskDescriptor.from_yaml(task_path)
    algorithm = resolve_task_algorithm(None, task_path)
    signals = namespace["_build_signal_names"](task, algorithm in ("skillgen", "schedulegen"))
    source = Path(TestPaths.test_data_dir) / dataset
    if descriptor == "gr1t2_nut_pour_schedulegen.yaml":
        source = Path(TestPaths.repo_root) / "datasets/annotated_datasets" / dataset

    with h5py.File(source) as data:
        for demo in data["data"].values():
            count = len(demo["actions"])
            expected = demo["obs/datagen_info"]
            marks = iter([
                [
                    DataGenInfoPool._find_first_rising_edge(expected[group][name][:], signal_name=name)
                    for group, name in arm_signals
                ]
                for arm_signals in signals.values()
                if arm_signals
            ])

            def replay(env, episode, success_term):
                for index in next(marks):
                    namespace["current_action_index"] = index
                    namespace["mark_subtask_cb"]()
                return True

            namespace["replay_episode"] = replay
            annotated = SimpleNamespace(data={"obs": {"datagen_info": {}}})
            env = SimpleNamespace(recorder_manager=SimpleNamespace(get_episode=lambda index: annotated))
            episode = SimpleNamespace(data={"actions": torch.empty(count, 0)})
            assert namespace["annotate_episode_in_manual_mode"](env, episode, None, signals)
            for arm_signals in signals.values():
                for group, name in arm_signals:
                    actual = annotated.data["obs"]["datagen_info"][group][name]
                    # Automatic task flags may toggle; manual marks stay true. Both must locate the same boundary.
                    assert actual.shape == (count,) and actual.dtype == torch.bool
                    assert DataGenInfoPool._find_first_rising_edge(actual, signal_name=name) == (
                        DataGenInfoPool._find_first_rising_edge(expected[group][name][:], signal_name=name)
                    )


def test_manual_annotation_reports_replay_and_mark_failures_separately(annotation_callbacks, capsys):
    """Distinguish a mark-count retry from a failed replay with all marks entered."""
    attempts = iter([(True, []), (False, [1])])

    def replay(env, episode, success_term):
        succeeded, marks = next(attempts)
        annotation_callbacks["marked_subtask_action_indices"].extend(marks)
        return succeeded

    annotation_callbacks["replay_episode"] = replay
    signals = {"left": [("subtask_term_signals", "grasp")]}
    assert not annotation_callbacks["annotate_episode_in_manual_mode"](None, None, None, signals)
    output = capsys.readouterr().out
    assert "0 marks" in output
    assert "failed the task success check" in output
    assert "1/1 marks" in output


@pytest.mark.parametrize("mode", [None, "states"])
@pytest.mark.parametrize("has_rtx_sensors", [False, True])
def test_recorded_state_annotation_preserves_action_alignment(annotation_callbacks, mode, has_rtx_sensors):
    """The state saved after action i is the observation for the next mark."""
    annotation_callbacks.update(
        args_cli=SimpleNamespace(replay_mode=mode, reset_sim_buffer_each_episode=False),
        is_paused=False,
        skip_episode=False,
    )
    data = {
        "initial_state": 0,
        "actions": torch.tensor([[1.0], [2.0]]),
        "processed_actions": torch.tensor([[0.9], [1.8]]),
        "states": [1, 2],
    }
    episode = SimpleNamespace(data=data, get_state=lambda i: data["states"][i] if i < len(data["states"]) else None)
    env = Mock(device="cpu", has_rtx_sensors=has_rtx_sensors, step_dt=0.05)
    env.sim.has_gui = False
    env.recorder_manager.get_episode.return_value.data = {}
    env.scene.reset_to.side_effect = lambda state, **kwargs: setattr(env, "pose", state)
    updates = []
    env.observation_manager.compute.side_effect = lambda **kwargs: updates.append(env.scene.update.call_count)
    env.pose = 0
    marks = []
    success = SimpleNamespace(func=lambda env: [env.pose == 2], params={})
    assert annotation_callbacks["replay_episode"](env, episode, success, lambda i: marks.append((i, env.pose)))
    assert marks == [(0, 0), (1, 1)]
    assert updates == ([1, 2] if has_rtx_sensors else [0, 0])
    torch.testing.assert_close(env.recorder_manager.get_episode(0).data["processed_actions"], data["processed_actions"])
    env.step.assert_not_called()
    assert env.recorder_manager.record_pre_step.call_count == env.recorder_manager.record_post_step.call_count == 2


@pytest.mark.parametrize("mode", [None, "actions"])
def test_annotation_simulates_actions_when_requested_or_states_are_missing(annotation_callbacks, mode):
    """Use physics for action-only recordings and explicit action replay."""
    annotation_callbacks.update(
        args_cli=SimpleNamespace(replay_mode=mode, reset_sim_buffer_each_episode=False),
        is_paused=False,
        skip_episode=False,
    )
    episode = SimpleNamespace(data={"initial_state": {}, "actions": torch.tensor([[1.0]])})
    if mode == "actions":
        episode.data["states"] = {"recorded": torch.tensor([1.0])}
    env = Mock(device="cpu")
    assert annotation_callbacks["replay_episode"](env, episode)
    env.step.assert_called_once()
    env.scene.reset_to.assert_not_called()
