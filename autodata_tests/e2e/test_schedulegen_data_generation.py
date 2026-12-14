# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate and validate a GR1T2 nut-pouring demonstration for each ScheduleGen layout."""

import h5py
import json
from pathlib import Path

import pytest

from autodata_tests.utils.constants import TestPaths
from autodata_tests.utils.subprocess import run_subprocess
from autodata_tests.utils.utils import report_metrics


@pytest.mark.with_subprocess
@pytest.mark.parametrize(
    ("planner", "profile", "crossed"),
    [
        pytest.param("gr1t2_planning.yaml", "gr1t2_nut_pour_schedulegen.yaml", False, id="normal"),
        pytest.param("gr1t2_cross_planning.yaml", "gr1t2_nut_pour_schedulegen_cross_overlap.yaml", True, id="cross"),
    ],
)
def test_gr1t2_nut_pour_schedulegen(tmp_path, planner, profile, crossed):
    """Each planner must check collisions and produce a valid, successful episode."""
    source = Path(TestPaths.repo_root) / "datasets/annotated_datasets/dataset_gr1t2_nut_pour_schedulegen_annotated.hdf5"
    output = tmp_path / "generated.hdf5"
    result = tmp_path / "result.json"
    run_subprocess([
        TestPaths.python_path,
        TestPaths.generate_dataset_script,
        "--alg",
        "schedulegen",
        "--env_name",
        "AutoData-NutPour-GR1T2-ScheduleGen-v0",
        "--external_callback",
        "autodata_examples.gr1t2_nut_pour:register",
        "--physics_backend",
        "physx",
        "--task_descriptor",
        str(Path(TestPaths.tasks_dir) / "gr1t2_nut_pour_schedulegen.yaml"),
        "--embodiment",
        str(Path(TestPaths.embodiments_dir) / "gr1t2_schedulegen.yaml"),
        "--robot_planning",
        str(Path(TestPaths.embodiments_dir) / planner),
        "--env_profile",
        str(Path(TestPaths.env_profiles_dir) / profile),
        "--input_file",
        str(source),
        "--output_file",
        str(output),
        "--record_metric_inputs",
        "--result_file",
        str(result),
        "--generation_num_trials",
        "1",
        "--generation_max_failures",
        "10",
        "--num_envs",
        "1",
        "--device",
        "cuda:0",
        "--viz",
        "none",
    ])

    report = report_metrics(str(output), str(result), "--check_arrays", "--source", str(source))
    assert report["num_valid_episodes"] == report["num_episodes"] == 1, report["check_failures"]
    final_success = report["metrics"]["final_success_rate"]
    assert final_success.get("value") == 1.0, final_success
    with h5py.File(output, "r") as dataset:
        objects = next(iter(dataset["data"].values()))["initial_state/rigid_object"]
        beaker_x = objects["sorting_beaker/root_pose"][0, 0]
        bowl_x = objects["sorting_bowl/root_pose"][0, 0]
        assert beaker_x > bowl_x if crossed else beaker_x < bowl_x
    attempts = json.loads(result.read_text())["attempts"]
    successful = next(attempt for attempt in attempts if attempt["success"])
    assert int(successful["diagnostics"]["full_state_self_collision_samples"]) > 0
