# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the AVP override against the relocated Isaac Lab G1 task."""

import importlib
import subprocess
import sys
import textwrap

import pytest

from autodata_utils import g1_avp_teleop


def test_avp_override_reaches_g1_task(monkeypatch):
    module = importlib.import_module("isaaclab_tasks.contrib.locomanip_pick_place.locomanipulation_g1_env_cfg")
    # Restore the task's original builder after the test.
    monkeypatch.setattr(module, "_build_g1_locomanipulation_pipeline", module._build_g1_locomanipulation_pipeline)

    g1_avp_teleop.install_g1_avp_teleop_patch_if_requested(
        ["--task", "IsaacContrib-PickPlace-Locomanipulation-G1-Abs", "--cloudxr_env", "avp"]
    )

    cfg = module.LocomanipulationG1EnvCfg()
    assert cfg.isaac_teleop.pipeline_builder is g1_avp_teleop._build_g1_avp_locomanipulation_pipeline


@pytest.mark.parametrize(
    ("profile", "expected_module"),
    [
        ("avp", "autodata_utils.g1_avp_teleop"),
        ("cloudxrjs", "isaaclab_tasks.contrib.locomanip_pick_place.locomanipulation_g1_env_cfg"),
    ],
)
def test_recorder_selects_input_on_first_config_load(profile, expected_module):
    # Start a new interpreter so sitecustomize sees the recorder arguments before Hydra imports the task.
    probe = textwrap.dedent("""
        import sys
        from isaaclab_tasks.utils import resolve_task_config

        task = sys.argv[sys.argv.index("--task") + 1]
        cfg, _ = resolve_task_config(task, "", overrides=[])
        actual = cfg.isaac_teleop.pipeline_builder.__module__
        assert actual == sys.argv[-1], f"Selected {actual}, expected {sys.argv[-1]}"
    """)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
            "--task",
            "IsaacContrib-PickPlace-Locomanipulation-G1-Abs",
            "--cloudxr_env",
            profile,
            expected_module,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
