<!--
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Algorithm Selection Guide

For rigid-object tasks, choose by arm count and whether the transitions need motion planning.
DexMimicGen coordinates subtasks across arms. ScheduleGen also plans the transits and
schedules the arms to avoid collisions and respect task order.

| Algorithm | Arms | Motion planning | Container | Example task / embodiment |
|-----------|------|-----------------|-----------|---------------------------|
| `mimicgen` | Single | No | default | `IsaacContrib-Stack-Cube-Franka-IK-Rel`, `franka_cube_stack.yaml` / `franka_ik_rel.yaml` |
| `dexmimicgen` | Multi / bimanual | No | default | `gr1_pick_place.yaml` / `gr1_ik_abs.yaml`; `g1_pick_place.yaml` / `g1_ik_abs.yaml` |
| `skillgen` | Single-arm Franka (current release) | Yes (cuRobo) | `-c` (cuRobo) | `franka_bin_stack_skillgen.yaml` / `franka_ik_rel_skillgen.yaml` |
| `schedulegen` | Multi / bimanual | Yes (cuRobo) | `-c` (cuRobo) | `gr1t2_nut_pour_schedulegen.yaml` / `gr1t2_schedulegen.yaml` |

For SkillGen and ScheduleGen, use `./docker/run_docker.sh -c` or the native uv `curobo` group.
For ScheduleGen, select the [matching planner and environment profile](cli-reference.md#schedulegen-gr1t2-nut-pouring)
for the normal or cross layout.
