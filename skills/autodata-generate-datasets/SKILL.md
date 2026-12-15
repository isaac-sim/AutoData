---
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: autodata-generate-datasets
description: Generate amplified robot-demonstration datasets with NVIDIA AutoData. Record and annotate demonstrations, author task-descriptor / embodiment / environment-profile YAML, run generate_dataset.py, and validate the resulting HDF5 datasets. Use for MimicGen, DexMimicGen, SkillGen and ScheduleGen demonstration generation, including collision-aware multi-arm planning in the Isaac Lab / Isaac Sim stack. Do not use for general Isaac Lab RL policy training, teleoperation hardware setup, or non-Isaac data pipelines.
---

# AutoData: Generate Datasets

## When to Use This Skill

Use this skill when a user wants to produce robot-demonstration training data with
**NVIDIA AutoData** — the framework that amplifies a small set of annotated human
demonstrations into large, diverse HDF5 datasets using parallel Isaac Lab simulation.

Trigger this skill when the user asks to:

- Generate or amplify a dataset with AutoData, MimicGen, DexMimicGen, SkillGen or ScheduleGen.
- Record or annotate source demonstrations for data generation.
- Author or edit a task-descriptor, embodiment, or environment-profile YAML.
- Choose which generation algorithm or container an embodiment/task needs.
- Validate a generated HDF5 dataset.

Do **not** trigger this skill for: training an RL policy in Isaac Lab (PPO/cartpole/etc.),
setting up teleoperation hardware (Apple Vision Pro, VR), building/debugging cuRobo CUDA
kernels, generic host setup (NVIDIA Container Toolkit install), or non-Isaac data pipelines
(e.g. converting a ROS bag to HDF5).

## Prerequisites (state these before starting)

AutoData runs on a Linux host with an NVIDIA GPU, inside its Docker dev container or in the repo's uv
environment. Both install the repository's `uv.lock`. In the container, the repo is mounted at
`/workspaces/autodata`; `python` uses the locked environment at `/opt/autodata/.venv`.
In the native uv environment (Linux x86_64 only), use `uv run --no-sync python` from the repo root.
If neither is available, tell the user to start the container or create the environment first:

```bash
./docker/run_docker.sh           # default dev container
./docker/run_docker.sh -c        # cuRobo for SkillGen and ScheduleGen
uv sync --locked                 # native uv environment
uv sync --locked --group curobo  # native uv with cuRobo for SkillGen and ScheduleGen
```

For native cuRobo, follow the [installation guide](../../docs/pages/quickstart/installation.rst)
to set up CUDA Toolkit 12.8 and `nvcc` before syncing.
The first Docker build can take about 30 minutes and requires an NGC login (`docker login nvcr.io`).
Do not attempt to provision hardware or set up either environment yourself — surface the requirement
and let the user do it.

## Workflow

AutoData follows a four-stage loop: **record -> annotate -> generate -> validate**.
Most requests touch the last two stages (a pre-annotated dataset already exists).

### Step 1 — Pick the generation algorithm and container

Choose based on the robot embodiment and task. See `references/algorithm-selection.md` for the
full decision guide.

| Algorithm | Use for | Container |
|-----------|---------|-----------|
| `mimicgen` | Single-arm tasks (e.g. Franka cube stacking) | default (`./docker/run_docker.sh`) |
| `dexmimicgen` | Coordinated arms without motion planning (e.g. GR-1 or G1 pick-and-place) | default |
| `skillgen` | Collision-aware transitions for a single Franka arm | cuRobo |
| `schedulegen` | Collision-aware planning and scheduling across arms (GR1T2 nut pouring) | cuRobo |

### Step 2 — Assemble the configuration

A generation run is driven by declarative YAML:

- **Task descriptor** — subtask order, `subtask_term_signal`, `selection_strategy` (+ kwargs),
  `action_noise`, interpolation, and a `generation_policy` block (`seed`, `num_trials`,
  `guarantee_success`, `keep_failed`, ...). See `assets/franka_cube_stack.example.yaml` and
  `references/yaml-config-guide.md`.
- **Embodiment** — robot kinematics config (e.g. `franka_ik_rel.yaml`, `gr1_ik_abs.yaml`,
  `g1_ik_abs.yaml`).
- **Environment profile** (optional) — apply a profile to create a task variant without
  defining a new simulation environment.
- **Robot planning** (ScheduleGen only) — pass the planning groups and collision model
  with `--robot_planning`. Keep the planner and environment profile for the same layout.

Start from the shipped examples in `autodata_examples/` (`tasks/`, `embodiments/`,
`env_profiles/`) and adapt rather than writing from scratch.

### Step 3 — Generate

For **ScheduleGen**, use `scripts/generate_dataset.py` directly. Follow the
[normal and cross generation and validation commands](references/cli-reference.md#schedulegen-gr1t2-nut-pouring).

For MimicGen, DexMimicGen and SkillGen, use the bundled helper. It respects `VIRTUAL_ENV` or
`CONDA_PREFIX`, including the container's default `VIRTUAL_ENV=/opt/autodata/.venv`. On the host
without an active environment, it prefers the repo's `.venv` over ambient Python. The replay
helper uses the same selection. The generation helper requires `--alg`, `--task`, `--embodiment`
and `--input`. Use `--env-name`, `--output`, `--trials` and `--num-envs` for a reproducible run.

Quickstart happy path (10 Franka cube-stacking demos with MimicGen):

```bash
skills/autodata-generate-datasets/scripts/run_generation.sh \
    --viz none \
    --env-name IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --alg mimicgen \
    --trials 10 \
    --num-envs 10 \
    --task autodata_examples/tasks/franka_cube_stack.yaml \
    --embodiment autodata_examples/embodiments/franka_ik_rel.yaml \
    --input ./datasets/annotated_datasets/dataset_franka_annotated.hdf5 \
    --output ./datasets/generated_dataset_franka_quickstart.hdf5
```

The helper's `--num-envs` sets the number of parallel Isaac Lab environments.

The bundled `skills/autodata-generate-datasets/scripts/run_generation.sh` helper validates the completed output
automatically (see its `--help`).

### Step 4 — Validate

Confirm the generated HDF5 is well-formed before using it for training. In the native uv environment,
prefix `python` with `uv run --no-sync`:

```bash
HDF5_USE_FILE_LOCKING=FALSE python scripts/validate_dataset.py ./datasets/generated_dataset_franka_quickstart.hdf5
```

The script exits non-zero if any file is invalid, so an agent can gate on the result.
`validate_dataset.py` accepts multiple files / globs and prints a per-file summary (episode
count, env id, sim args) followed by any issues.

### Step 5 — Replay (optional)

To view a generated Franka dataset in Kit, use the bundled helper:

```bash
bash skills/autodata-generate-datasets/scripts/replay_franka_generation.sh \
    datasets/generated_dataset_franka_quickstart.hdf5
```


### Step 6 (optional, earlier stages) — Record and annotate

If no annotated source dataset exists yet:

- **Record** teleop demonstrations (see the product's workflow docs for the recording step).
- **Annotate** subtask signals with `scripts/annotate_demos.py` (`--env_name`,
  `--task_descriptor`, `--embodiment`, `--input_file`, `--output_file`). Interactive controls:
  `N` play/resume, `B` pause, `S` mark a subtask signal, `Q` skip episode. Pass `--auto`
  (with `--viz none` supported) to annotate termination signals without keyboard input;
  `--signal_obs_group` selects the observation group (default `subtask_terms`).
  Mark skill starts manually for SkillGen and ScheduleGen.
- For a raw GR1T2 nut-pouring recording, follow the
  [manual annotation commands](../../docs/pages/workflows/schedulegen/step_2_annotate_demonstrations.rst).
  Register the environment with `--external_callback autodata_examples.gr1t2_nut_pour:register`
  and use the recording's physics backend and profile.

## Common Pitfalls

- **Cross layout** — the GR1T2 cross planner checks the moving arm and hand groups, not the whole robot.
- **Skipping validation** — always run `validate_dataset.py` before treating a dataset as ready.
- **Malformed final subtask** — the last subtask in a task descriptor has no `subtask_term_signal`
  and a `[0, 0]` term offset (it ends the trajectory). Preserve that convention when editing.

## References

- `references/algorithm-selection.md` — choose an algorithm by arm count and planning needs.
- `references/cli-reference.md` — condensed reference for the three CLI scripts and all flags.
- `references/yaml-config-guide.md` — annotated task-descriptor / embodiment / env-profile fields.
- `assets/franka_cube_stack.example.yaml` — copy-adaptable task-descriptor fixture.
