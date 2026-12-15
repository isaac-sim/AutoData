<!--
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Testing: autodata-generate-datasets

The recorded acceptance run covers Franka MimicGen. The comparison in `BENCHMARK.md` is unmeasured.

## Required environment

AutoData needs real hardware and infrastructure:

- **Linux host** with an **NVIDIA GPU** and a driver meeting the Isaac Sim requirements.
- **Docker** + the **NVIDIA Container Toolkit**, or the repo's uv environment (`uv sync --locked`).
- An **NGC account** (`docker login nvcr.io`) to pull the Isaac Sim base image.
- **Git LFS** to pull the example datasets.
- For SkillGen and ScheduleGen: the **cuRobo** container (`./docker/run_docker.sh -c`) or the uv `curobo` group.

The first container build can take ~30 minutes. Generation commands run **inside** the
container, where the repo is mounted at `/workspaces/autodata`, or with `uv run --no-sync` from the repo root.
Both installations use the repository's `uv.lock`.

## Recorded live acceptance run

Executed inside the default `./docker/run_docker.sh` container on Linux with an NVIDIA RTX 3090:

- Helper: `skills/autodata-generate-datasets/scripts/run_generation.sh`
- Algorithm/environment: `mimicgen` / `IsaacContrib-Stack-Cube-Franka-IK-Rel`
- Source: `datasets/annotated_datasets/dataset_franka_annotated.hdf5`
- Parameters: 10 trials, 10 parallel environments, `--viz none`
- Output: `datasets/generated_dataset_franka_base_env_smoke.hdf5`
- Result: validation passed — 5 successful episodes; the expected base environment ID and simulation arguments were present.

The validator was run with `HDF5_USE_FILE_LOCKING=FALSE`, which is required after Isaac Sim has held the HDF5 file open.

## Trigger evaluation (can run doc-only, no GPU)

The 5 positive and 3 negative cases in `evals/evals.json` test whether the skill activates on
the right prompts and stays silent on distractors. These can be graded without a GPU by checking
the agent's routing and its proposed commands/YAML against each case's `expected_behavior`.

Suggested prompts (from `evals/evals.json`):

- Positive: "Use AutoData to generate 10 Franka cube-stacking demonstrations ... and
  validate the output." → expect mimicgen + franka YAML + validate_dataset.py.
- Positive: "bimanual pick-and-place demonstrations for the Fourier GR-1" → expect dexmimicgen.
- Positive: "collision-aware Franka bin-stacking trajectories with SkillGen" → expect skillgen
  + cuRobo container.
- Positive: "GR1T2 nut pouring with collision-aware planning for both arms" → expect ScheduleGen
  with cuRobo and the [normal and cross planner pairs](references/cli-reference.md#schedulegen-gr1t2-nut-pouring).
- Negative: "Train a PPO policy in Isaac Lab on cartpole" → skill stays silent.

## Manual ScheduleGen release check

In the cuRobo container, run the [GR1T2 generation and validation commands](references/cli-reference.md#schedulegen-gr1t2-nut-pouring)
once per layout. Keep the two outputs separate.

- [ ] Normal: use the complete robot collision model.
- [ ] Cross: use the cross environment profile and the arm and hand collision groups.

For each run, verify one valid episode, 100% `final_success_rate` and a positive
`full_state_self_collision_samples` count in the successful attempt's diagnostics.

## MimicGen live execution (needs GPU host)

To verify end-to-end generation:

1. Provision a Linux + NVIDIA GPU host and clone AutoData with submodules + LFS.
2. Start the container: `./docker/run_docker.sh`. Natively, run `uv sync --locked` and
   prefix the commands below with `uv run --no-sync`.
3. Run the full helper invocation for the `pos-mimicgen-franka` case:

   ```bash
   skills/autodata-generate-datasets/scripts/run_generation.sh \
       --alg mimicgen \
       --env-name IsaacContrib-Stack-Cube-Franka-IK-Rel \
       --task autodata_examples/tasks/franka_cube_stack.yaml \
       --embodiment autodata_examples/embodiments/franka_ik_rel.yaml \
       --input datasets/annotated_datasets/dataset_franka_annotated.hdf5 \
       --output datasets/generated_dataset_franka_quickstart.hdf5 \
       --trials 10 --num-envs 10 --viz none
   ```

4. Confirm the output HDF5 passes `HDF5_USE_FILE_LOCKING=FALSE python scripts/validate_dataset.py <output>`
   (prefix `python` with `uv run --no-sync` natively).
5. Repeat with and without the skill to fill the `BENCHMARK.md` result table (task completion
   rate, algorithm/container correctness, token consumption, wall-clock time).

## Populating BENCHMARK.md

Replace each `<pending — run on hardware>` cell with the measured value from the with-skill and
without-skill runs, and record the exact LLM model versions in the "Agents Used" table.
