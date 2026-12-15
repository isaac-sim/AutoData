<!--
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CLI Reference

Run commands from `/workspaces/autodata` in the AutoData container. In a native uv
environment, run from the repository root and prefix `python` with `uv run --no-sync`.

## `scripts/generate_dataset.py`

Data-generation entrypoint. Composes a `Datastream` from the task-descriptor YAML, embodiment
YAML, live env, and HDF5 source dataset, then runs the selected generation algorithm.

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--alg <name>` | no | descriptor `algo` | Must match the task descriptor. `skillgen` and `schedulegen` require cuRobo. |
| `--input_file <path.hdf5>` | for recorded skills | — | Only fully motion-planned ScheduleGen tasks can omit the source. In that case, supply `--env_name` or `--env_profile`. |
| `--env_name <env_id>` | with `--external_callback` | from profile or dataset | Overrides the recorded environment. Must match `base_env` if a profile is supplied. |
| `--task_descriptor <yaml>` | yes | — | Task semantics: subtask order, signals, object refs, algo params. |
| `--embodiment <yaml>` | yes | — | Robot kinematics adapter config. |
| `--env_profile <yaml>` | no | — | Environment profile for a task variant. |
| `--robot_planning <yaml>` | ScheduleGen only | — | Required planning groups, collision geometry and cuRobo settings. |
| `--output_file <path.hdf5>` | no | `./datasets/output_dataset.hdf5` | Destination for generated demos. |
| `--generation_num_trials <N>` | no | `None` | Number of demos to generate. |
| `--num_envs <N>` | no | `1` | Number of parallel simulation environments. |
| `--result_file <path>` | no | — | Where to write the generation result summary. With `--record_metric_inputs`, an attempt log (`<stem>.<run id>.attempts.jsonl`) is written next to it. |
| `--record_metric_inputs` | no | off | Record what the dataset metrics read: per-step poses and task success, run metadata, and the attempt log. |
| `--pause_subtask` | no | off | Pause at subtask boundaries (debugging). |
| `--visualize_plan` | no | off | Visualize the SkillGen or ScheduleGen motion plan. |

The launcher also accepts Isaac Sim `AppLauncher` flags (e.g. `--viz kit`, `--viz none`).

### ScheduleGen: GR1T2 nut pouring

Use the cuRobo container (`./docker/run_docker.sh -c`) or the uv `curobo` group.
Run `generate_dataset.py` directly. Select **one** of the following pairs in the same shell.

**Normal** checks the complete robot collision model:

```bash
layout=normal
planner=autodata_examples/embodiments/gr1t2_planning.yaml
profile=autodata_examples/env_profiles/gr1t2_nut_pour_schedulegen.yaml
```

**Cross** increases overlap between the arm paths. It checks only the moving arm and hand groups:

```bash
layout=cross
planner=autodata_examples/embodiments/gr1t2_cross_planning.yaml
profile=autodata_examples/env_profiles/gr1t2_nut_pour_schedulegen_cross_overlap.yaml
```

Both layouts use the same Git LFS recording. Generate one demonstration and validate it.
Use a new output path if you need to keep a previous run.

```bash
input=datasets/annotated_datasets/dataset_gr1t2_nut_pour_schedulegen_annotated.hdf5
output=datasets/gr1t2_schedulegen/${layout}_physx
python scripts/generate_dataset.py \
    --alg schedulegen --env_name AutoData-NutPour-GR1T2-ScheduleGen-v0 \
    --external_callback autodata_examples.gr1t2_nut_pour:register --physics_backend physx \
    --task_descriptor autodata_examples/tasks/gr1t2_nut_pour_schedulegen.yaml \
    --embodiment autodata_examples/embodiments/gr1t2_schedulegen.yaml \
    --robot_planning "$planner" --env_profile "$profile" \
    --input_file "$input" --output_file "$output.hdf5" \
    --record_metric_inputs --result_file "$output.json" \
    --generation_num_trials 1 --generation_max_failures 10 --num_envs 1 --device cuda:0 --viz none &&
python scripts/validate_dataset.py "$output.hdf5" --check_arrays --report \
    --result_file "$output.json" --source "$input"
```

Check that the result JSON has `"num_success": 1`. The report must show `1/1 episodes valid`
and a `final_success_rate` of 100%.
If generation reaches the failure limit, inspect `attempts[].diagnostics.stage` in the result JSON.

## `scripts/annotate_demos.py`

Annotate source demonstrations with subtask signals.

| Flag | Description |
|------|-------------|
| `--env_name <env_id>` | Required with `--external_callback`. Otherwise defaults to the source dataset's environment. |
| `--external_callback <module:function>` | Register an external environment. For GR1T2 nut pouring use `autodata_examples.gr1t2_nut_pour:register`. |
| `--task_descriptor <yaml>` | Task descriptor. |
| `--embodiment <yaml>` | Embodiment config. |
| `--input_file <path.hdf5>` | Source dataset. |
| `--output_file <path.hdf5>` | Annotated output. |
| `--auto` | Annotate termination signals without keyboard input (`--viz none` supported). |
| `--signal_obs_group <name>` | Observation group holding per-subtask boolean terms (default `subtask_terms`). |

Interactive controls: `N` play/resume, `B` pause, `S` mark subtask signal, `Q` skip episode.
SkillGen and ScheduleGen skill-start signals require manual mode.

## `scripts/validate_dataset.py`

Validate generated HDF5 datasets. Prints a per-file summary (episode count, env id, sim args)
followed by any issues.

```bash
python scripts/validate_dataset.py <file.hdf5> [<file2.hdf5> ...]
python scripts/validate_dataset.py directory/*.hdf5
```

Required demo fields checked: `actions` (dataset), `initial_state` (group), `obs` (group).
The command exits non-zero if any file is invalid, so workflows can gate on a clean exit code.
