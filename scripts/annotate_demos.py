# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Usage:

python scripts/annotate_demos.py \
--env_name <ENV_ID> \
--task_descriptor <TASK_DESCRIPTOR_YAML> \
--embodiment <EMBODIMENT_YAML> \
--input_file ./datasets/source.hdf5 \
--output_file ./datasets/source_annotated.hdf5

If ``--env_name`` is omitted the env id is read from the source dataset (if available).

Manual Newton ScheduleGen annotation plays the recorded states when available. Use
``--replay_mode actions`` to check whether simulating the commands reproduces the motion.

Controls:

* ``N`` -- begin / resume playback
* ``B`` -- pause playback
* ``S`` -- mark the next skill boundary or object event at the current step
* ``Q`` -- skip the current episode

Automatic mode:

Pass ``--auto`` to annotate subtask termination signals without keyboard input (``--viz none``
supported). ``--signal_obs_group`` selects the observation group holding the per-subtask boolean
terms (default ``subtask_terms``). SkillGen and ScheduleGen skill starts and object events require manual mode.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import time

from isaaclab.app import AppLauncher

from autodata_utils.cli import callable_path

PROCESS_START = time.monotonic()

parser = argparse.ArgumentParser(
    description="Annotate AutoData source demonstrations with skill boundaries and object events.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
parser.add_argument(
    "--env_name",
    type=str,
    default=None,
    help="Environment name. Overrides the env name recorded in the source dataset.",
)
parser.add_argument(
    "--presets", choices=("physx", "newton"), default=None, help="Physics backend preset for Arena environments."
)
parser.add_argument(
    "--replay_mode",
    choices=("actions", "states"),
    help=(
        "Play recorded states or simulate actions. Newton ScheduleGen uses states when available; "
        "other workflows simulate actions."
    ),
)
parser.add_argument(
    "--reset_sim_buffer_each_episode",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Flush simulation buffers before replay. Defaults to enabled for PhysX and disabled for Newton.",
)
parser.add_argument("--env_profile", default=None, help="AutoData environment profile used when recording the source.")
parser.add_argument(
    "--task_descriptor",
    type=str,
    required=True,
    help="Path to the task descriptor YAML (defines subtasks and their term/start signal names).",
)
parser.add_argument(
    "--embodiment",
    type=str,
    required=True,
    help="Path to the embodiment YAML (defines the robot's pose <-> action transforms).",
)
parser.add_argument(
    "--input_file",
    type=str,
    default="./datasets/dataset.hdf5",
    help="Source dataset HDF5 to annotate.",
)
parser.add_argument(
    "--output_file",
    type=str,
    default="./datasets/dataset_annotated.hdf5",
    help="Destination HDF5 for the annotated dataset.",
)
parser.add_argument(
    "--auto",
    action="store_true",
    default=False,
    help="Annotate automatically by sampling the env's subtask-term observation terms during replay.",
)
parser.add_argument(
    "--signal_obs_group",
    type=str,
    default="subtask_terms",
    help="Observation group holding the per-subtask boolean terms read in --auto mode.",
)

parser.add_argument(
    "--enable_cameras",
    dest="record_images",
    action="store_true",
    help="Render and record the task's image observations.",
)
parser.add_argument(
    "--record_metric_inputs",
    action="store_true",
    help="Record what the dataset metrics read: per-step task success and run metadata in the dataset. Off by default.",
)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--external_callback", type=callable_path, help="Callable registering environments after startup.")
args_cli, environment_args = parser.parse_known_args()
if args_cli.auto and args_cli.replay_mode == "states":
    parser.error("--replay_mode states is only supported for manual annotation.")
if environment_args and args_cli.external_callback is None:
    parser.error(f"unrecognized arguments: {' '.join(environment_args)}")

app_launcher = AppLauncher(args_cli, enable_cameras=args_cli.record_images)
simulation_app = app_launcher.app

"""Rest everything follows."""

import contextlib  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import torch  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402
from collections.abc import Callable  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402  (registers gym envs)
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode, RecorderTermCfg, TerminationTermCfg  # noqa: E402
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler  # noqa: E402

from autodata_core.algorithms import REGISTERED_ALGORITHMS  # noqa: E402
from autodata_core.pool import DataGenInfoPool  # noqa: E402
from autodata_examples.envs import register_environment_for_run  # noqa: E402
from autodata_interfaces.datastream import Datastream  # noqa: E402
from autodata_interfaces.embodiments import embodiment_adapter_from_yaml  # noqa: E402
from autodata_interfaces.env import (  # noqa: E402
    EnvironmentProfile,
    collect_autodata_entry,
    get_env_name_from_dataset,
    setup_env_config,
    setup_output_paths,
)
from autodata_interfaces.env.datagen_info_recorder import (  # noqa: E402
    DatagenInfoRecorderManagerCfg,
    PreStepDatagenInfoRecorder,
)
from autodata_interfaces.env.recorders import PreStepCameraObservationsRecorder  # noqa: E402
from autodata_interfaces.env.registration import register_external_environment  # noqa: E402
from autodata_interfaces.tasks.segment_spec import SegmentEventPoint  # noqa: E402
from autodata_interfaces.tasks.task_descriptor import TaskDescriptor  # noqa: E402
from autodata_interfaces.tasks.task_descriptor_utils import resolve_task_algorithm  # noqa: E402
from autodata_utils.dataset_metadata import exported_dataset_files, merge_autodata_entry  # noqa: E402

is_paused = False
current_action_index = 0
marked_subtask_action_indices: list[int] = []
skip_episode = False

_datastream: Datastream | None = None


def play_cb() -> None:
    global is_paused
    is_paused = False


def pause_cb() -> None:
    global is_paused
    is_paused = True


def skip_episode_cb() -> None:
    global skip_episode
    skip_episode = True


def mark_subtask_cb() -> None:
    global current_action_index, marked_subtask_action_indices
    marked_subtask_action_indices.append(current_action_index)
    print(f"Marked a subtask signal at action index: {current_action_index}")


def _build_signal_names(
    task_descriptor: TaskDescriptor,
    annotate_start_signals: bool,
) -> dict[str, list[tuple[str, str]]]:
    """List each arm's skill boundaries and optional object events in replay order.

    Args:
        task_descriptor: Task defining skill boundaries and named object events.
        annotate_start_signals: Whether to mark skill starts as well as terminations.

    Returns:
        Per-arm ordered pairs of HDF5 signal group and annotation name. Events within
        a skill follow their declaration order in the task descriptor.
    """
    signals: dict[str, list[tuple[str, str]]] = {}
    for eef_name in task_descriptor.get_eef_names():
        signals[eef_name] = []
        subtasks = task_descriptor.get_subtasks(eef_name)
        for index, subtask in enumerate(subtasks):
            if annotate_start_signals:
                start_name = subtask.subtask_start_signal or subtask.subtask_term_signal
                assert start_name, f"Missing start signal for {eef_name} subtask {index}."
                signals[eef_name].append(("subtask_start_signals", start_name))
            for segment in subtask.segments:
                signals[eef_name].extend(
                    ("object_event_signals", event.annotation_key)
                    for event in segment.events
                    if event.point == SegmentEventPoint.SOURCE_ANNOTATION
                )
            if index < len(subtasks) - 1:
                assert subtask.subtask_term_signal, f"Missing termination signal for {eef_name} subtask {index}."
                signals[eef_name].append(("subtask_term_signals", subtask.subtask_term_signal))
        assert len(signals[eef_name]) == len(set(signals[eef_name])), f"Duplicate annotation names for {eef_name}."
    return signals


def main() -> int:
    """Annotate the source dataset and export the annotated copy."""
    global _datastream, is_paused, skip_episode, marked_subtask_action_indices

    register_external_environment(args_cli, environment_args)
    assert args_cli.auto or app_launcher.has_window, (
        "annotate_demos.py performs manual keyboard annotation and cannot run headless. "
        "Re-run with a window (--viz kit), or pass --auto."
    )

    if not os.path.exists(args_cli.input_file):
        raise FileNotFoundError(f"The input dataset file {args_cli.input_file} does not exist.")

    # Resolve the env id (CLI override, else the name recorded in the dataset).
    env_name = args_cli.env_name.split(":")[-1] if args_cli.env_name else get_env_name_from_dataset(args_cli.input_file)

    task_descriptor = TaskDescriptor.from_yaml(args_cli.task_descriptor)
    generation_policy = task_descriptor.get_generation_policy()

    random.seed(generation_policy.seed)
    np.random.seed(generation_policy.seed)
    torch.manual_seed(generation_policy.seed)

    env_make_kwargs = register_environment_for_run(
        env_name=env_name,
        enable_cameras=args_cli.record_images,
        num_envs=1,
        device=args_cli.device,
        seed=generation_policy.seed,
        presets=args_cli.presets,
    )

    # SkillGen and ScheduleGen mark skill windows rather than only subtask ends.
    algorithm_name = resolve_task_algorithm(None, args_cli.task_descriptor)
    annotate_start_signals = REGISTERED_ALGORITHMS[algorithm_name].uses_subtask_start_signals

    assert not (args_cli.auto and annotate_start_signals), (
        "--auto only annotates subtask termination signals; this task additionally needs skill "
        "start signals, which have no automatic source yet. Annotate these datasets in manual "
        "mode (drop --auto)."
    )

    # Resolve the subtask signals to annotate
    signal_names = _build_signal_names(task_descriptor, annotate_start_signals)
    term_signal_names = {
        eef: [name for group, name in signals if group == "subtask_term_signals"]
        for eef, signals in signal_names.items()
    }
    assert not args_cli.auto or all(
        group == "subtask_term_signals" for signals in signal_names.values() for group, _ in signals
    ), "--auto cannot annotate skill starts or object events; use manual mode."
    total_signals = sum(len(names) for names in signal_names.values())
    assert total_signals > 0, (
        "No subtask signals to annotate: every eef declares only a single end-of-trajectory subtask. "
        "Manual annotation requires at least one non-final subtask with a 'subtask_term_signal'."
    )

    output_dir, output_file_name = setup_output_paths(args_cli.output_file)

    # Build the env config for replay+recording
    env_cfg, success_term = setup_env_config(
        env_name=env_name,
        output_dir=output_dir,
        output_file_name=output_file_name,
        num_envs=1,
        device=args_cli.device,
        generation_policy_params=generation_policy,
        recorder_cfg=DatagenInfoRecorderManagerCfg(),
        env_profile=EnvironmentProfile.from_yaml(args_cli.env_profile) if args_cli.env_profile else None,
        enable_cameras=args_cli.record_images,
        record_step_success=args_cli.record_metric_inputs,
    )
    from isaaclab_newton.physics import NewtonCfg

    is_newton = isinstance(env_cfg.sim.physics, NewtonCfg)
    if args_cli.replay_mode is None and not (is_newton and algorithm_name == "schedulegen"):
        args_cli.replay_mode = "actions"
    if args_cli.reset_sim_buffer_each_episode is None:
        # Preserve the established PhysX replay behavior. Newton keeps solver buffers
        # across episode restores, as in Lab's public replay tool.
        args_cli.reset_sim_buffer_each_episode = not is_newton
    if args_cli.record_images:
        env_cfg.recorders.record_pre_step_camera_observations = RecorderTermCfg(
            class_type=PreStepCameraObservationsRecorder
        )
    # Only export episodes we explicitly mark successful (i.e. fully annotated).
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    env_cfg.seed = generation_policy.seed
    env = gym.make(env_name, cfg=env_cfg, **env_make_kwargs.get(env_name, {})).unwrapped
    # Environment initialization can reseed or consume the global RNGs.
    random.seed(generation_policy.seed)
    np.random.seed(generation_policy.seed)
    torch.manual_seed(generation_policy.seed)
    autodata_entry = None
    try:
        # Create the Datastream
        embodiment_adapter = embodiment_adapter_from_yaml(args_cli.embodiment)
        empty_pool = DataGenInfoPool(
            task_descriptor=task_descriptor,
            embodiment_adapter=embodiment_adapter,
            device=env.device,
            uses_start_signals=annotate_start_signals,
        )
        _datastream = Datastream(
            env=env,
            task_descriptor=task_descriptor,
            embodiment_adapter=embodiment_adapter,
            source_pool=empty_pool,
            uses_start_signals=annotate_start_signals,
        )
        PreStepDatagenInfoRecorder.datastream = _datastream
        if args_cli.record_metric_inputs:
            autodata_entry = collect_autodata_entry(env, embodiment_adapter, uuid.uuid4().hex)

        env.reset()

        if args_cli.auto:
            # Fail fast if the env does not publish the expected signal observation terms.
            _datastream.get_subtask_term_signals(obs_group=args_cli.signal_obs_group)
        else:
            # Set up the keyboard used to mark subtask boundaries during replay.
            keyboard_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
            keyboard_interface.add_callback("N", play_cb)
            keyboard_interface.add_callback("B", pause_cb)
            keyboard_interface.add_callback("S", mark_subtask_cb)
            keyboard_interface.add_callback("Q", skip_episode_cb)
            keyboard_interface.reset()

        dataset_file_handler = HDF5DatasetFileHandler()
        dataset_file_handler.open(args_cli.input_file)
        episode_names = list(dataset_file_handler.get_episode_names())
        if len(episode_names) == 0:
            print("No episodes found in the dataset.")
            return 0

        exported_episode_count = 0
        processed_episode_count = 0
        annotation_start = time.monotonic()
        with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
            for episode_index, episode_name in enumerate(episode_names):
                if not simulation_app.is_running() or simulation_app.is_exiting():
                    break
                processed_episode_count += 1
                print(f"\nAnnotating episode #{episode_index} ({episode_name})")
                episode = dataset_file_handler.load_episode(episode_name, env.device)

                if args_cli.auto:
                    annotated = annotate_episode_in_auto_mode(
                        env, episode, success_term, term_signal_names, task_descriptor, args_cli.signal_obs_group
                    )
                else:
                    annotated = annotate_episode_in_manual_mode(env, episode, success_term, signal_names)

                if annotated and not skip_episode:
                    env.recorder_manager.set_success_to_episodes(
                        None, torch.tensor([[True]], dtype=torch.bool, device=env.device)
                    )
                    env.recorder_manager.export_episodes()
                    exported_episode_count += 1
                    print("\tExported the annotated episode.")
                else:
                    print("\tEpisode was not exported.")

        print(
            f"\nExported {exported_episode_count} (out of {processed_episode_count}) annotated"
            f" episode{'s' if exported_episode_count != 1 else ''} to {args_cli.output_file}."
        )
        if autodata_entry is not None:
            autodata_entry["annotation"] = {
                "mode": "auto" if args_cli.auto else "manual",
                "input_episodes": len(episode_names),
                "processed_episodes": processed_episode_count,
                "annotated_episodes": exported_episode_count,
                "setup_time_s": annotation_start - PROCESS_START,
                "time_s": time.monotonic() - annotation_start,
            }
        print("Exiting the app.")
        return exported_episode_count
    finally:
        env.close()
        if autodata_entry is not None:
            for dataset_file in exported_dataset_files(output_dir, output_file_name, kept_failed=False):
                merge_autodata_entry(dataset_file, autodata_entry)


def _play_recorded_step(env, action: torch.Tensor, state: dict) -> None:
    """Record the command at the current pose, then restore its saved result without stepping physics.

    Args:
        env: Single environment used for manual annotation.
        action: Recorded command with a leading environment dimension.
        state: Environment-relative scene state after the command.
    """
    env.action_manager.process_action(action)
    env.recorder_manager.record_pre_step()
    env.scene.reset_to(state, is_relative=True)
    env.sim.forward()
    if env.has_rtx_sensors:
        env.sim.render()
        # Refresh cached camera observations without stepping physics.
        env.scene.update(dt=env.step_dt)
    env.obs_buf = env.observation_manager.compute(update_history=True)
    env.recorder_manager.record_post_step()


def replay_episode(
    env,
    episode: EpisodeData,
    success_term: TerminationTermCfg | None = None,
    on_step: Callable[[int], None] | None = None,
) -> bool:
    """Replay an episode and record data generation inputs before each action.

    Args:
        env: The environment to replay in.
        episode: The recorded episode to replay.
        success_term: Optional termination term used to verify the task succeeded.
        on_step: Optional callback invoked with the action index before each step is applied,
            mirroring where manual marks are taken (state reflects all previous actions).

    Returns:
        True if the episode replayed to completion and the success condition held on any step (or no
        success term was given).
    """
    global current_action_index, skip_episode, is_paused
    initial_state = episode.data["initial_state"]
    actions = episode.data["actions"]
    use_states = args_cli.replay_mode == "states" or (args_cli.replay_mode is None and "states" in episode.data)
    if use_states:
        count = len(actions)
        if not count or episode.get_state(count - 1) is None or episode.get_state(count) is not None:
            raise ValueError("State playback requires a recorded state for every action. Use --replay_mode actions.")
        print("\tPlaying recorded states without physics. Use --replay_mode actions to simulate the commands.")
    elif args_cli.replay_mode is None:
        print("\tNo recorded states found. Simulating the recorded actions.")

    # A full solver reset is distinct from restoring an episode's scene state.
    if args_cli.reset_sim_buffer_each_episode:
        env.sim.reset()
    env.recorder_manager.reset()
    env.reset_to(initial_state, torch.tensor([0], device=env.device), is_relative=True)

    # Always return True if no success term was given.
    task_succeeded = success_term is None
    for action_index in range(len(actions)):
        current_action_index = action_index
        if use_states:
            # Display the pre-action pose while handling keyboard marks for this index.
            frame_start = time.monotonic()
            env.sim.render()
        while is_paused and not skip_episode:
            env.sim.render()
        if skip_episode:
            return False
        if on_step is not None:
            on_step(action_index)
        action = actions[action_index]
        action_tensor = action.reshape(1, action.shape[0]).to(device=env.device)
        if use_states:
            _play_recorded_step(env, action_tensor, episode.get_state(action_index))
            if env.sim.has_gui:
                time.sleep(max(0.0, frame_start + env.step_dt - time.monotonic()))
        else:
            env.step(action_tensor)
        if success_term is not None:
            task_succeeded = task_succeeded or bool(success_term.func(env, **success_term.params)[0])

    if use_states:
        # State playback never applies actuator targets. Keep the recorded ones if present.
        output = env.recorder_manager.get_episode(0).data
        output.pop("processed_actions", None)
        if "processed_actions" in episode.data:
            output["processed_actions"] = episode.data["processed_actions"]
    return task_succeeded


def annotate_episode_in_manual_mode(
    env,
    episode: EpisodeData,
    success_term: TerminationTermCfg | None,
    signal_names: dict[str, list[tuple[str, str]]],
) -> bool:
    """Interactively annotate one episode's subtask signals.

    For each EEF that needs annotation, replays the episode and prompts the user to mark its subtask
    signals. When the marked-signal count matches the expected count the marks are accepted,
    otherwise the episode is replayed again for re-marking.

    Args:
        env: The environment to replay in.
        episode: The recorded episode to annotate.
        success_term: Optional success termination term.
        signal_names: Per-arm ordered pairs of HDF5 signal group and annotation name.

    Returns:
        True if the episode was fully annotated, False if it was skipped or never succeeded.
    """
    global is_paused, marked_subtask_action_indices, skip_episode

    annotations: dict[tuple[str, str], int] = {}

    for eef_name, signals in signal_names.items():
        if not signals:
            continue

        while True:
            is_paused = True
            skip_episode = False
            print(f'\tPlaying the episode for subtask annotations for eef "{eef_name}".')
            print("\tSignals to mark in order:")
            for group, name in signals:
                print(f"\t\t- {group}: {name}")
            print('\n\tPress "N" to begin.')
            print('\tPress "B" to pause.')
            print('\tPress "S" to mark the next annotation.')
            print('\tPress "Q" to skip the episode.\n')

            marked_subtask_action_indices = []
            task_succeeded = replay_episode(env, episode, success_term)
            if skip_episode:
                print("\tSkipping the episode.")
                return False

            print(f"\tAnnotations marked at action indices: {marked_subtask_action_indices}")
            expected_count = len(signals)
            marked_count = len(marked_subtask_action_indices)
            if not task_succeeded:
                print(
                    f'\tReplay failed the task success check while annotating eef "{eef_name}" '
                    f"({marked_count}/{expected_count} marks entered)."
                )
                return False

            if marked_count == expected_count:
                print(f'\tAll {expected_count} subtask signals for eef "{eef_name}" were annotated.')
                annotations.update(zip(signals, marked_subtask_action_indices, strict=True))
                break

            print(f'\tReplay passed, but eef "{eef_name}" has {marked_count} marks; {expected_count} are required.')
            print(f'\tThe episode will be replayed again for re-marking subtask signals for eef "{eef_name}".\n')

    num_steps = len(episode.data["actions"])
    annotated_episode = env.recorder_manager.get_episode(0)

    for (group, signal_name), action_index in annotations.items():
        signal = torch.ones(num_steps, dtype=torch.bool)
        signal[:action_index] = False
        annotated_episode.data["obs"]["datagen_info"].setdefault(group, {})[signal_name] = signal

    return True


def _first_rising_edge(values: torch.Tensor) -> int | None:
    """Return the index of the first False -> True transition, or None if there is none.

    A signal already active at step 0 has no rising edge and is treated as invalid: the
    downstream boundary parser derives subtask ends from the transition, not the level.
    """
    if bool(values[0]):
        return None
    true_indices = values.nonzero()
    if len(true_indices) == 0:
        return None
    return int(true_indices[0][0])


def _validate_boundary_spacing(
    task_descriptor: TaskDescriptor, eef_name: str, term_edges: list[int], num_steps: int
) -> str | None:
    """Check detected boundaries against the descriptor's term-offset ranges; None if valid.

    Mirrors :meth:`DataGenInfoPool._validate_subtask_offsets` (non-SkillGen branch) so episodes
    the pool would reject are skipped at annotation time with a readable reason instead.
    """
    # Pool boundary convention: a signal ramp rising at edge index e ends its subtask at e + 1;
    # the final subtask ends at the trajectory end.
    ends = [edge + 1 for edge in term_edges] + [num_steps]
    term_offsets = [st.subtask_term_offset_range for st in task_descriptor.get_subtasks(eef_name)]
    for i in range(1, len(ends)):
        if not ends[i - 1] + term_offsets[i - 1][1] < ends[i] + term_offsets[i][0]:
            return (
                f"subtasks {i - 1} and {i} are too close for the configured offsets: "
                f"end={ends[i - 1]} +max_offset={term_offsets[i - 1][1]} vs "
                f"end={ends[i]} +min_offset={term_offsets[i][0]}"
            )
    return None


def annotate_episode_in_auto_mode(
    env,
    episode: EpisodeData,
    success_term: TerminationTermCfg | None,
    term_signal_names: dict[str, list[str]],
    task_descriptor: TaskDescriptor,
    signal_obs_group: str,
) -> bool:
    """Automatically annotate one episode's subtask termination signals.

    Replays the episode once, sampling the env's subtask-term observation terms before each
    action (the state then reflects all previous actions, matching where manual marks are
    taken). Each signal's first rising edge becomes its subtask boundary; the boundaries are
    validated against subtask order and the descriptor's term-offset spacing before writing the
    same monotonic ramps manual mode produces.

    Args:
        env: The environment to replay in.
        episode: The recorded episode to annotate.
        success_term: Optional success termination term.
        term_signal_names: Per-EEF ordered subtask termination-signal names to annotate.
        task_descriptor: Task descriptor providing subtask offset ranges for validation.
        signal_obs_group: Observation group holding the per-subtask boolean terms.

    Returns:
        True if the episode was fully annotated, False if it was rejected (with a printed reason).
    """
    assert _datastream is not None, "Datastream must be initialized before annotating."

    sampled_signals: list[dict[str, torch.Tensor]] = []

    def sample_signals(action_index: int) -> None:
        sampled_signals.append(_datastream.get_subtask_term_signals(env_ids=[0], obs_group=signal_obs_group))

    task_succeeded = replay_episode(env, episode, success_term, on_step=sample_signals)
    if not task_succeeded:
        print("\tReplay failed the task success check.")
        return False

    num_steps = len(episode.data["actions"])
    term_signal_action_indices: dict[str, int] = {}

    for eef_name, eef_term_names in term_signal_names.items():
        eef_edges: list[int] = []
        for signal_name in eef_term_names:
            signal = torch.stack([step[signal_name][0] for step in sampled_signals])
            edge = _first_rising_edge(signal)
            if edge is None:
                reason = "already active at episode start" if bool(signal[0]) else "never fired"
                print(f'\tSubtask signal "{signal_name}" (eef "{eef_name}") {reason}.')
                return False
            eef_edges.append(edge)

        if any(later <= earlier for earlier, later in zip(eef_edges, eef_edges[1:])):
            print(f'\tSubtask signals for eef "{eef_name}" fired out of order: {dict(zip(eef_term_names, eef_edges))}.')
            return False

        spacing_error = _validate_boundary_spacing(task_descriptor, eef_name, eef_edges, num_steps)
        if spacing_error is not None:
            print(f'\tRejected annotations for eef "{eef_name}": {spacing_error}.')
            return False

        print(f'\tDetected subtask signals for eef "{eef_name}": {dict(zip(eef_term_names, eef_edges))}')
        for signal_name, edge in zip(eef_term_names, eef_edges):
            term_signal_action_indices[signal_name] = edge

    annotated_episode = env.recorder_manager.get_episode(0)
    for signal_name, action_index in term_signal_action_indices.items():
        # Termination signal: False until the subtask completes, True from that step onward.
        signal = torch.ones(num_steps, dtype=torch.bool)
        signal[:action_index] = False
        # Store the whole trajectory without adding an extra timestep dimension.
        annotated_episode.data["obs"]["datagen_info"].setdefault("subtask_term_signals", {})[signal_name] = signal

    return True


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; exiting.")
        exit_code = 130
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
