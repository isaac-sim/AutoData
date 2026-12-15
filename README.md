<div align="center">

# AutoData

### Scalable Robot Demonstration Generation for Robot Learning

[![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)](https://github.com/isaac-sim/AutoData)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-6.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0.0-silver.svg)](https://github.com/isaac-sim/IsaacLab)
[![Isaac Lab-Arena](https://img.shields.io/badge/Isaac%20Lab--Arena-0.3.1-silver.svg)](https://github.com/isaac-sim/IsaacLab-Arena)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://www.linux.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](LICENSE.md)

[Documentation](https://isaac-sim.github.io/AutoData/) · [Getting Started](https://isaac-sim.github.io/AutoData/main/pages/quickstart/first_data_generation.html) · [Report a Bug](https://github.com/isaac-sim/AutoData/issues) · [Discussions](https://github.com/isaac-sim/AutoData/discussions)

</div>

---

## Overview

**AutoData** is a trajectory data-generation framework built on
[NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) and
[Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena). Given a small set of annotated human
demonstrations, it uses parallel simulation environments to generate diverse datasets of successful robot
demonstrations for robot learning.

AutoData splits demonstrations into object-relative skill segments. During generation, it transforms those
segments to new scene configurations, connects them into complete trajectories, executes them in simulation, and
records successful demonstrations in HDF5 datasets.

<p align="center">
  <img src="docs/images/autodata.gif" alt="AutoData generating robot demonstrations in parallel" width="100%">
</p>

## Why AutoData?

Robot-learning policies require large and diverse collections of successful demonstrations. Gathering all of
that data through human teleoperation is slow and expensive, even though a small set of demonstrations often already
contains the task's essential skills.

AutoData scales those demonstrations across randomized object placements and scene configurations, reducing
the amount of manual collection needed to produce datasets for policy training.

## Key Features

- **Demonstration amplification** — Transform and recombine a small number of annotated demonstrations into larger,
  more diverse datasets.
- **Generation algorithms** — Use MimicGen for single-arm tasks, DexMimicGen for coordinated multi-arm tasks,
  SkillGen for collision-aware, motion-planned transitions, or SoftMimicGen for deformable-object manipulation.
- **Parallel simulation** — Generate demonstrations across multiple Isaac Lab environments at once.
- **Robot and task configuration** — Describe embodiments, tasks, subtasks, and generation policies in
  reusable YAML files.
- **Adaptable environments** — Apply environment profiles to create task variants without defining a new simulation
  environment.
- **End-to-end dataset tools** — Record, annotate, generate, validate, and replay HDF5 demonstrations.

## Quick Start

Choose **one** installation method: [Docker (recommended)](#docker-installation-recommended) or
[native uv](#native-uv-installation). Both start with the shared prerequisites and clone steps below.

### Prerequisites

- Linux with an NVIDIA GPU and driver that meet the
  [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
- Git and [Git LFS](https://git-lfs.com/)

### Installation

Clone the repository with its nested Isaac Lab-Arena and Isaac Lab submodules, then pull the example datasets:

```bash
git clone --recurse-submodules https://github.com/isaac-sim/AutoData.git
cd AutoData
git lfs install
git lfs pull
```

Isaac Lab-Arena's own submodules use SSH URLs, so the recursive clone needs an SSH key for GitHub.

#### Docker installation (recommended)

This method requires [Docker](https://docs.docker.com/engine/install/), the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and an [NGC](https://catalog.ngc.nvidia.com/) account for the Isaac Sim container image.

From the repository root **on the host**, outside any container, log in to NGC and launch the development container:

```bash
docker login nvcr.io
./docker/run_docker.sh
```

The first launch builds the development image and opens a shell in the repository at
`/workspaces/autodata`. Subsequent launches reuse the image. Use `./docker/run_docker.sh -c` to include cuRobo
for SkillGen workflows. Docker reuses the base image's Isaac Sim; other dependencies use the same repository
`uv.lock` as the native installation.

#### Native uv installation

This method does **not** require Docker. On Linux x86_64, install
[uv](https://docs.astral.sh/uv/getting-started/installation/) **0.12.21 or newer**, CMake, and a C++ compiler.
From the repository root **on the host**, install the locked environment:

```bash
uv sync --locked
```

For cuRobo/SkillGen and additional native prerequisites, see the
[native uv installation guide](https://isaac-sim.github.io/AutoData/main/pages/quickstart/installation.html?autodata-runtime=uv#optional-native-uv-installation).

#### Updating an existing checkout

This checkout uses Isaac Sim 6.1.0, Arena 0.3.1 at commit
`c7edf3a9d5d8276565208f72422f8f8a0806d6cf`, and its nested Isaac Lab at commit
`91a0906f93802eb859192dcb0bca879f891e92d6`. After updating the checkout, run
`git submodule update --init --recursive`, then update only your chosen runtime:

- **Docker:** exit the development container, then rebuild on the host with `./docker/run_docker.sh -r`, or
  `./docker/run_docker.sh -c -r` for SkillGen.
- **Native uv:** run `uv sync --locked`; include `--group curobo` if you use SkillGen.
  SkillGen users must [rebuild cuRobo](https://isaac-sim.github.io/AutoData/main/pages/quickstart/installation.html?autodata-runtime=uv#installation-uv-curobo)
  after changing their GPU or the locked PyTorch version.

Commands, environment profiles, and source dataset metadata use Lab 3.0's `IsaacContrib-*`
task names directly. For example, Franka recording uses
`--task IsaacContrib-Stack-Cube-Franka-IK-Rel`.

The [installation guide](https://isaac-sim.github.io/AutoData/main/pages/quickstart/installation.html) also covers
additional container options and the optional
[conda installation](https://isaac-sim.github.io/AutoData/main/pages/quickstart/installation.html#optional-conda-installation).

### Generate Your First Dataset

Generate ten Franka cube-stacking demonstrations from the pre-annotated dataset. Expand the commands for
**your chosen runtime** and run them from the repository root.

<details>
<summary>Docker — inside the development container</summary>

```bash
python scripts/generate_dataset.py \
    --viz kit \
    --env_name IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --alg mimicgen \
    --generation_num_trials 10 \
    --num_envs 10 \
    --task_descriptor autodata_examples/tasks/franka_cube_stack.yaml \
    --embodiment autodata_examples/embodiments/franka_ik_rel.yaml \
    --input_file ./datasets/annotated_datasets/dataset_franka_annotated.hdf5 \
    --output_file ./datasets/generated_dataset_franka_quickstart.hdf5
```

Validate the generated dataset in the same container:

```bash
python scripts/validate_dataset.py ./datasets/generated_dataset_franka_quickstart.hdf5
```

[Continue with the Docker quickstart and replay instructions](https://isaac-sim.github.io/AutoData/main/pages/quickstart/first_data_generation.html?autodata-runtime=docker).

</details>

<details>
<summary>Native uv — on the host</summary>

```bash
uv run --locked python scripts/generate_dataset.py \
    --viz kit \
    --env_name IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --alg mimicgen \
    --generation_num_trials 10 \
    --num_envs 10 \
    --task_descriptor autodata_examples/tasks/franka_cube_stack.yaml \
    --embodiment autodata_examples/embodiments/franka_ik_rel.yaml \
    --input_file ./datasets/annotated_datasets/dataset_franka_annotated.hdf5 \
    --output_file ./datasets/generated_dataset_franka_quickstart.hdf5
```

Validate the generated dataset on the host:

```bash
uv run --locked python scripts/validate_dataset.py ./datasets/generated_dataset_franka_quickstart.hdf5
```

[Continue with the native uv quickstart and replay instructions](https://isaac-sim.github.io/AutoData/main/pages/quickstart/first_data_generation.html?autodata-runtime=uv).

</details>

## Example Workflows

| Workflow | Description |
|----------|-------------|
| [Franka Cube Stacking](https://isaac-sim.github.io/AutoData/main/pages/workflows/franka_cube_stack_mimicgen/) | Record, annotate, and expand single-arm demonstrations with MimicGen. |
| [Humanoid Pick-and-Place](https://isaac-sim.github.io/AutoData/main/pages/workflows/humanoid_dexmimicgen/) | Generate bimanual demonstrations for Fourier GR-1 and Unitree G1 with DexMimicGen. |
| [Motion-Planned Generation](https://isaac-sim.github.io/AutoData/main/pages/workflows/skillgen/) | Use SkillGen and cuRobo to create collision-aware trajectories, including task variants built with environment profiles. |

## Project Structure

```text
AutoData/
├── autodata_core/              # Data generation algorithms and execution
├── autodata_interfaces/        # Task, embodiment, datastream, and planner interfaces
├── autodata_utils/             # Shared utilities
├── autodata_examples/          # Example task, embodiment, and environment-profile configs
├── autodata_tests/             # Unit, end-to-end, and performance tests
├── scripts/                    # Dataset generation, annotation, and validation tools
├── datasets/                   # Example and test datasets stored with Git LFS
├── docker/                     # Reproducible development containers
├── docs/                       # Sphinx documentation
└── submodules/                 # Isaac Lab-Arena and Isaac Lab
```

## Contributing

Bug reports, feature suggestions, documentation improvements, and pull requests are welcome. Before opening a pull
request, run the repository's pre-commit checks:

```bash
pre-commit run --all-files
```

For test-suite details and common commands, see
[Testing and CI](https://isaac-sim.github.io/AutoData/main/pages/advanced/testing_and_ci.html).

## Support

- **Questions and ideas** — [GitHub Discussions](https://github.com/isaac-sim/AutoData/discussions)
- **Bug reports** — [GitHub Issues](https://github.com/isaac-sim/AutoData/issues)
- **Isaac Sim questions** — [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/agx-autonomous-machines/isaac/67)

## License

AutoData software is released under the [Apache License 2.0](LICENSE.md).

The bundled HDF5 datasets are licensed under [CC BY 4.0](datasets/CC-BY-4.0.txt).
See the [example dataset notices](datasets/LICENSE.md) and [test dataset notices](autodata_tests/test_data/LICENSE.md)
for the files covered, sources, and attribution.
The [SoftMimicGen rope asset](autodata_examples/envs/isaac_lab_arena/franka_rope/assets/NOTICE.md) has a separate attribution.

Third-party open-source software notices are provided in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Additional component-specific licenses are stored in [`docs/licenses/`](docs/licenses/). NVIDIA cuRobo is governed
by the [NVIDIA Isaac Lab Additional Software and Materials License](docs/licenses/curobo-license.txt).

AutoData depends on Isaac Sim, which includes components distributed under proprietary licensing terms. See
the [Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)
for details.

## Citation

If you use AutoData in your research, please cite:

```bibtex
@misc{autodata2026,
    title  = {AutoData: Scalable Robot Demonstration Generation for Robot Learning},
    author = {{NVIDIA AutoData Contributors}},
    year   = {2026},
    url    = {https://github.com/isaac-sim/AutoData}
}
```

Depending on the generation algorithm used, please also cite the original
[MimicGen](https://arxiv.org/abs/2310.17596), [DexMimicGen](https://arxiv.org/abs/2410.24185),
[SkillMimicGen](https://arxiv.org/abs/2410.18907), or [SoftMimicGen](https://arxiv.org/abs/2603.25725) work. Isaac Lab users should also cite the
[Isaac Lab paper](https://arxiv.org/abs/2511.04831).

## Acknowledgements

AutoData builds on NVIDIA Isaac Sim, Isaac Lab, and Isaac Lab-Arena. Its data-generation workflows incorporate
ideas from MimicGen, DexMimicGen, and SkillMimicGen, with cuRobo providing GPU-accelerated motion planning for
SkillGen workflows.

We thank the authors and contributors of these projects, along with the broader robotics community, for their
foundational work.

---

<div align="center">

**AutoData** · [Documentation](https://isaac-sim.github.io/AutoData/) · [GitHub](https://github.com/isaac-sim/AutoData)

</div>
