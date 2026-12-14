Release Notes
=============

v0.2.0
------

AutoData v0.2.0 scales robot-learning data through simulation. This release extends AutoData with
algorithms for deformable objects and collision-aware multi-arm automated data generation.

Key features:

- **Newton support:** AutoData now runs on Isaac Sim 6.1, Isaac Lab-Arena v0.3.1, and Isaac Lab 3.0
  with Newton physics. Existing manager-based Newton environments, including their robot, scene,
  physics, task configuration, and selected Newton solver, can be reused for amplification without
  Newton-specific integration work. Rigid, articulated, and deformable objects are supported through
  Isaac Lab, including solver coupling for deformable and rigid scenes. See the
  :doc:`compatibility matrix <../quickstart/compatibility_matrix>` for the combinations validated on
  Newton.
- **Dataset quality reporting:** ``scripts/validate_dataset.py --report`` reports validity and
  diversity metrics for generated datasets. They include episode data-correctness checks,
  image-stream checks, final task success rate, tracking error, action saturation, start-layout
  spread, and the share of episodes near joint velocity and acceleration limits. See :doc:`metrics`.
- **uv support:** AutoData now supports native installation and development with ``uv``, in
  addition to the existing Docker workflow.

Generation algorithms:

- **MimicGen:** No change.
- **DexMimicGen:** An optional navigation channel lets DexMimicGen generate loco-manipulation data.
  The Isaac Lab-Arena G1 loco-manipulation workflow uses it.
- **SkillGen:** No change to generation. The dataset quality report includes its motion-planning time
  and planning failure rate.
- **SoftMimicGen:** A new generation algorithm expands a small set of
  demonstrations involving deformable objects into diverse datasets. It includes built-in
  deformable-registration and spline-fitting utilities, and an example workflow for Newton and PhysX,
  with a pre-annotated dataset for each physics engine.
- **ScheduleGen:** A new algorithm generates coordinated multi-arm
  demonstrations. It handles motion planning and skill scheduling, keeps the demonstrated contact
  skills, replans the connecting motions, and satisfies task constraints. It also avoids collisions
  between arms and between arms and objects. ScheduleGen includes humanoid sphere decomposition and
  cuRobo configuration generation, a path builder that plans complete arm paths before scheduling,
  and an example bimanual GR1T2 nut-pouring workflow on Newton and PhysX.

See :doc:`../concepts/algorithms` for how each algorithm works.

Known limitations:

- **Platform support:** AutoData supports Linux x86_64 systems with an NVIDIA RTX GPU on Ubuntu
  22.04 or 24.04. See the :doc:`support matrix <../quickstart/support_matrix>` for the
  complete hardware and software requirements.
- **Newton object types:** Only rigid, articulated, and deformable objects accessed through Isaac
  Lab are supported. Generation algorithms depend on the Isaac Lab APIs for these types, so other
  object types are not supported automatically.

Upgrade notes:

This release pins Arena v0.3.1 at ``c7edf3a9d5d8276565208f72422f8f8a0806d6cf`` and its nested
Isaac Lab commit ``91a0906f93802eb859192dcb0bca879f891e92d6``,
with Isaac Sim 6.1.0 Docker images. See the
:doc:`support matrix <../quickstart/support_matrix>` for the complete version set.

* Workflow commands, environment profiles, and source dataset metadata for Isaac Lab tasks use Lab's
  ``IsaacContrib-*`` task names directly. For example, ``Isaac-Stack-Cube-Franka-IK-Rel-v0`` is now
  ``IsaacContrib-Stack-Cube-Franka-IK-Rel``.
* Generation and annotation default to state observations. Use AutoData's ``--enable_cameras``
  option to include a task's configured image observations.
* Annotation signal lengths now match action lengths. Generation and annotation preserve nonzero
  exit status when they fail.
* GR1 generation shares the USD-to-URDF conversion across its independent IK controllers.
* Docker and native uv installations use the repository's ``uv.lock``, including the optional
  cuRobo group with Warp 1.16.
* The conda installer uses the Sim 6.1.0.0, Lab, Arena, and PyTorch packages from the repository's
  ``uv.lock``, supports named environments with ``-n``, and includes AutoData's test tools. It checks
  prerequisites before creating an environment and refuses to replace an existing environment with ``-c``.
* ``uv.lock`` updates certifi, Click, filelock, HTTPX, Pillow, pydantic, PyJWT, and other packages to fix published
  security vulnerabilities. Docker, native uv, and conda installations get the same versions; the copies that Isaac
  Sim bundles in its own extensions do not change. ``pip check`` reports the versions that differ from Isaac Sim's
  declared requirements, and Pillow 13 stops some Isaac Sim Replicator writers from saving depth and segmentation
  images; see :doc:`../quickstart/installation`.

When you upgrade, run ``git submodule update --init --recursive``. Then rebuild the Docker image with
``./docker/run_docker.sh -r`` (``-c -r`` for the cuRobo image), or rerun
``./conda_installer.sh -i -n <environment-name>`` for a Python 3.12 conda environment. See
:doc:`../quickstart/installation` for each setup method.

v0.1.0
------

This initial release of AutoData provides a standalone framework for transforming a small
set of annotated demonstrations into larger robot-learning datasets. It brings data-generation
algorithm parity with Isaac Lab Mimic without depending on the Isaac Lab Mimic package and covers
the workflow from demonstration annotation through parallel generation, validation, and replay.

Key features of this release include:

- **Generation algorithms:** MimicGen for single-arm tasks, DexMimicGen for coordinated bimanual
  tasks, and SkillGen for collision-aware transit planning with cuRobo.
- **Declarative task integration:** Reusable YAML task descriptors and embodiment configurations
  define subtask signals, source-selection strategies, generation policies, observations, and
  task-space action mappings without requiring an Isaac Lab Mimic environment configuration.
- **Isaac Lab and Arena interoperability:** A unified datastream and embodiment-adapter layer works
  with standard Isaac Lab and Isaac Lab-Arena environments. Environment profiles create scene,
  reset-randomization, and planner variants without registering duplicate environments.
- **Dataset tooling:** Tools for manual and automatic demonstration annotation,
  parallel data generation, structural HDF5 validation, and replay using Isaac Lab-compatible
  datasets.
- **Example workflows:** Complete tutorials and pre-annotated source datasets for Franka cube
  stacking with MimicGen, Fourier GR-1 and Unitree G1 pick-and-place with DexMimicGen, and Franka
  cube and bin stacking with SkillGen.
- **Reproducible installation:** A Docker development environment for MimicGen and DexMimicGen, an
  opt-in cuRobo image for SkillGen, and an optional conda installation with pinned Isaac Sim,
  Isaac Lab, and Isaac Lab-Arena revisions.
- **Migration and developer documentation:** A migration guide for moving Isaac Lab Mimic tasks to
  AutoData, a published platform support matrix, and unit, end-to-end, and data-generation
  performance tests.

Known limitations:

- **Platform support:** AutoData currently supports Linux x86_64 systems with an NVIDIA RTX GPU.
  See the :doc:`support matrix <../quickstart/support_matrix>` for the complete hardware and
  software requirements.
- **SkillGen:** SkillGen is currently single-arm only and requires the optional cuRobo
  installation. Bimanual collision-aware generation is not supported.
- **Dataset validation:** The validation tool checks HDF5 structure and metadata only. Semantic
  correctness, task success, and action reproducibility must be confirmed by replaying the dataset
  in simulation.
