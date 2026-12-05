..
   Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Support Matrix
==============

This matrix describes the supported AutoData v0.2.0 stack. Upstream projects may support
additional platforms, but configurations outside this matrix are not validated by AutoData. Use
the recursively pinned submodules from the AutoData repository instead of independently selecting
Isaac Lab or Isaac Lab-Arena revisions.

.. list-table:: AutoData platform and resource support
   :widths: 25 75
   :header-rows: 1

   * - Area
     - Supported or required configuration
   * - Host operating system
     - Linux x86_64; Ubuntu 22.04 or 24.04
   * - GPU
     - NVIDIA RTX GPU with RT cores and at least 16 GB VRAM.
       See `Isaac Sim requirements
       <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>`_.
   * - NVIDIA driver
     - NVIDIA lists Linux 595.58.03 as a tested driver. See the current
       `Isaac Sim requirements
       <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>`_.
   * - CPU and RAM
     - Minimum: 4 CPU cores and 32 GB RAM. Recommended: 8 or more cores and 64 GB RAM.
       See `Isaac Sim requirements
       <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>`_.
   * - Disk
     - Minimum: 100 GB SSD. Recommended: 500 GB SSD
   * - Docker installation
     - Docker Engine with the NVIDIA Container Toolkit; recommended AutoData installation.
       Uses the repository's ``uv.lock`` with the ``sim`` and ``dev`` groups.
   * - uv installation
     - Optional: Linux x86_64, uv >= 0.12.21, CMake, and a C++ compiler; ``uv sync --locked`` installs
       the repository's ``uv.lock``. See :doc:`installation`.
   * - Conda installation
     - Optional: Python 3.12, conda, uv >= 0.12.21, CMake, and a C++ compiler;
       ``conda_installer.sh`` installs the repository's ``uv.lock``. See :doc:`installation`.
   * - Metrics only
     - Python 3.12 with h5py, NumPy, and PyYAML; no GPU, Isaac Sim, or submodules.
       See :doc:`../references/metrics`.
   * - Isaac Sim
     - ``isaacsim==6.1.0.0`` for native installs; Docker reuses Sim from ``nvcr.io/nvidia/isaac-sim:6.1.0``.
   * - Isaac Lab
     - 3.0.0 at commit ``91a0906f93802eb859192dcb0bca879f891e92d6``
   * - Isaac Lab-Arena
     - 0.3.1 at commit ``c7edf3a9d5d8276565208f72422f8f8a0806d6cf``
   * - Python and PyTorch
     - Python 3.12 and PyTorch 2.11.0 with CUDA 12.8
   * - NumPy, Warp, and Newton
     - NumPy 2.3.1, Warp 1.16.0, and Newton 1.5.2; see
       :autodata_code_link:`<uv.lock>`
   * - Git and Git LFS
     - Git with recursive submodule support and Git LFS
   * - cuRobo, SkillGen, and ScheduleGen
     - Optional; cuRobo commit ``ebb71702f3f70e767f40fd8e050674af0288abe8`` and CUDA Toolkit 12.8
