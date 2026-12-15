<!--
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# AutoData example datasets

NVIDIA licenses the HDF5 files listed below under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The [full license text](CC-BY-4.0.txt) is included with the datasets.

## Attribution

> [AutoData example datasets](https://github.com/isaac-sim/AutoData), © 2026 NVIDIA CORPORATION & AFFILIATES.
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

When sharing the data, retain the attribution and license link and indicate any changes you made.

## Workflow demonstrations

| Task | Teleoperated demonstrations | Annotated demonstrations |
| --- | --- | --- |
| Franka cube stacking | [MimicGen and SkillGen](teleop_datasets/dataset_franka.hdf5) | [MimicGen](annotated_datasets/dataset_franka_annotated.hdf5), [SkillGen](annotated_datasets/dataset_franka_skillgen_annotated.hdf5) |
| G1 pick and place | [DexMimicGen](teleop_datasets/dataset_g1.hdf5) | [DexMimicGen](annotated_datasets/dataset_g1_annotated.hdf5) |
| GR-1 pick and place | [DexMimicGen](teleop_datasets/dataset_gr1.hdf5) | [DexMimicGen](annotated_datasets/dataset_gr1_annotated.hdf5) |
| GR-1T2 nut pouring | — | [ScheduleGen](annotated_datasets/dataset_gr1t2_nut_pour_schedulegen_annotated.hdf5) |

## SoftMimicGen demonstrations

The annotated Franka rope demonstrations are available for
[PhysX](annotated_datasets/dataset_franka_rope_physx_annotated.hdf5) and
[Newton](annotated_datasets/dataset_franka_rope_newton_annotated.hdf5).
See the [rope asset notice](../autodata_examples/envs/isaac_lab_arena/franka_rope/assets/NOTICE.md)
for the simulation asset's source and attribution.
