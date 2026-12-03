# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structurally validate AutoData HDF5 datasets.

Prints a summary table (episode count, env id, sim args) per file followed by any issues.

Usage::

    python scripts/validate_dataset.py <file.hdf5> [<file2.hdf5> ...]
    python scripts/validate_dataset.py directory/*.hdf5
    python scripts/validate_dataset.py <generated.hdf5> --report --result_file <result.json> [--gate <gate.yaml>]

The command exits nonzero if any supplied file is invalid or a gated metric violates its bound.
"""

from __future__ import annotations

import argparse
import h5py
import importlib
import json
import numpy as np
import os
import sys

from autodata_metrics import build_report, format_report, gate_results, load_gate

REQUIRED_DEMO_FIELDS = {
    "actions": h5py.Dataset,
    "initial_state": h5py.Group,
    "obs": h5py.Group,
}


class ValidationResult:
    """Outcome of validating a single HDF5 file."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.num_episodes: int | None = None
        self.env_name: str | None = None
        self.sim_args: dict | None = None
        self.env_args: object | None = None
        self.issues: list[str] = []

    @property
    def valid(self) -> bool:
        return not self.issues


def _decode(value: object) -> str:
    """Decode an HDF5 attribute value to str."""

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value if isinstance(value, str) else str(value)


def validate_file(path: str, *, check_arrays: bool = False) -> ValidationResult:
    """Validate one HDF5 dataset and collect its metadata.

    Args:
        path: Dataset to read.
        check_arrays: Whether to also check finite numeric values and observation/action alignment.
    """

    result = ValidationResult(path)

    if not os.path.exists(path):
        result.issues.append("file does not exist")
        return result

    try:
        h5_file = h5py.File(path, "r")
    except Exception as exc:  # report any failures (not HDF5, corrupt, permissions, etc.)
        result.issues.append(f"could not open as HDF5: {exc}")
        return result

    with h5_file:
        if "data" not in h5_file:
            result.issues.append("missing top-level 'data' group")
            return result
        data = h5_file["data"]
        if not isinstance(data, h5py.Group):
            result.issues.append("top-level 'data' is not a group")
            return result

        _read_env_metadata(data, result)

        episode_names = list(data.keys())
        result.num_episodes = len(episode_names)
        if result.num_episodes == 0:
            result.issues.append("dataset is empty (no episodes under 'data')")
            return result

        for name in episode_names:
            demo = data[name]
            if not isinstance(demo, h5py.Group):
                result.issues.append(f"{name}: not a group")
                continue
            missing = [field for field in REQUIRED_DEMO_FIELDS if field not in demo]
            if missing:
                result.issues.append(f"{name}: missing required field(s): {', '.join(missing)}")
            # Present fields must be the right kind: actions is a dataset, initial_state/obs are groups.
            for field, expected_kind in REQUIRED_DEMO_FIELDS.items():
                if field in demo and not isinstance(demo[field], expected_kind):
                    kind = "group" if expected_kind is h5py.Group else "dataset"
                    result.issues.append(f"{name}: '{field}' must be a {kind}")
            if check_arrays and isinstance(demo.get("actions"), h5py.Dataset):
                _validate_arrays(demo, result)

    return result


def _validate_arrays(episode: h5py.Group, result: ValidationResult) -> None:
    """Check numeric values in chunks and observation lengths without loading image arrays."""
    actions = episode["actions"]
    if actions.ndim == 0 or len(actions) == 0:
        result.issues.append(f"{episode.name}: actions must have a nonempty time dimension")
        return

    def check(name: str, node: h5py.Group | h5py.Dataset) -> None:
        """Check one episode array and append any invalid values or lengths."""
        if not isinstance(node, h5py.Dataset):
            return
        if name.startswith("obs/") and (node.ndim == 0 or len(node) != len(actions)):
            result.issues.append(f"{episode.name}/{name}: observation length differs from actions")
        if np.issubdtype(node.dtype, np.inexact):
            chunks = (
                (node[()],) if node.ndim == 0 else (node[start : start + 256] for start in range(0, len(node), 256))
            )
            if any(not np.isfinite(chunk).all() for chunk in chunks):
                result.issues.append(f"{episode.name}/{name}: contains non-finite numeric values")

    episode.visititems(check)


def _read_env_metadata(data: h5py.Group, result: ValidationResult) -> None:
    """Parse the env_args attribute of the dataset (env id + sim args)."""

    env_args_raw = data.attrs.get("env_args")
    if env_args_raw is None:
        return
    try:
        env_args = json.loads(_decode(env_args_raw))
    except (json.JSONDecodeError, TypeError):
        result.env_args = _decode(env_args_raw)  # keep the raw value if it is not valid JSON
        return
    result.env_args = env_args
    if isinstance(env_args, dict):
        result.env_name = env_args.get("env_name")
        sim_args = env_args.get("sim_args")
        result.sim_args = sim_args if isinstance(sim_args, dict) else None


def _format_sim_args(sim_args: dict | None) -> str:
    if not sim_args:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in sim_args.items())


def _render_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Render a table given headers and rows."""

    columns = list(zip(headers, *rows)) if rows else [(h,) for h in headers]
    widths = [max(len(str(cell)) for cell in col) for col in columns]

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(str(cell).ljust(width) for cell, width in zip(row, widths))

    return "\n".join([fmt(headers), fmt(tuple("-" * w for w in widths)), *(fmt(row) for row in rows)])


def print_results(results: list[ValidationResult]) -> None:
    """Print the summary table followed by per-file issues."""
    rows = [
        (
            r.path,
            "-" if r.num_episodes is None else str(r.num_episodes),
            r.env_name or "-",
            _format_sim_args(r.sim_args),
            "VALID" if r.valid else "INVALID",
        )
        for r in results
    ]
    print(_render_table(("File", "Episodes", "Env ID", "sim_args", "Status"), rows))

    for r in results:
        if not r.valid:
            print(f"\n{r.path}: INVALID")
            for issue in r.issues:
                print(f"  - {issue}")


def main(argv: list[str] | None = None) -> int:
    """Validate the requested files and return nonzero if any are invalid."""

    parser = argparse.ArgumentParser(description="Validate AutoData demonstration HDF5 datasets.")
    parser.add_argument("files", nargs="+", help="HDF5 dataset file(s) to validate.")
    parser.add_argument(
        "--check_arrays", action="store_true", help="Check finite values and observation/action lengths."
    )
    parser.add_argument("--report", action="store_true", help="Also report the metrics of a single dataset.")
    parser.add_argument("--result_file", help="Generation result (generate_dataset.py --result_file) of the dataset.")
    parser.add_argument("--source", help="Source dataset the generation started from.")
    parser.add_argument(
        "--metrics", action="append", default=[], help="Module registering more metrics; may be repeated."
    )
    parser.add_argument("--gate", help="YAML of metric bounds; a violated bound makes the command fail.")
    parser.add_argument("--report_file", help="Also write the report as JSON to this file.")
    args = parser.parse_args(argv)
    if args.report and len(args.files) != 1:
        parser.error("--report takes exactly one dataset")
    given = [f"--{name}" for name in ("result_file", "source", "metrics", "gate", "report_file") if getattr(args, name)]
    if given and not args.report:
        parser.error(f"{', '.join(given)} only apply with --report")
    try:
        gate = load_gate(args.gate) if args.gate else None
    except ValueError as exc:
        parser.error(str(exc))

    results = [validate_file(path, check_arrays=args.check_arrays) for path in args.files]
    print_results(results)

    num_invalid = sum(not r.valid for r in results)
    total = len(results)
    print()
    print(f"All {total} file(s) valid." if num_invalid == 0 else f"{num_invalid} of {total} file(s) invalid.")

    # A run whose every attempt failed leaves an empty dataset; its run metrics are still worth reporting.
    violations = []
    if args.report and results[0].num_episodes is not None:
        for module in args.metrics:
            importlib.import_module(module)
        source = validate_file(args.source) if args.source else None
        if source is not None and source.num_episodes is None:
            print(f"\nReport refused: {args.source}: {'; '.join(source.issues)}")
            return 1
        try:
            report = build_report(args.files[0], result_file=args.result_file, source=args.source)
        except ValueError as exc:
            print(f"\nReport refused: {exc}")
            return 1
        results = gate_results(report, gate) if gate is not None else None
        print()
        print(format_report(report, results))
        if args.report_file:
            os.makedirs(os.path.dirname(args.report_file) or ".", exist_ok=True)
            with open(args.report_file, "w", encoding="utf-8") as report_handle:
                json.dump(report, report_handle, indent=2, default=_json_value)
                report_handle.write("\n")
        if results is not None:
            violations = [f"{name}: {reason}" for name, reason in results.items() if reason is not None]
            print("\nGate passed." if not violations else "\nGate failed:\n  " + "\n  ".join(violations))

    return 1 if num_invalid or violations else 0


def _json_value(value: object) -> object:
    """JSON form of the numpy scalars and arrays that metric values may hold."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


if __name__ == "__main__":
    sys.exit(main())
