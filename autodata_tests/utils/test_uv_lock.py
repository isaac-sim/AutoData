# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoData's uv lock must keep the stack that Arena's lock validated, apart from listed security fixes."""

import tomllib
from collections import defaultdict
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from autodata_tests.utils.constants import TestPaths

ROOT = Path(TestPaths.repo_root)
ARENA = ROOT / "submodules/IsaacLab-Arena"
# Security fixes that Arena's lock does not have yet: package -> the version that AutoData locks and qualifies.
AHEAD_OF_ARENA = {
    "aiohttp": "3.14.5",  # GHSA-5wr8-gcqf-gqf3; 3.14.4 closes some WebSocket clients with code 1002.
    "asteval": "1.0.10",  # GHSA-9w56-46f6-3qhx
    "azure-identity": "1.16.1",  # GHSA-m5vv-6r4h-3vj9
    "certifi": "2026.11.20",  # GHSA-6q48-6c7w-9gw2; 2026.10.18 removed all emSign roots.
    "click": "8.5.1",  # BDSA-2026-8730
    "filelock": "4.2.12",  # GHSA-v4x8-3wr5-3wq8
    "fsspec": "2026.6.0",  # GHSA-27vj-qcqg-25rc
    "gitpython": "3.2.1",  # GHSA-83vg-56qc-22m7
    "hydra-core": "1.3.8",  # GHSA-wf6j-7hvr-gr93
    "idna": "3.15",  # GHSA-65pc-fj4g-8rjx
    "msgpack": "1.2.4",  # GHSA-j8c6-9vc5-hj6x
    "oauthlib": "4.0.1",  # GHSA-3jp2-3mrg-2vxc
    "onnx": "1.23.2",  # GHSA-xrch-8vh7-h656
    "pillow": "13.0.0",  # GHSA-332p-7hrc-92wf
    "pydantic": "2.14.4",  # BDSA-2026-40849, BDSA-2026-40852, BDSA-2026-40856, BDSA-2026-40858, BDSA-2026-40867
    "pydantic-core": "2.50.5",  # pydantic 2.14.4 requires it.
    "pyjwt": "2.15.1",  # GHSA-42vr-xj54-vc7v; 2.15.1 also fixes a padding regression from 2.14.0.
    "requests": "2.33.1",  # GHSA-gc5v-m9x4-r6x2
    "typing-inspection": "0.4.4",  # pydantic 2.14.4 requires it.
    "urllib3": "2.8.0",  # GHSA-8988-9cw3-xx77
    "werkzeug": "3.1.9",  # GHSA-g6x2-hccm-hh4m
    "yarl": "1.25.1",  # aiohttp 3.14.5 requires it.
    "tensordict": "0.15.7",  # Arena's 0.13.0 pulls in orjson.
}
# Indirect dependencies that AutoData pins at the version Arena's lock has, so that nSpect sees an exact pin.
PINNED_AT_ARENA = {
    "setuptools": "81.0.0",  # torch 2.11 requires setuptools<82.
}
RESTORE = "uv lock " + " ".join(f"--upgrade-package {name}=={version}" for name, version in AHEAD_OF_ARENA.items())
RESEED = f"cp submodules/IsaacLab-Arena/uv.lock uv.lock && uv lock && {RESTORE}"


def _load(path: Path) -> dict:
    return tomllib.loads(path.read_text())


def _name(requirement: str) -> str:
    return canonicalize_name(Requirement(requirement).name)


def _resolution(lock: Path) -> dict[str, list]:
    # A lock can hold several records of one package, one per resolution fork. Dependency markers are left out:
    # uv writes equivalent markers differently depending on the root project.
    records = defaultdict(list)
    for package in _load(lock)["package"]:
        dependencies = sorted(
            (dependency["name"], dependency.get("version", ""), dependency.get("extra", []))
            for dependency in package.get("dependencies", [])
        )
        records[package["name"]].append((package.get("version", ""), dependencies))
    return {name: sorted(entries) for name, entries in records.items()}


def test_shared_packages_keep_arena_resolution():
    autodata = _resolution(ROOT / "uv.lock")
    arena = _resolution(ARENA / "uv.lock")
    drift = {
        name: (arena[name], autodata[name])
        for name in (arena.keys() & autodata.keys()) - AHEAD_OF_ARENA.keys()
        if arena[name] != autodata[name]
    }
    assert not drift, f"Run `{RESEED}` with the uv version in .github/workflows/ci.yml. Arena vs AutoData: {drift}"


def test_listed_packages_stay_ahead_of_arena():
    autodata = _resolution(ROOT / "uv.lock")
    arena = _resolution(ARENA / "uv.lock")
    unlocked = [name for name in AHEAD_OF_ARENA if name not in autodata]
    assert not unlocked, (
        "AutoData no longer locks these. Remove them from AHEAD_OF_ARENA, and remove their [tool.uv] override pins "
        f"from pyproject.toml: {unlocked}"
    )
    changed = {}
    for name, version in AHEAD_OF_ARENA.items():
        locked = [locked_version for locked_version, _ in autodata[name]]
        if locked != [version]:
            changed[name] = locked
    assert not changed, (
        "Put back any [tool.uv] override pin that these packages lost, then run "
        f"`{RESTORE}` with the uv version in .github/workflows/ci.yml. Locked now: {changed}"
    )
    caught_up = [
        name
        for name, version in AHEAD_OF_ARENA.items()
        if name in arena and min(Version(locked) for locked, _ in arena[name]) >= Version(version)
    ]
    assert not caught_up, (
        "Arena's lock has these versions. Remove them from AHEAD_OF_ARENA, and make their [tool.uv] entries in "
        f"pyproject.toml equal Arena's: {caught_up}"
    )


def test_pinned_packages_match_arena():
    autodata = _resolution(ROOT / "uv.lock")
    arena = _resolution(ARENA / "uv.lock")
    moved = {
        name: [locked for locked, _ in arena.get(name, [])]
        for name, version in PINNED_AT_ARENA.items()
        if [locked for locked, _ in arena.get(name, [])] != [version]
        or [locked for locked, _ in autodata.get(name, [])] != [version]
    }
    assert not moved, (
        "Arena's lock has these versions. Update their pins in PINNED_AT_ARENA and [tool.uv] override-dependencies in "
        f"pyproject.toml, then run `uv lock --upgrade-package <name>==<version>`: {moved}"
    )


def test_resolver_settings_mirror_arena():
    autodata = _load(ROOT / "pyproject.toml")["tool"]["uv"]
    arena = _load(ARENA / "pyproject.toml")["tool"]["uv"]
    # uv deprecates Arena's prerelease mode; if-necessary resolves this stack identically.
    if arena["prerelease"] == "if-necessary-or-explicit":
        arena["prerelease"] = "if-necessary"
    for key in ("override-dependencies", "constraint-dependencies"):
        # An AutoData entry for a listed package replaces Arena's entries for it; Arena's other entries still count.
        replaced = {_name(entry) for entry in autodata[key]} & (AHEAD_OF_ARENA.keys() | PINNED_AT_ARENA.keys())
        for settings in (autodata, arena):
            settings[key] = [entry for entry in settings[key] if _name(entry) not in replaced]
    for key in ("environments", "prerelease", "index-strategy", "override-dependencies", "constraint-dependencies"):
        assert autodata[key] == arena[key], f"[tool.uv] {key} differs from Arena's"
