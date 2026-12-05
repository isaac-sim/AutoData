#!/bin/bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the AutoData test suite inside the repo's GPU Docker image.
# This is the single entry point shared by local runs and CI: it wraps
# ./docker/run_docker.sh so a developer reproduces a CI failure with one command:
#
#   ./scripts/ci/run_tests.sh
#
# Requires a GPU host with the NVIDIA container runtime and nvidia-smi (used by
# run_docker.sh -c to detect the GPU arch for the cuRobo build).

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration (override via environment)
# ---------------------------------------------------------------------------
# Test path(s) collected by pytest, relative to the repo root. May be a single
# path or several space-separated paths. Premerge scopes this to the correctness
# suites; the nightly leaves it at the default (the whole test tree).
TEST_PATH="${TEST_PATH:-autodata_tests/}"
# Optional pytest marker expression. Empty (the default) applies no marker
# filter and runs everything collected under TEST_PATH. Note: use `-` (not `:-`)
# so an explicitly empty value from a caller is honored rather than defaulted.
PYTEST_MARK="${PYTEST_MARK-}"
# Set to "true" to rebuild the image using Docker's layer cache.
FORCE_REBUILD="${FORCE_REBUILD:-false}"
# Per-subprocess wall-clock timeout (seconds) for the data-generation child.
# run_docker.sh gives the container a fresh environment, so this is forwarded
# explicitly on the in-container command line rather than exported on the host.
SUBPROCESS_TIMEOUT="${AUTODATA_SUBPROCESS_TIMEOUT:-1200}"
# Writable container-local cache for Warp and tools that honor XDG_CACHE_HOME.
# Arena's hard-coded home cache is handled separately below.
CONTAINER_CACHE_DIR="${CONTAINER_CACHE_DIR:-/tmp/autodata_ci_cache}"
# Arena's composed USD cache ignores XDG_CACHE_HOME and writes under ~/.cache.
# Mount a fresh directory owned by the runner instead of its shared host cache.
# RUNNER_TEMP is cleaned by Actions; local invocations fall back to TMPDIR or /tmp.
AUTODATA_DOCKER_CACHE_DIR="${AUTODATA_DOCKER_CACHE_DIR:-$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/autodata-ci-cache.XXXXXX")}"
export AUTODATA_DOCKER_CACHE_DIR
# Optional JUnit report dir (repo-relative). The repo is bind-mounted, so a report
# written here lands on the host for CI to collect.
RESULTS_DIR="${AUTODATA_RESULTS_DIR-}"
# ---------------------------------------------------------------------------

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)
cd "${REPO_ROOT}"

# cuRobo (-c) is required for the SkillGen tests; one image covers the whole suite.
RUN_DOCKER_ARGS=(-c)
if test "${FORCE_REBUILD}" = true; then
    RUN_DOCKER_ARGS+=(-r)
fi

# Build the in-container command. `env VAR=...` forwards config into the
# container (run_docker.sh passes trailing args through verbatim, and the values
# are inherited by the data-generation subprocess pytest spawns). Call
# the image's Python explicitly so it does not depend on shell aliases.
# XDG_CACHE_HOME/WARP_CACHE_PATH keep those
# caches container-local; Arena uses the writable bind mount configured above.
PYTEST_ARGS=(
    env
    # TODO(@peterd, 2026-12-02): Remove this override once api.lightwheel.net works reliably again.
    "LW_API_ENDPOINT=${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}"
    "AUTODATA_SUBPROCESS_TIMEOUT=${SUBPROCESS_TIMEOUT}"
    "AUTODATA_BENCHMARK_DIR=${AUTODATA_BENCHMARK_DIR-}"
    "XDG_CACHE_HOME=${CONTAINER_CACHE_DIR}"
    "WARP_CACHE_PATH=${CONTAINER_CACHE_DIR}/warp"
    python -m pytest -sv --durations=0
)
if [[ -n "${RESULTS_DIR}" ]]; then
    # Pre-create on the host so the container can write into the bind-mounted dir.
    mkdir -p "${RESULTS_DIR}"
    PYTEST_ARGS+=("--junitxml=${RESULTS_DIR}/junit.xml")
fi
if [[ -n "${PYTEST_MARK}" ]]; then
    PYTEST_ARGS+=(-m "${PYTEST_MARK}")
fi
# TEST_PATH may list multiple paths; split on whitespace into separate args.
read -r -a TEST_PATHS <<< "${TEST_PATH}"
PYTEST_ARGS+=("${TEST_PATHS[@]}")

echo ">>> Running tests (mark='${PYTEST_MARK:-<all>}', paths='${TEST_PATH}', rebuild=${FORCE_REBUILD})"
exec ./docker/run_docker.sh "${RUN_DOCKER_ARGS[@]}" "${PYTEST_ARGS[@]}"
