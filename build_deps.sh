#!/bin/bash
set -euo pipefail

# Through bazel/bazel.sh, as `make deps` goes: external/hugin is a workspace of its own, without
# this one's tools/bazel, and bazel.sh starts Bazel there with the same PATH.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}/external/hugin"
"${repo_root}/bazel/bazel.sh" run //:install_tree -- --prefix="${CONDA_PREFIX:?CONDA_PREFIX must be set}"
