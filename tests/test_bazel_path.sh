#!/usr/bin/env bash
# The PATH this checkout starts Bazel with (bazel/path.sh), through its three ways in: tools/bazel,
# which Bazelisk runs in place of Bazel, .bazel_setup.sh, and bazel/bazel.sh. No Bazel is started:
# bazelisk, the Bazel it would name, python and the GPU tools are stand-ins.

set -euo pipefail

repo_root="${TEST_SRCDIR}/${TEST_WORKSPACE}"
tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/bazel-path.XXXXXX")"
trap 'rm -rf "${tmp_root}"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_eq() {
  [[ "$2" == "$1" ]] || fail "$3: expected '$1', got '$2'"
}

# --- tools/bazel -------------------------------------------------------------------------------

wrapper="${repo_root}/tools/bazel"
# Bazelisk passes by a wrapper it cannot execute and starts Bazel itself.
[[ -x "${wrapper}" ]] || fail "tools/bazel is not executable"

# Bazel: writes down the PATH, one variable of the caller's and the arguments it was started with.
started="${tmp_root}/started"
bazel_real="${tmp_root}/bazel-real"
cat > "${bazel_real}" << 'STUB'
#!/bin/sh
{
  printf 'PATH=%s\n' "${PATH}"
  printf 'CALLERS_VARIABLE=%s\n' "${CALLERS_VARIABLE-unset}"
  for argument in "$@"; do
    printf 'argument=[%s]\n' "${argument}"
  done
} > "${STARTED}"
exit "${BAZEL_STATUS:-0}"
STUB

# python3: answers what the case tells it to, whatever it is asked.
pythons="${tmp_root}/pythons"
mkdir -p "${pythons}"
cat > "${pythons}/python3" << 'STUB'
#!/bin/sh
printf '%s\n' "${PYTHON_SAYS-}"
exit "${PYTHON_STATUS:-0}"
STUB
chmod +x "${bazel_real}" "${pythons}/python3"

# start CALLERS_PATH [env option or NAME=VALUE ...] [-- ARGUMENT ...]: the wrapper as Bazelisk
# starts it. The test's own CONDA_PREFIX is not handed on unless the case names one.
start() {
  local callers_path=$1
  shift
  local settings=()
  while [[ $# -gt 0 && "$1" != -- ]]; do
    settings+=("$1")
    shift
  done
  [[ $# -eq 0 ]] || shift
  rm -f "${started}"
  env -u CONDA_PREFIX "${settings[@]}" PATH="${callers_path}" BAZEL_REAL="${bazel_real}" STARTED="${started}" \
    "${wrapper}" "$@"
}

bazels_path() {
  start "$@" > /dev/null
  sed -n 's/^PATH=//p' "${started}"
}

# What the caller's PATH held is gone, the stand-in python3's own directory included.
callers_path="${pythons}:${tmp_root}/callers-own:/usr/local/bin:/usr/bin"
assert_eq "/opt/env/bin:/home/someone/.local/bin:/usr/bin:/bin" \
  "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env PYTHON_SAYS=/home/someone/.local/bin)" \
  "the PATH Bazel is started with in a conda environment"
assert_eq "/home/someone/.local/bin:/usr/bin:/bin" \
  "$(bazels_path "${callers_path}" PYTHON_SAYS=/home/someone/.local/bin)" \
  "the PATH Bazel is started with outside a conda environment"

# Nothing is put in a directory's place when none is named: an empty entry, like a relative one,
# would be the directory each action and test is started in.
assert_eq "/home/someone/.local/bin:/usr/bin:/bin" \
  "$(bazels_path "${callers_path}" CONDA_PREFIX=env PYTHON_SAYS=/home/someone/.local/bin)" \
  "the PATH when CONDA_PREFIX is relative"
assert_eq "/home/someone/.local/bin:/usr/bin:/bin" \
  "$(bazels_path "${callers_path}" CONDA_PREFIX= PYTHON_SAYS=/home/someone/.local/bin)" \
  "the PATH when CONDA_PREFIX is empty"
assert_eq "/opt/env/bin:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env PYTHON_SAYS=)" \
  "the PATH when python3 names no directory"
assert_eq "/usr/bin:/bin" "$(bazels_path "${callers_path}" PYTHON_SAYS=.local/bin)" \
  "the PATH when python3 names a relative directory"
assert_eq "/usr/bin:/bin" "$(bazels_path "${callers_path}" PYTHON_SAYS=/home/someone/.local/bin PYTHON_STATUS=1)" \
  "the PATH when python3 fails"
mkdir "${tmp_root}/no-python"
assert_eq "/usr/bin:/bin" "$(bazels_path "${tmp_root}/no-python")" "the PATH when the caller has no python3"
# A caller with no PATH at all gets the same: Bazel is not left to the search path its shell assumes.
rm -f "${started}"
env -i BAZEL_REAL="${bazel_real}" STARTED="${started}" "${wrapper}" > /dev/null
[[ "$(sed -n 's/^PATH=//p' "${started}")" =~ ^(/[^:]+:)?/usr/bin:/bin$ ]] ||
  fail "the PATH when the caller has none: '$(sed -n 's/^PATH=//p' "${started}")'"

# The stand-in answers anything. This host's python3 is asked the real question: the scripts
# directory of the user scheme, which on Linux is bin under the user base.
if python3 -c 'import sysconfig; sysconfig.get_preferred_scheme' 2> /dev/null; then
  assert_eq "$(python3 -m site --user-base)/bin:/usr/bin:/bin" "$(bazels_path "${PATH}")" \
    "the PATH with this host's python3"
else
  echo "No python3 here that names a user scheme; its case is not run."
fi

# Bazel gets the arguments as they were given, the rest of the environment, and returns its status.
start "${callers_path}" CALLERS_VARIABLE=kept -- --output_base="/a b" build "" "\$HOME" -- "x  y" > /dev/null
assert_eq "CALLERS_VARIABLE=kept
argument=[--output_base=/a b]
argument=[build]
argument=[]
argument=[\$HOME]
argument=[--]
argument=[x  y]" "$(sed -n '2,$p' "${started}")" "what Bazel is started with"
status=0
start "${callers_path}" BAZEL_STATUS=42 > /dev/null || status=$?
assert_eq 42 "${status}" "the status the wrapper returns"

# Started by hand there is no Bazel to run: it says so and runs nothing.
rm -f "${started}"
status=0
env -u BAZEL_REAL PATH="${callers_path}" STARTED="${started}" "${wrapper}" build > "${tmp_root}/output" 2>&1 ||
  status=$?
[[ "${status}" -ne 0 ]] || fail "tools/bazel without BAZEL_REAL succeeded"
grep -q "BAZEL_REAL" "${tmp_root}/output" ||
  fail "tools/bazel without BAZEL_REAL does not name it: $(cat "${tmp_root}/output")"
[[ ! -e "${started}" ]] || fail "tools/bazel without BAZEL_REAL started something"

# --- .bazel_setup.sh and bazel/bazel.sh --------------------------------------------------------

fake_bin="${tmp_root}/bin"
fake_conda="${tmp_root}/conda"
fake_home="${tmp_root}/home"
mkdir -p "${fake_bin}" "${fake_conda}/bin" "${fake_home}"

# bazelisk: writes down the PATH and the arguments of each start, and answers `info` with the
# execution root the case names. It is not in any directory of the PATH Bazel gets.
bazelisk_started="${tmp_root}/bazelisk-started"
cat > "${fake_bin}/bazelisk" << 'STUB'
#!/usr/bin/env bash
{
  printf 'PATH=%s\n' "${PATH}"
  printf 'argument=[%s]\n' "$@"
} >> "${BAZELISK_STARTED}"
if [[ "$1" == info ]]; then
  printf '%s\n' "${EXECUTION_ROOT_ANSWER-}"
fi
STUB
cat > "${fake_bin}/nvidia-smi" << 'STUB'
#!/usr/bin/env bash
exit 1
STUB
cat > "${fake_conda}/bin/python" << STUB
#!/usr/bin/env bash
if [[ "\$*" == *"import torch"* ]]; then
  printf '%s\n' "cpu"
fi
exit 0
STUB
# The environment's python3 names the user's scripts directory.
cat > "${fake_conda}/bin/python3" << STUB
#!/usr/bin/env bash
printf '%s\n' "${fake_home}/.local/bin"
STUB
chmod +x "${fake_bin}/bazelisk" "${fake_bin}/nvidia-smi" "${fake_conda}/bin/python" "${fake_conda}/bin/python3"
# A profile that adds to PATH and sets another variable.
cat > "${fake_home}/.profile" << 'PROFILE'
PATH="/profile/own/bin:${PATH}"
export LD_LIBRARY_PATH="/profile/own/lib"
PROFILE

expected_path="${fake_conda}/bin:${fake_home}/.local/bin:/usr/bin:/bin"
callers_path="${fake_bin}:/caller/own/bin:${fake_conda}/bin:/usr/local/bin:/usr/bin:/bin"

# caller COMMAND...: a caller in the conda environment, with more on its PATH than Bazel is to get.
caller() {
  env -i CONDA_PREFIX="${fake_conda}" HOME="${fake_home}" LOGNAME=hm-test USER=hm-test SHELL=/bin/bash \
    PATH="${callers_path}" BAZELISK_STARTED="${bazelisk_started}" "$@"
}

# starts WHAT DIRECTORY COMMAND...: that caller runs COMMAND in DIRECTORY, from an empty record of
# bazelisk's starts. A COMMAND that fails is named, with the last it said.
starts() {
  local what=$1 directory=$2
  shift 2
  rm -f "${bazelisk_started}"
  (cd "${directory}" && caller "$@" > "${tmp_root}/output" 2>&1) ||
    fail "${what} failed: $(tail -n 3 "${tmp_root}/output" | tr '\n' ' ')"
  [[ -e "${bazelisk_started}" ]] || fail "${what} did not start bazelisk"
}

# Sourced, the setup leaves that PATH in force and in the flags for actions and repository rules,
# knows bazelisk by its path, and keeps what else the profile set.
caller bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
printf '%s\n' \"\${PATH}\" \"\${BAZEL_FLAGS}\" \"\${HM_BAZELISK}\" \"\${LD_LIBRARY_PATH}\"
export -p | grep -c -E '^declare -x (PATH|HM_BAZELISK)='" > "${tmp_root}/setup"
assert_eq "${expected_path}" "$(sed -n 1p "${tmp_root}/setup")" "the PATH .bazel_setup.sh leaves in force"
assert_eq "--action_env=PATH=${expected_path} --repo_env=PATH=${expected_path} --define=torch_backend=cpu" \
  "$(sed -n 2p "${tmp_root}/setup")" "the flags .bazel_setup.sh gives Bazel"
assert_eq "${fake_bin}/bazelisk" "$(sed -n 3p "${tmp_root}/setup")" "bazelisk by its path"
assert_eq "/profile/own/lib" "$(sed -n 4p "${tmp_root}/setup")" "the profile's LD_LIBRARY_PATH"
assert_eq 2 "$(sed -n 5p "${tmp_root}/setup")" "PATH and HM_BAZELISK exported to what the caller starts"

# bazel/bazel.sh starts that bazelisk with the same PATH, and its flags after the arguments.
expected_started="PATH=${expected_path}
argument=[build]
argument=[//some:target]
argument=[--action_env=PATH=${expected_path}]
argument=[--repo_env=PATH=${expected_path}]
argument=[--define=torch_backend=cpu]"
starts "bazel/bazel.sh" "${tmp_root}" "${repo_root}/bazel/bazel.sh" build //some:target
assert_eq "${expected_started}" "$(cat "${bazelisk_started}")" "what bazel/bazel.sh starts bazelisk with"

# A program's own arguments stay behind the flags.
starts "bazel/bazel.sh before a program's own arguments" "${tmp_root}" \
  "${repo_root}/bazel/bazel.sh" run //some:target -- --its-own "a b"
assert_eq "PATH=${expected_path}
argument=[run]
argument=[//some:target]
argument=[--action_env=PATH=${expected_path}]
argument=[--repo_env=PATH=${expected_path}]
argument=[--define=torch_backend=cpu]
argument=[--]
argument=[--its-own]
argument=[a b]" "$(cat "${bazelisk_started}")" "what bazel/bazel.sh starts bazelisk with before a program's own arguments"

# Before //... it asks the same bazelisk where the execution root is, and takes away a workspace
# link that points anywhere else.
workspace="${tmp_root}/workspace"
mkdir -p "${workspace}" "${tmp_root}/old-execution-root"
: > "${workspace}/MODULE.bazel"
ln -s "${tmp_root}/old-execution-root" "${workspace}/bazel-workspace"
starts "bazel/bazel.sh for //..." "${workspace}" env EXECUTION_ROOT_ANSWER="${tmp_root}/execution-root" \
  "${repo_root}/bazel/bazel.sh" build //...
assert_eq "PATH=${expected_path}
argument=[info]
argument=[execution_root]
argument=[--color=no]
PATH=${expected_path}
argument=[build]
argument=[//...]
argument=[--action_env=PATH=${expected_path}]
argument=[--repo_env=PATH=${expected_path}]
argument=[--define=torch_backend=cpu]" "$(cat "${bazelisk_started}")" "what bazel/bazel.sh starts bazelisk with for //..."
[[ ! -L "${workspace}/bazel-workspace" ]] || fail "bazel/bazel.sh left a workspace link to another execution root"

# A recipe that sources the setup and then starts bazel/bazel.sh, as the Makefile's develop does:
# the second sourcing runs under the PATH the first left, which does not hold bazelisk.
starts "bazel/bazel.sh after its caller sourced the setup" "${tmp_root}" \
  bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
'${repo_root}/bazel/bazel.sh' build //some:target"
assert_eq "${expected_started}" "$(cat "${bazelisk_started}")" "what bazel/bazel.sh starts after its caller sourced the setup"

# expunge goes through the same setup.
starts "expunge" "${tmp_root}" "${repo_root}/expunge"
assert_eq "PATH=${expected_path}
argument=[clean]
argument=[--expunge]" "$(cat "${bazelisk_started}")" "what expunge starts bazelisk with"

echo "PASS"
