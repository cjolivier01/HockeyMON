#!/usr/bin/env bash
# The PATH this checkout starts Bazel with (bazel/path.sh), through its ways in: tools/bazel, which
# Bazelisk runs in place of Bazel, .bazel_setup.sh, and bazel/bazel.sh with the two scripts that
# start it, expunge and build_deps.sh. No Bazel is started: bazelisk, the Bazel it would name, the
# installer and the environment's python are stand-ins. The python3 the rule asks is this host's
# /usr/bin/python3, steered by the two things its answer follows, PYTHONUSERBASE and PYTHONHOME.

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

# A python3 of the caller's, first on its PATH: it answers what the case tells it to. The rule is
# not to ask it.
callers_python="${tmp_root}/callers-python"
mkdir -p "${callers_python}"
cat > "${callers_python}/python3" << 'STUB'
#!/bin/sh
printf '%s\n' "${CALLERS_PYTHON_SAYS-}"
exit "${CALLERS_PYTHON_STATUS:-0}"
STUB
chmod +x "${bazel_real}" "${callers_python}/python3"

# start CALLERS_PATH [NAME=VALUE ...] [-- ARGUMENT ...]: the wrapper as Bazelisk starts it, by its
# path and from a directory that is not the checkout. The test's own CONDA_PREFIX, PYTHONUSERBASE
# and PYTHONHOME are not handed on unless the case names one.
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
  (cd "${tmp_root}" && env -u CONDA_PREFIX -u PYTHONUSERBASE -u PYTHONHOME "${settings[@]}" PATH="${callers_path}" \
    BAZEL_REAL="${bazel_real}" STARTED="${started}" "${wrapper}" "$@")
}

bazels_path() {
  start "$@" > /dev/null
  sed -n 's/^PATH=//p' "${started}"
}

callers_path="${callers_python}:${tmp_root}/callers-own:/usr/local/bin:/usr/bin"

if /usr/bin/python3 -c 'import sysconfig; sysconfig.get_preferred_scheme' 2> /dev/null; then
  # The scripts directory of the user scheme is bin under the user base. What the caller's PATH
  # held is gone.
  users_scripts="$(env -u PYTHONUSERBASE -u PYTHONHOME /usr/bin/python3 -m site --user-base)/bin"
  assert_eq "/opt/env/bin:${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env)" \
    "the PATH Bazel is started with in a conda environment"
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}")" \
    "the PATH Bazel is started with outside a conda environment"
  assert_eq "/opt/env/bin:/somewhere/else/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env PYTHONUSERBASE=/somewhere/else)" \
    "the PATH under another user base"
  assert_eq "/with a space/env/bin:/with a space/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" "CONDA_PREFIX=/with a space/env" "PYTHONUSERBASE=/with a space")" \
    "the PATH when the two directories have a space in their names"
  assert_eq "/opt/env/bin:${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env/)" \
    "the PATH when CONDA_PREFIX ends in a slash"

  # The caller's PATH has no say in it, whatever python3 comes first there: one that names another
  # directory, one that fails, none at all.
  assert_eq "${users_scripts}:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CALLERS_PYTHON_SAYS=/the/callers/python/bin)" \
    "the PATH when the caller's python3 names another directory"
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CALLERS_PYTHON_STATUS=1)" \
    "the PATH when the caller's python3 fails"
  mkdir "${tmp_root}/no-python"
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${tmp_root}/no-python")" \
    "the PATH when the caller has no python3"

  # Nothing is put in a directory's place when what names it cannot be one entry of a PATH: a
  # relative one, like an empty one, would be the directory each action and test is started in,
  # and a colon or a line break would make it two.
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=env)" \
    "the PATH when CONDA_PREFIX is relative"
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=)" \
    "the PATH when CONDA_PREFIX is empty"
  assert_eq "${users_scripts}:/usr/bin:/bin" "$(bazels_path "${callers_path}" CONDA_PREFIX=/one:/two)" \
    "the PATH when CONDA_PREFIX holds a colon"
  assert_eq "${users_scripts}:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" "CONDA_PREFIX=$(printf '/one\n/two')")" \
    "the PATH when CONDA_PREFIX holds a line break"
  assert_eq "/opt/env/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env PYTHONUSERBASE=relative/base)" \
    "the PATH when the user base is relative"
  assert_eq "/opt/env/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env PYTHONUSERBASE=/one:/two)" \
    "the PATH when the user base holds a colon"
  assert_eq "/opt/env/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env "PYTHONUSERBASE=$(printf '/one\n/two')")" \
    "the PATH when the user base holds a line break"
  # Nor when python3 does not answer: with a home that is not there it cannot start. What it says
  # about that is not passed on.
  start "${callers_path}" CONDA_PREFIX=/opt/env PYTHONHOME="${tmp_root}/no-python-home" > /dev/null 2> "${tmp_root}/said"
  assert_eq "/opt/env/bin:/usr/bin:/bin" "$(sed -n 's/^PATH=//p' "${started}")" "the PATH when python3 does not start"
  [[ ! -s "${tmp_root}/said" ]] ||
    fail "the wrapper passed on what a python3 that does not start said: $(cat "${tmp_root}/said")"
else
  echo "No /usr/bin/python3 here that names a user scheme: Bazel gets no scripts directory, and the cases of one are not run."
  users_scripts=""
  assert_eq "/opt/env/bin:/usr/bin:/bin" \
    "$(bazels_path "${callers_path}" CONDA_PREFIX=/opt/env CALLERS_PYTHON_SAYS=/the/callers/python/bin)" \
    "the PATH Bazel is started with in a conda environment"
fi

# A caller with no PATH at all gets the same: Bazel is not left to the search path its shell assumes.
rm -f "${started}"
(cd "${tmp_root}" && env -i BAZEL_REAL="${bazel_real}" STARTED="${started}" "${wrapper}" > /dev/null)
[[ "$(sed -n 's/^PATH=//p' "${started}")" =~ ^(/[^:]+:)?/usr/bin:/bin$ ]] ||
  fail "the PATH when the caller has none: '$(sed -n 's/^PATH=//p' "${started}")'"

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

# Started by its name from its own directory, as a person might, it finds the rule as well.
rm -f "${started}"
(cd "${repo_root}/tools" && env -u CONDA_PREFIX -u PYTHONUSERBASE -u PYTHONHOME CONDA_PREFIX=/opt/env \
  PATH="${callers_path}" BAZEL_REAL="${bazel_real}" STARTED="${started}" sh bazel > /dev/null)
assert_eq "/opt/env/bin:${users_scripts:+${users_scripts}:}/usr/bin:/bin" "$(sed -n 's/^PATH=//p' "${started}")" \
  "the PATH when the wrapper is started by its name from its own directory"

# Started without a Bazel to run it fails, and says what it is missing.
status=0
env -u BAZEL_REAL PATH="${callers_path}" "${wrapper}" build > "${tmp_root}/output" 2>&1 || status=$?
[[ "${status}" -ne 0 ]] || fail "tools/bazel without BAZEL_REAL succeeded"
grep -q "BAZEL_REAL" "${tmp_root}/output" ||
  fail "tools/bazel without BAZEL_REAL does not name it: $(cat "${tmp_root}/output")"

# --- .bazel_setup.sh and bazel/bazel.sh --------------------------------------------------------

fake_bin="${tmp_root}/bin"
fake_conda="${tmp_root}/conda"
fake_home="${tmp_root}/home"
mkdir -p "${fake_bin}" "${fake_conda}/bin" "${fake_home}"

# bazelisk: writes down the PATH and the arguments of each start, and the directory of the last,
# and answers `info` with the execution root the case names. It is not in any directory of the
# PATH Bazel gets.
bazelisk_started="${tmp_root}/bazelisk-started"
cat > "${fake_bin}/bazelisk" << 'STUB'
#!/usr/bin/env bash
{
  printf 'PATH=%s\n' "${PATH}"
  printf 'argument=[%s]\n' "$@"
} >> "${BAZELISK_STARTED}"
pwd > "${BAZELISK_STARTED}.directory"
if [[ "$1" == info ]]; then
  printf '%s\n' "${EXECUTION_ROOT_ANSWER-}"
fi
STUB
cat > "${fake_bin}/nvidia-smi" << 'STUB'
#!/usr/bin/env bash
exit 1
STUB
# The environment's python: no GPU backend, and its prefix is the environment.
cat > "${fake_conda}/bin/python" << STUB
#!/usr/bin/env bash
if [[ "\$*" == *"import torch"* ]]; then
  printf '%s\n' "cpu"
elif [[ "\$*" == *"import sys; print(sys.prefix)"* ]]; then
  printf '%s\n' "${fake_conda}"
fi
exit 0
STUB
chmod +x "${fake_bin}/bazelisk" "${fake_bin}/nvidia-smi" "${fake_conda}/bin/python"
# A profile that adds a directory to PATH and sets another variable.
profiles_bin="${tmp_root}/profiles-own-bin"
mkdir -p "${profiles_bin}"
cat > "${fake_home}/.profile" << PROFILE
PATH="${profiles_bin}:\${PATH}"
export LD_LIBRARY_PATH="/profile/own/lib"
PROFILE

# The user's scripts directory follows HOME, which is the stand-in home here.
expected_path="${fake_conda}/bin:${users_scripts:+${fake_home}/.local/bin:}/usr/bin:/bin"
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
print_setup="printf '%s\n' \"\${PATH}\" \"\${BAZEL_FLAGS}\" \"\${HM_BAZELISK}\" \"\${LD_LIBRARY_PATH}\""
caller bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
${print_setup}
export -p | grep -c -E '^declare -x HM_BAZELISK=' || true" > "${tmp_root}/setup"
assert_eq "${expected_path}" "$(sed -n 1p "${tmp_root}/setup")" "the PATH .bazel_setup.sh leaves in force"
assert_eq "--action_env=PATH=${expected_path} --repo_env=PATH=${expected_path} --define=torch_backend=cpu" \
  "$(sed -n 2p "${tmp_root}/setup")" "the flags .bazel_setup.sh gives Bazel"
assert_eq "${fake_bin}/bazelisk" "$(sed -n 3p "${tmp_root}/setup")" "bazelisk by its path"
assert_eq "/profile/own/lib" "$(sed -n 4p "${tmp_root}/setup")" "the profile's LD_LIBRARY_PATH"
assert_eq 1 "$(sed -n 5p "${tmp_root}/setup")" "HM_BAZELISK exported to what the caller starts"

# What it starts gets that PATH from a caller that had none to hand on, too. Such a caller names
# bazelisk itself, having no PATH to find it on.
env -i CONDA_PREFIX="${fake_conda}" HOME="${fake_home}" LOGNAME=hm-test USER=hm-test SHELL=/bin/bash \
  HM_BAZELISK="${fake_bin}/bazelisk" /bin/bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
/usr/bin/env" > "${tmp_root}/setup-environment"
assert_eq "PATH=${expected_path}" "$(grep '^PATH=' "${tmp_root}/setup-environment")" \
  "the PATH .bazel_setup.sh hands on from a caller without one"

# Without CONDA_PREFIX the setup takes the environment of the python on the caller's PATH, as it
# did before, so there the caller's PATH still chooses the first entry. A recipe of the Makefile
# sources the setup with unset variables refused.
env -i HOME="${fake_home}" LOGNAME=hm-test USER=hm-test SHELL=/bin/bash PATH="${callers_path}" \
  bash -c "set -u
source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
${print_setup}" > "${tmp_root}/setup"
assert_eq "${expected_path}" "$(sed -n 1p "${tmp_root}/setup")" \
  "the PATH .bazel_setup.sh leaves in force when CONDA_PREFIX is not set"

# bazelisk is found before the PATH is replaced. A caller's stale answer is not kept.
caller env HM_BAZELISK="${tmp_root}/gone/bazelisk" bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
${print_setup}" > "${tmp_root}/setup"
assert_eq "${fake_bin}/bazelisk" "$(sed -n 3p "${tmp_root}/setup")" "bazelisk when the caller names one that is gone"
# It need not be on the caller's own PATH: a directory the profile adds will do, and so will the
# user's scripts directory, which the PATH Bazel gets holds. The caller's PATH is searched first,
# so the second case needs a host without a bazelisk in /usr/bin or /bin.
without_bazelisk="/caller/own/bin:${fake_conda}/bin:/usr/bin:/bin"
found_bazelisk() {
  env -i CONDA_PREFIX="${fake_conda}" HOME="${fake_home}" LOGNAME=hm-test USER=hm-test SHELL=/bin/bash \
    PATH="${without_bazelisk}" bash -c "source '${repo_root}/.bazel_setup.sh' > /dev/null 2>&1
${print_setup}" | sed -n 3p
}
cp "${fake_bin}/bazelisk" "${profiles_bin}/bazelisk"
assert_eq "${profiles_bin}/bazelisk" "$(found_bazelisk)" "bazelisk when only the profile's PATH holds it"
rm "${profiles_bin}/bazelisk"
if [[ -n "${users_scripts}" ]] && ! PATH=/usr/bin:/bin command -v bazelisk > /dev/null; then
  mkdir -p "${fake_home}/.local/bin"
  cp "${fake_bin}/bazelisk" "${fake_home}/.local/bin/bazelisk"
  assert_eq "${fake_home}/.local/bin/bazelisk" "$(found_bazelisk)" \
    "bazelisk when only the user's scripts directory holds it"
  rm "${fake_home}/.local/bin/bazelisk"
fi
# Found nowhere, the installer is run once and the launch ends by saying what is missing. The case
# needs a host without a bazelisk where the installer would put one.
if PATH=/usr/bin:/bin:/usr/local/bin command -v bazelisk > /dev/null; then
  echo "This host has a bazelisk in a system directory; the case of none anywhere is not run."
else
  mkdir -p "${tmp_root}/no-bazelisk/scripts"
  cat > "${tmp_root}/no-bazelisk/scripts/install_bazelisk.sh" << STUB
#!/usr/bin/env bash
echo ran >> "${tmp_root}/no-bazelisk/installer-ran"
if [[ -n "\${INSTALLER_PUTS_IT_IN-}" ]]; then
  mkdir -p "\${INSTALLER_PUTS_IT_IN}"
  cp "${fake_bin}/bazelisk" "\${INSTALLER_PUTS_IT_IN}/bazelisk"
fi
STUB
  chmod +x "${tmp_root}/no-bazelisk/scripts/install_bazelisk.sh"
  rm -f "${bazelisk_started}"
  status=0
  (cd "${tmp_root}/no-bazelisk" && env -i CONDA_PREFIX="${fake_conda}" HOME="${fake_home}" LOGNAME=hm-test \
    USER=hm-test SHELL=/bin/bash PATH="${without_bazelisk}" BAZELISK_STARTED="${bazelisk_started}" \
    "${repo_root}/bazel/bazel.sh" build //some:target > "${tmp_root}/output" 2>&1) || status=$?
  [[ "${status}" -ne 0 ]] || fail "bazel/bazel.sh succeeded with no bazelisk anywhere"
  # It ends there: nothing of the setup or of the launch follows the message.
  [[ "$(tail -n 1 "${tmp_root}/output")" == "bazelisk is not on PATH"* ]] ||
    fail "bazel/bazel.sh with no bazelisk anywhere does not end by saying so: $(tail -n 3 "${tmp_root}/output" | tr '\n' ' ')"
  assert_eq "ran" "$(cat "${tmp_root}/no-bazelisk/installer-ran")" "the installer's runs when bazelisk is nowhere"
  [[ ! -e "${bazelisk_started}" ]] || fail "bazel/bazel.sh started a bazelisk that is nowhere"
  # What the installer puts in a directory of Bazel's PATH is found and started.
  if [[ -n "${users_scripts}" ]]; then
    (cd "${tmp_root}/no-bazelisk" && env -i CONDA_PREFIX="${fake_conda}" HOME="${fake_home}" LOGNAME=hm-test \
      USER=hm-test SHELL=/bin/bash PATH="${without_bazelisk}" BAZELISK_STARTED="${bazelisk_started}" \
      INSTALLER_PUTS_IT_IN="${fake_home}/.local/bin" \
      "${repo_root}/bazel/bazel.sh" build //some:target > "${tmp_root}/output" 2>&1) ||
      fail "bazel/bazel.sh failed after the installer installed bazelisk: $(tail -n 3 "${tmp_root}/output" | tr '\n' ' ')"
    assert_eq "PATH=${expected_path}" "$(sed -n 1p "${bazelisk_started}")" "the PATH of a bazelisk the installer installed"
    rm "${fake_home}/.local/bin/bazelisk"
  fi
fi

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

# build_deps.sh starts it in external/hugin, a workspace of its own, through bazel/bazel.sh.
checkout="${tmp_root}/checkout"
mkdir -p "${checkout}/bazel" "${checkout}/external/hugin"
cp "${repo_root}/build_deps.sh" "${repo_root}/.bazel_setup.sh" "${checkout}/"
cp "${repo_root}/bazel/bazel.sh" "${repo_root}/bazel/path.sh" "${checkout}/bazel/"
: > "${checkout}/external/hugin/MODULE.bazel"
starts "build_deps.sh" "${tmp_root}" "${checkout}/build_deps.sh"
assert_eq "PATH=${expected_path}
argument=[run]
argument=[//:install_tree]
argument=[--action_env=PATH=${expected_path}]
argument=[--repo_env=PATH=${expected_path}]
argument=[--define=torch_backend=cpu]
argument=[--]
argument=[--prefix=${fake_conda}]" "$(cat "${bazelisk_started}")" "what build_deps.sh starts bazelisk with"
assert_eq "${checkout}/external/hugin" "$(cat "${bazelisk_started}.directory")" "where build_deps.sh starts bazelisk"

echo "PASS"
