# shellcheck shell=sh
# The PATH this checkout starts Bazel with, whatever the caller's is. Sourced, and written for sh,
# by tools/bazel, which Bazelisk runs in place of Bazel, and by .bazel_setup.sh, for bazel/bazel.sh.
#
# .bazelrc gives actions and tests the PATH Bazel is started with. Left as each caller has it, what
# a build finds first is that shell's, and a PATH no earlier build had runs its actions again.
# Every launch therefore gets the same one:
# - the conda environment's bin, when CONDA_PREFIX names one: this project's Python, with what is
#   installed beside it, is that environment's, and `bazel run //hmlib:develop` runs its `python`;
# - the directory Python installs a user's scripts in, ~/.local/bin unless PYTHONUSERBASE names
#   another base;
# - /usr/bin and /bin.
hm_bazel_path() (
  question='import sysconfig; print(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))'
  user_scripts="$(python3 -c "${question}" 2> /dev/null)" || user_scripts=""
  # Without a python3 that answers there is no such directory to add. An empty or relative entry
  # would name the directory each program is started in.
  case "${user_scripts}" in
    /*) ;;
    *) user_scripts="" ;;
  esac
  conda_bin=""
  case "${CONDA_PREFIX:-}" in
    /*) conda_bin="${CONDA_PREFIX}/bin" ;;
  esac
  printf '%s%s/usr/bin:/bin\n' "${conda_bin:+${conda_bin}:}" "${user_scripts:+${user_scripts}:}"
)
