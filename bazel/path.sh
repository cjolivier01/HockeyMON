# shellcheck shell=sh
# The PATH this checkout starts Bazel with. Sourced, and written for sh, by tools/bazel, which
# Bazelisk runs in place of Bazel, and by .bazel_setup.sh, for bazel/bazel.sh.
#
# .bazelrc gives actions and tests the PATH Bazel is started with. Left as each caller has it, what
# a build finds first is that shell's, and a PATH no earlier build had runs its actions again. So
# Bazel gets these entries and nothing else of the caller's PATH:
# - the conda environment's bin, when CONDA_PREFIX names one: this project's Python, with what is
#   installed beside it, is that environment's, and `bazel run //hmlib:develop` runs its `python`;
# - the directory Python installs a user's scripts in, ~/.local/bin unless PYTHONUSERBASE names
#   another base. The system's python3 is asked and not the caller's, and in isolated mode (-I):
#   it then takes no module from the directory the launch starts in or from PYTHONPATH, and reads
#   no PYTHONHOME. Through either of the first two, hmlib/team/types.py stood in for the standard
#   module: from that directory on a stock Python 3.12, and on any with the `.` that ~/.profile
#   here puts on PYTHONPATH. So the caller's PATH, its PYTHON* variables other than
#   PYTHONUSERBASE and the directory it is in have no say in the answer;
# - /usr/bin and /bin.
hm_bazel_path() (
  line_break='
'
  question='import sysconfig; print(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))'
  user_scripts="$(/usr/bin/python3 -I -c "${question}" 2> /dev/null)" || user_scripts=""
  # Without an answer there is no such directory to add. An empty or relative entry would name the
  # directory each program is started in, and a colon or a line break would make an answer more
  # than one entry. The same holds for CONDA_PREFIX.
  case "${user_scripts}" in
    *:* | *"${line_break}"*) user_scripts="" ;;
    /*) ;;
    *) user_scripts="" ;;
  esac
  conda_bin=""
  case "${CONDA_PREFIX:-}" in
    *:* | *"${line_break}"*) ;;
    /*) conda_bin="${CONDA_PREFIX%/}/bin" ;;
  esac
  printf '%s%s/usr/bin:/bin\n' "${conda_bin:+${conda_bin}:}" "${user_scripts:+${user_scripts}:}"
)
