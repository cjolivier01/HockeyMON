"""pybind11 extension modules.

The same rule the pybind11_bazel pin (34206c2) provided: that revision's
build_defs.bzl calls native.cc_binary, which Bazel 9 no longer has, and the
releases that load it from rules_cc build against a rules_python toolchain
rather than the interpreter of PYTHON_BIN_PATH/CONDA_PREFIX that
@local_config_python describes.
"""

load("@rules_cc//cc:defs.bzl", "cc_binary")

PYBIND_COPTS = [
    "-fexceptions",
]

PYBIND_FEATURES = [
    "-use_header_modules",  # Required for pybind11.
    "-parse_headers",
]

PYBIND_DEPS = [
    "@pybind11",
    "@local_config_python//:python_headers",
]

def pybind_extension(
        name,
        copts = [],
        features = [],
        linkopts = [],
        tags = [],
        deps = [],
        **kwargs):
    """Builds a Python extension module using pybind11, as `name + ".so"`.

    Unlike the pin's rule, this one is not tagged "local". Bazel 6 kept a
    target's tags off its compile actions, so the tag did nothing to them;
    Bazel 9 hands it on, and the extension would be compiled outside the
    sandbox. There a compilation sees every file of @opencv_linux, which
    mirrors /usr/include and is a quote include directory of everything that
    depends on it: glibc's own `#include "linux/stat.h"` resolves into that
    repository and is rejected as an undeclared inclusion.
    """
    tags = tags + ["req_dep=%s" % dep for dep in PYBIND_DEPS]

    cc_binary(
        name = name + ".so",
        copts = copts + PYBIND_COPTS + ["-fvisibility=hidden"],
        features = features + PYBIND_FEATURES,
        linkopts = linkopts + select({
            "@pybind11//:osx": [],
            "//conditions:default": ["-Wl,-Bsymbolic"],
        }),
        linkshared = 1,
        tags = tags + ["manual"],
        deps = deps + PYBIND_DEPS,
        **kwargs
    )
