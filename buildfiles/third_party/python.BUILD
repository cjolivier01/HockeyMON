
load("@rules_cc//cc:defs.bzl", "cc_library")

# The headers of an installed library are system headers: -isystem, as before
# Bazel 9 made a target's `includes` plain -I.
package(features = ["system_include_paths"])

cc_library(
    name = "python",
    hdrs = glob(["include/**/*.h"], allow_empty = True),
    includes = [
      "include",
      "include/python3.12"
    ],
    linkopts = [
      "-Llib",
      "-lpython3",
    ],
    visibility = ["//visibility:public"],
)
