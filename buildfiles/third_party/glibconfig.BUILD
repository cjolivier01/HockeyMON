load("@rules_cc//cc:defs.bzl", "cc_library")

# The headers of an installed library are system headers: -isystem, as before
# Bazel 9 made a target's `includes` plain -I.
package(features = ["system_include_paths"])

cc_library(
    name = "glibconfig",
    hdrs = glob([
        "lib/*/glib-2.0/include/glibconfig.h",
        "lib/glib-2.0/include/glibconfig.h",
        "lib64/glib-2.0/include/glibconfig.h",
    ], allow_empty = True),
    includes = [
        "lib/glib-2.0/include",
        "lib64/glib-2.0/include",
        "lib/x86_64-linux-gnu/glib-2.0/include",
        "lib/aarch64-linux-gnu/glib-2.0/include",
    ],
    visibility = ["//visibility:public"],
)
