"""License notices for a HockeyMON distribution built with rules_python 0.13."""

def wheel_notices(extra_notices = []):
    # Both binary wheels ship Enblend. Only the non-ARM builds ship Multiblend.
    # Each wheel owns its own notice file, so uninstalling either preserves the other.
    native.genrule(
        name = "project_and_dependency_notices",
        srcs = [
            "//:LICENSING.md",
            "//:LICENSE",
            "//:LICENSES/FairMOT-MIT.txt",
            "@enblend-enfuse//:AUTHORS",
            "@enblend-enfuse//:COPYING",
        ] + extra_notices,
        outs = ["COPYING.txt"],
        cmd = "cat $(SRCS) > $@",
    )

    # Keep the upstream legacy encoding separate from the UTF-8 grant.
    native.genrule(
        name = "multiblend_notice",
        srcs = ["@multiblend//:licences.txt"],
        outs = ["Multiblend-LICENSE.txt"],
        cmd = "cp $< $@",
        tags = ["manual"],
    )
    native.filegroup(
        name = "wheel_notices",
        srcs = [":project_and_dependency_notices"] + select({
            ":arm64": [],
            ":aarch64": [],
            "//conditions:default": [":multiblend_notice"],
        }),
    )
