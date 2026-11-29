"""License notices for a HockeyMON distribution built with rules_python 0.13."""

def wheel_notices(extra_notices = []):
    # Both binary wheels ship Enblend. Only the non-ARM builds ship Multiblend.
    # Each wheel owns its own notice file, so uninstalling either preserves the other.
    native.genrule(
        name = "wheel_notices",
        srcs = [
            "//:LICENSING.md",
            "//:LICENSE",
            "//:LICENSES/FairMOT-MIT.txt",
            "@enblend-enfuse//:AUTHORS",
            "@enblend-enfuse//:COPYING",
        ] + extra_notices + select({
            ":arm64": [],
            ":aarch64": [],
            "//conditions:default": ["@multiblend//:licences.txt"],
        }),
        outs = ["COPYING.txt"],
        cmd = "cat $(SRCS) > $@",
    )
