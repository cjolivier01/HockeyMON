"""License notices for a HockeyMON distribution built with rules_python 0.13."""

def wheel_notices():
    # Ship a copy under the wheel's own package so hmlib and hockeymon
    # can be installed and uninstalled independently.
    native.genrule(
        name = "wheel_notices",
        srcs = ["//:LICENSING.md", "//:LICENSE", "//:LICENSES/FairMOT-MIT.txt"],
        outs = ["COPYING.txt"],
        cmd = "cat $(SRCS) > $@",
    )
