
def _environment_impl(repository_ctx):
    variables = repository_ctx.attr.variables

    vars_file = ""
    missing_required = []

    for key, default in variables.items():
        # getenv also makes the repository depend on the variable, which the
        # per-instance `environ` list did when this was a WORKSPACE macro.
        host_value = repository_ctx.getenv(key)
        value = default if host_value == None else host_value
        if not value and host_value == None:
            missing_required.append(key)
            continue
        vars_file += "{key}={value}\n".format(key=key, value=repr(value))

    if missing_required:
        fail("The following required environment variables are not set:\n  - {}".format("\n  - ".join(missing_required)))

    repository_ctx.file("vars.bzl", vars_file)
    repository_ctx.file("BUILD.bazel", """
filegroup(
    name="vars",
    srcs=["vars.bzl"],
    visibility=["//visibility:public"],
)
""")


# A repository of host environment variables, each with a default:
# `environment(name = "secrets", variables = {"NAME": "default"})` in MODULE.bazel.
environment = repository_rule(
    implementation=_environment_impl,
    attrs={
        "variables": attr.string_dict(mandatory=True),
    },
)
