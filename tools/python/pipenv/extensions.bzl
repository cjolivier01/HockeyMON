"""Third-party Python libraries from a Pipfile.lock, for MODULE.bazel.

What `pipenv_parse` did in WORKSPACE, in two steps a module can express:

```python
pipenv = use_extension("//tools/python/pipenv:extensions.bzl", "pipenv")
pipenv.lock(
    name = "python_deps_lockfile",
    pipfile = "//:Pipfile",
    pipfile_lock = "//:Pipfile.lock",
    python_interpreter_target = "@python_3_10_2_host//:python",
)
use_repo(pipenv, "python_deps_lockfile", ...)

pip = use_extension("@rules_python//python/extensions:pip.bzl", "pip")
pip.parse(
    hub_name = "python_deps",
    python_version = "3.10.2",
    requirements_lock = "@python_deps_lockfile//:requirements-lock.txt",
)
use_repo(pip, "python_deps")
```

The first creates the repository holding a `requirements-lock.txt` generated from the Pipfile.lock,
and the repositories of pipenv itself, which generating it needs. The second is rules_python's own.
"""

load("//tools/python/pipenv:defs.bzl", "pipenv_lock")
load("//tools/python/pipenv:repositories.bzl", "pipenv_install_internal_dependencies")

def _pipenv_impl(module_ctx):
    pipenv_install_internal_dependencies()  # Ensure pipenv is installed
    for module in module_ctx.modules:
        for lock in module.tags.lock:
            pipenv_lock(
                name = lock.name,
                pipfile = lock.pipfile,
                pipfile_lock = lock.pipfile_lock,
                python_interpreter = lock.python_interpreter,
                python_interpreter_target = lock.python_interpreter_target,
            )

pipenv = module_extension(
    implementation = _pipenv_impl,
    tag_classes = {
        "lock": tag_class(
            attrs = {
                "name": attr.string(mandatory = True),
                "pipfile": attr.label(default = "//:Pipfile"),
                "pipfile_lock": attr.label(default = "//:Pipfile.lock"),
                "python_interpreter": attr.string(),
                "python_interpreter_target": attr.label(),
            },
            doc = "A repository containing a `requirements-lock.txt` generated from a Pipfile.lock.",
        ),
    },
)
