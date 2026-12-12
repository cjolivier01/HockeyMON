"""Where an external repository is, from the directory actions run in."""

def repo_root(repository):
    """The execution-root-relative directory of a repository of this workspace.

    A module's repositories are not at `external/<name>`: the directory carries
    the repository's canonical name, which depends on the rule that made it.

    Args:
      repository: the repository as build files name it, for example "@libtorch".

    Returns:
      Its directory, for example "external/+conda_repository+libtorch".
    """
    return Label(repository + "//:BUILD.bazel").workspace_root
