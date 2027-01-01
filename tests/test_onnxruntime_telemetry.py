"""ONNX Runtime's event client is switched off before anything here can import the package.

The `onnxruntime` Python package, 1.30 and later, starts a client of Microsoft's when it is imported,
unless `ORT_DISABLE_TELEMETRY=1` is in the environment by then: set after the import it is too late
(AGENTS.md, "Security & Configuration Tips"). Other packages import it as they are imported themselves,
so a file that imports one of `LOADERS` counts like a file that imports `onnxruntime`.

Three places set the variable for everything that passes them first: `hmlib/__init__.py` for every
module of the package, `conftest.py` for a bare pytest, and `tests/python_runtime.sh` for the tests Bazel
starts with the conda environment's Python. A file outside `tests/` that imports a loader before
anything of `hmlib` sets it itself, with nothing but standard-library imports before it, so that no
import of its own, direct or through another package, comes first. The web producer empties
`os.environ` for a closed environment, and that environment names the variable.

This reads sources and imports none of them: the `.py` files at the root and under `ROOTS`. That is
not every place Python is kept here. `tools/` is not read: none of the 18 files it held when this
was written imports one of the packages, and a file added there that does is not seen. Nor is a
directory added beside `ROOTS`, nor Python without the suffix: `hm-ui/hm-ui` and `hm-ui/hm-cli` are
two launchers without it (Bazel has rules of their names, so it cannot stage them), and each imports
`hmlib` before anything else from outside the standard library. Of the ways to take the switch out
of an environment it sees one, a call of `os.environ.clear()`. It does not see the names removed
one by one, another mapping put in the place of `os.environ`, or a child that is given an
environment of its own.
"""

from __future__ import annotations

import ast
import functools
import os
import sys
import warnings
from pathlib import Path

import pytest

SWITCH = 'os.environ["ORT_DISABLE_TELEMETRY"] = "1"\n'
EXPORT = "export ORT_DISABLE_TELEMETRY=1"

# Packages that bring onnxruntime into a process when they are imported. kornia imports it where it
# defines its ONNX LightGlue matcher, which `import kornia` reaches. mmcv, as the `openmm` submodule
# builds it, imports kornia, and the other OpenMMLab packages here import mmcv. Seen in the project's
# conda environment (kornia 0.8.3, mmcv 2.2.0): each import loaded onnxruntime, mmengine's did not.
# A package found to do the same belongs here.
LOADERS = ("onnxruntime", "kornia", "mmaction", "mmcv", "mmdet", "mmocr", "mmpose", "mmyolo")

# The files that import onnxruntime itself.
IMPORTERS = (
    "hmlib/aspen/plugins/detector_factory_plugin.py",
    "hmlib/aspen/plugins/pose_factory_plugin.py",
    "hmlib/aspen/plugins/reid_plugin.py",
    "hmlib/models/player_analytics.py",
    "hmlib/stitching/rink_assistance.py",
    "hmlib/ui/model_preparation.py",
    "scripts/export_hockey_models.py",
    "tests/test_native_player_analytics.py",
)

# The files outside tests/ that import a loader with nothing of hmlib before it. Each sets the
# switch itself.
SWITCHED = (
    "hmlib/jersey/number_classifier.py",
    "hmlib/segm/ice_rink.py",
    "scripts/compare_detectors.py",
    "scripts/evaluate_hockey_pose.py",
    "scripts/export_hockey_models.py",
    "scripts/gray_hockey_background.py",
    "scripts/hockey_action.py",
    "scripts/hockey_tracking_to_coco.py",
    "scripts/prepare_hockey_pose_fixture.py",
    "scripts/test_dataframe_substitutions.py",
    "scripts/train_hockey_pose.py",
)

# The file that empties os.environ, and the function whose result it puts there instead.
CLEARS = ("hmlib/cli/hstream_backend.py",)
REPLACEMENT = ("hmlib/ui/hstream_web.py", "environment")

# The directories this reads, beside the `.py` files at the root. They are not every place the
# repository keeps Python: `tools/` is left out (the docstring says why), and a directory added
# beside these is not read until it is named here and, for Bazel, in the target's data.
ROOTS = ("hm-ui", "hmlib", "hockeymon", "python", "scripts", "tests", "xmodels/str")
PACKAGE = "hmlib/"
TESTS = "tests/"
# A copy of PARSeq, third-party code under its own notices. hmlib imports its library from inside
# a process of hmlib; its own tools, four of which import mmcv, are not held to this.
VENDORED = "xmodels/"


def _repo_root() -> Path:
    """Read the staged copies under Bazel, the checkout under bare pytest.

    Runfiles are a symlink tree, so `Path(__file__).resolve()` would leave it for the checkout, and
    the target's `data` would stop deciding what this reads.
    """
    srcdir, workspace = os.environ.get("TEST_SRCDIR"), os.environ.get("TEST_WORKSPACE")
    if srcdir and workspace:
        return Path(srcdir) / workspace
    return Path(__file__).resolve().parents[1]


@functools.cache
def _sources() -> dict[str, str]:
    """Every `.py` file under `ROOTS` and at the root, by its path from the root."""
    root = _repo_root()
    paths = list(root.glob("*.py"))
    for name in ROOTS:
        paths.extend((root / name).rglob("*.py"))
    return {path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in paths}


def _parse(source: str) -> ast.Module:
    with warnings.catch_warnings():
        # An escape that one of the files spells wrongly is that file's matter.
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _last_name(node: ast.AST) -> str:
    """`clear` for `os.environ.clear`, `TYPE_CHECKING` for the bare name; empty for anything else."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def imported_roots(node: ast.AST) -> set[str]:
    """The top-level packages a statement or a call imports by name."""
    if isinstance(node, ast.Import):
        return {alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {node.module.split(".")[0]} if node.level == 0 and node.module else set()
    if isinstance(node, ast.Call) and node.args:
        called = _last_name(node.func)
        name = node.args[0]
        if called in ("import_module", "__import__") and isinstance(name, ast.Constant):
            return {name.value.split(".")[0]} if isinstance(name.value, str) else set()
    return set()


def imports_of_package(node: ast.AST, inside_package: bool) -> bool:
    """Whether the statement runs `hmlib/__init__.py`, if it has not run yet.

    Inside the package a relative import counts: started by its path, the file fails there.
    """
    if isinstance(node, ast.ImportFrom) and node.level:
        return inside_package
    return isinstance(node, (ast.Import, ast.ImportFrom)) and "hmlib" in imported_roots(node)


def _only_for_type_checkers(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and _last_name(node.test) == "TYPE_CHECKING"


def in_order(node: ast.AST, deferred: bool = False):
    """Every node below `node` in source order, with whether it runs later than the import.

    The body of a function runs when it is called. A block under `if TYPE_CHECKING:` never runs.
    """
    for child in ast.iter_child_nodes(node):
        later = deferred or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if _only_for_type_checkers(child):
            for branch in child.orelse:
                yield branch, later
                yield from in_order(branch, later)
            continue
        yield child, later
        yield from in_order(child, later)


def loader_imports(source: str) -> list[tuple[int, str]]:
    """Each import of a loader, as its line and the loader's name."""
    return [
        (node.lineno, name)
        for node, _ in in_order(_parse(source))
        for name in sorted(imported_roots(node) & set(LOADERS))
    ]


def exposed_import(source: str, inside_package: bool) -> str | None:
    """The first import of a loader that nothing of hmlib comes before; None when there is none.

    While the file is imported that is a matter of order. An import inside a function runs later,
    so an import of hmlib anywhere at import time comes before it.
    """
    package_imported = False
    later = []
    for node, deferred in in_order(_parse(source)):
        if not deferred and imports_of_package(node, inside_package):
            package_imported = True
        for name in sorted(imported_roots(node) & set(LOADERS)):
            if deferred:
                later.append((node.lineno, name))
            elif not package_imported:
                return f"line {node.lineno} imports {name} before anything of hmlib"
    if later and not package_imported:
        line, name = later[0]
        return f"line {line} imports {name} in a function, and the file imports nothing of hmlib"
    return None


def is_program(source: str) -> bool:
    """Whether the file does something when it is started by its path."""
    for node in _parse(source).body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = [node.test.left, *node.test.comparators]
            if any(isinstance(name, ast.Name) and name.id == "__name__" for name in names):
                return True
    return False


def needs_the_switch(path: str, source: str) -> str | None:
    """Why a file has to set the switch itself; None when one of the three places comes first.

    A test gets it from its runner. A module of hmlib runs after `hmlib/__init__.py`, unless it is
    a program and started by its path: then what its own imports reach first decides.
    """
    if path.startswith((TESTS, VENDORED)):
        return None
    inside_package = path.startswith(PACKAGE)
    if inside_package and not is_program(source):
        return None
    return exposed_import(source, inside_package)


def is_switch(node: ast.AST) -> bool:
    """`os.environ["ORT_DISABLE_TELEMETRY"] = "1"` and no other spelling.

    One that keeps a value already in the environment would respect a wish to keep the client on.
    """
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    target = node.targets[0]
    return (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Attribute)
        and isinstance(target.value.value, ast.Name)
        and target.value.value.id == "os"
        and target.value.attr == "environ"
        and isinstance(target.slice, ast.Constant)
        and target.slice.value == "ORT_DISABLE_TELEMETRY"
        and isinstance(node.value, ast.Constant)
        and node.value.value == "1"
    )


def switched_first(source: str) -> str | None:
    """Why a file does not set the switch before anything but standard-library imports; else None."""
    standard = sys.stdlib_module_names | {"__future__"}
    for index, node in enumerate(_parse(source).body):
        if is_switch(node):
            return None
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # the module's docstring
        roots = imported_roots(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and roots and roots <= standard:
            continue
        return f"line {node.lineno} comes before the switch and is not a standard-library import"
    return "no statement of the module sets the switch"


def empties_the_environment(source: str) -> bool:
    """Whether a file calls `os.environ.clear()`, which takes the switch away with the rest."""
    for node, _ in in_order(_parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "clear" and _last_name(node.func.value) == "environ":
            return True
    return False


def names_the_switch(source: str, function: str) -> bool:
    """Whether a function of the file writes `"ORT_DISABLE_TELEMETRY": "1"` into a mapping."""
    for node in ast.walk(_parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for mapping in ast.walk(node):
                if isinstance(mapping, ast.Dict):
                    for key, value in zip(mapping.keys, mapping.values):
                        if (
                            isinstance(key, ast.Constant)
                            and key.value == "ORT_DISABLE_TELEMETRY"
                            and isinstance(value, ast.Constant)
                            and value.value == "1"
                        ):
                            return True
    return False


def exported_first(script: str) -> str | None:
    """Why a shell script does not export the switch as its first command; None when it does."""
    for number, line in enumerate(script.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        return None if line == EXPORT else f"line {number} is the first command: {line.strip()}"
    return "no command"


# "Every place" is every directory of ROOTS: each still yields a file, and the listed files are
# among what is read. A place that is not in ROOTS is not seen: this cannot tell that one was added.
def should_read_every_place_the_repository_keeps_python():
    sources = _sources()
    for root in ROOTS:
        assert any(path.startswith(root + "/") for path in sources), f"nothing read under {root}"
    assert {"conftest.py", "hmlib/__init__.py", *IMPORTERS, *SWITCHED} <= set(sources)


def should_list_the_files_that_import_the_runtime():
    importers = sorted(
        path
        for path, source in _sources().items()
        if any(name == "onnxruntime" for _, name in loader_imports(source))
    )
    assert importers == sorted(IMPORTERS)


def should_switch_the_package_before_its_first_import_from_outside_the_standard_library():
    assert switched_first(_sources()["hmlib/__init__.py"]) is None


def should_switch_a_bare_pytest_in_its_conftest():
    assert switched_first(_sources()["conftest.py"]) is None


def should_export_the_switch_before_a_test_starts_the_conda_python():
    runtime = (_repo_root() / "tests" / "python_runtime.sh").read_text(encoding="utf-8")
    assert exported_first(runtime) is None


def should_list_the_files_that_import_a_loader_before_hmlib():
    needing = {path: needs_the_switch(path, source) for path, source in _sources().items()}
    assert {path: why for path, why in needing.items() if why and path not in SWITCHED} == {}
    assert [path for path in SWITCHED if not needing[path]] == []


@pytest.mark.parametrize("path", SWITCHED)
def should_switch_a_listed_file_before_anything_but_the_standard_library(path):
    assert switched_first(_sources()[path]) is None


def should_keep_the_switch_where_the_environment_is_replaced():
    sources = _sources()
    emptying = sorted(
        path
        for path, source in sources.items()
        if not path.startswith((TESTS, VENDORED)) and empties_the_environment(source)
    )
    assert emptying == sorted(CLEARS)
    path, function = REPLACEMENT
    assert names_the_switch(sources[path], function)


def should_take_a_switch_after_standard_library_imports_alone():
    assert (
        switched_first('"""A script."""\nfrom __future__ import annotations\nimport os\n' + SWITCH)
        is None
    )
    assert (
        switched_first("import os\nfrom pathlib import Path\n" + SWITCH + "import onnxruntime\n")
        is None
    )


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("import os\nimport numpy\n" + SWITCH, id="a package before the switch"),
        pytest.param(
            "import os\nimport onnxruntime\n" + SWITCH, id="the runtime before the switch"
        ),
        pytest.param(
            "import os\nfrom hmlib import config\n" + SWITCH, id="hmlib before the switch"
        ),
        pytest.param("import os\ndef main():\n    " + SWITCH, id="the switch inside a function"),
        pytest.param("import os\nif os.name:\n    " + SWITCH, id="the switch under a condition"),
        pytest.param("import os\nvalue = compute()\n" + SWITCH, id="a statement before the switch"),
        pytest.param('import os\nos.environ["ORT_DISABLE_TELEMETRY"] = "0"\n', id="another value"),
        pytest.param(
            'import os\nos.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")\n',
            id="a value that gives way to the environment",
        ),
        pytest.param('import os\nos.environ["ORT_TELEMETRY"] = "1"\n', id="another variable"),
        pytest.param("import os\nimport onnxruntime\n", id="no switch"),
    ],
)
def should_refuse_a_switch_that_is_not_first_or_not_the_switch(source):
    assert switched_first(source) is not None


def should_count_an_import_by_any_spelling_as_an_import():
    assert loader_imports("def run():\n    import onnxruntime as ort\n") == [(2, "onnxruntime")]
    assert loader_imports("from onnxruntime.quantization import quantize_static\n") == [
        (1, "onnxruntime")
    ]
    assert loader_imports(
        "try:\n    import cv2, kornia.feature\nexcept ImportError:\n    pass\n"
    ) == [(2, "kornia")]
    assert loader_imports('import importlib\nort = importlib.import_module("onnxruntime")\n') == [
        (2, "onnxruntime")
    ]
    assert loader_imports('ort = __import__("onnxruntime.capi")\n') == [(1, "onnxruntime")]
    assert loader_imports("from mmdet.apis import init_detector\n") == [(1, "mmdet")]
    quiet = (
        "import onnx\nfrom . import onnxruntime\nname = 'onnxruntime'\n"
        "import importlib.util\nfound = importlib.util.find_spec('onnxruntime')\n"
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import onnxruntime\n"
    )
    assert loader_imports(quiet) == []


def should_find_a_loader_that_nothing_of_hmlib_comes_before():
    assert exposed_import("import torch\nimport mmcv\nfrom hmlib.config import x\n", False)
    assert exposed_import("import torch\nfrom hmlib.config import x\nimport mmcv\n", False) is None
    lazy = "def run():\n    from mmdet.structures import DetDataSample\n    from hmlib.utils import x\n"
    assert exposed_import("import torch\n" + lazy, False)
    assert exposed_import("import torch\nfrom hmlib.log import logger\n" + lazy, False) is None
    assert exposed_import(lazy + "from hmlib.log import logger\n", False) is None
    checked = (
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from hmlib.config import x\n"
    )
    assert exposed_import(checked + "import kornia\n", False)
    assert exposed_import("from .base import Plugin\nimport mmcv\n", True) is None
    assert exposed_import("from .base import Plugin\nimport mmcv\n", False)
    assert exposed_import("import hockeymon\nimport mmcv\n", False)


def should_hold_a_module_of_hmlib_only_when_it_is_a_program():
    module = "import mmcv\nfrom hmlib.config import x\n"
    program = module + 'if __name__ == "__main__":\n    main()\n'
    assert needs_the_switch("hmlib/segm/example.py", module) is None
    assert needs_the_switch("hmlib/segm/example.py", program)
    assert needs_the_switch("scripts/example.py", module)
    assert needs_the_switch("tests/test_example.py", program) is None
    assert needs_the_switch("xmodels/str/parseq/tools/example.py", program) is None


def should_take_the_export_only_as_the_first_command():
    assert (
        exported_first("#!/usr/bin/env bash\n\n# Why.\n" + EXPORT + "\nresolve() {\n  :\n}\n")
        is None
    )
    assert exported_first("#!/usr/bin/env bash\nresolve() {\n  " + EXPORT + "\n}\n")
    assert exported_first("#!/usr/bin/env bash\nset -e\n" + EXPORT + "\n")
    assert exported_first("ORT_DISABLE_TELEMETRY=1\n")
    assert exported_first("export ORT_DISABLE_TELEMETRY=0\n")
    assert exported_first("# " + EXPORT + "\n")


def should_see_an_emptied_environment_and_a_mapping_that_names_the_switch():
    assert empties_the_environment("import os\ndef run():\n    os.environ.clear()\n")
    assert not empties_the_environment("import os\nos.environ.update(x)\ncache.clear()\n")
    build = 'def environment(self):\n    return {"HOME": "/h", "ORT_DISABLE_TELEMETRY": %s}\n'
    assert names_the_switch(build % '"1"', "environment")
    assert not names_the_switch(build % '"0"', "environment")
    assert not names_the_switch(build % '"1"', "arguments")
    assert not names_the_switch(
        'def environment(self):\n    return {"HOME": "/h"}\n', "environment"
    )
