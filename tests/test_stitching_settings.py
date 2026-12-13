from __future__ import annotations

import copy
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from stitching_fixtures import write_generation

from hmlib.stitching import configure_stitching
from hmlib.stitching import settings as settings_module
from hmlib.stitching.projections import (
    apply_projection,
    cap_projection_canvas,
    read_panorama_geometry,
)
from hmlib.stitching.settings import (
    PROJECTIONS,
    maximum_projection_fov,
    projection_parameters,
    read_stitching_settings,
)


def _nona(**values):
    return read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": "nona",
                "run_autooptimizer": True,
                **values,
            }
        }
    )


@pytest.mark.parametrize("key", ["max_output_width", "max_output_dimension"])
@pytest.mark.parametrize("value", [None, 0, 0.0, "0"])
def should_treat_zero_canvas_caps_as_unbounded(key, value):
    config = {"stitching": {key: value}}
    original = copy.deepcopy(config)
    settings = read_stitching_settings(config)
    unbounded = read_stitching_settings({"stitching": {key: None}})
    assert getattr(settings, key) is None
    assert settings == unbounded
    assert settings.manifest() == unbounded.manifest()
    assert config == original


def should_allow_zero_override_to_remove_an_inherited_canvas_cap():
    settings = read_stitching_settings(
        {"stitching": {"max_output_width": 1920, "max_output_dimension": 4096}},
        max_output_width=0,
        max_output_dimension=0,
    )
    assert settings.max_output_width is None
    assert settings.max_output_dimension is None


def should_resolve_camera_and_inherit_rink_without_mutating_config():
    config = {
        "stitching": {
            "mapping_backend": "nona",
            "run_autooptimizer": True,
            "camera_config": "gopro-mission-1",
            "camera_fov": {"vertical_fov": 98},
            "rink_config": "venue",
            "rink_configs": {"venue": {"rotation_degrees": [0, -23, 4]}},
        }
    }
    original = copy.deepcopy(config)
    settings = read_stitching_settings(config)
    assert (settings.horizontal_fov, settings.vertical_fov) == (108, 98)
    assert settings.framing.rotation_degrees == (0, -23, 4)
    assert config == original
    config["stitching"]["projection_framing"] = {"rotation_degrees": [0, 0, 0]}
    assert read_stitching_settings(config).framing.rotation_degrees == (0, 0, 0)
    config["stitching"]["projection_framing"]["rotation_degrees"] = None
    assert read_stitching_settings(config).framing.rotation_degrees == (0, -23, 4)


def should_accept_custom_camera_with_complete_explicit_fov():
    settings = read_stitching_settings(
        {
            "stitching": {
                "camera_config": "custom-camera",
                "camera_fov": {"horizontal_fov": 115, "vertical_fov": 80},
            }
        }
    )
    assert settings.horizontal_fov == 115
    with pytest.raises(ValueError, match="vertical_fov"):
        read_stitching_settings(
            {
                "stitching": {
                    "camera_config": "custom-camera",
                    "camera_fov": {"horizontal_fov": 115},
                }
            }
        )


@pytest.mark.parametrize(
    "values, message",
    [
        ({"mapping_backend": "nona", "run_autooptimizer": False}, "run_autooptimizer"),
        ({"mapping_backend": "opencv-magsac", "projection": "general-panini"}, "only rectilinear"),
        ({"run_autooptimizer": "nope"}, "true or false"),
        ({"camera_fov": {"horizontal_fov": float("nan")}}, "finite"),
        ({"rink_config": "missing-rink"}, "Unknown"),
        ({"projection_framing": {"crop": [0.9, 0.1, 0, 1]}}, "crop"),
        ({"projection_framing": {"auto_crop": True, "crop": [0, 0.5, 0, 1]}}, "mutually exclusive"),
        ({"projection_framing": {"rotation_degrees": [0, 181, 0]}}, "-180 and 180"),
        ({"max_output_dimension": 10.5}, "max_output_dimension"),
        ({"max_output_width": -1}, "max_output_dimension"),
        ({"max_output_dimension": -1}, "max_output_dimension"),
        ({"max_output_width": 65535}, "max_output_dimension"),
        ({"max_output_width": False}, "finite number"),
        ({"max_output_width": True}, "finite number"),
    ],
)
def should_reject_invalid_settings_before_mutating_artifacts(tmp_path, values, message):
    sentinel = tmp_path / "hm_project.pto"
    sentinel.write_text("original")
    with pytest.raises(ValueError, match=message):
        configure_stitching.configure_video_stitching(
            str(tmp_path),
            "missing-left.mp4",
            "missing-right.mp4",
            100,
            game_config={"stitching": values},
            force=True,
        )
    assert sentinel.read_text() == "original"
    assert not (tmp_path / ".stitching.lock").exists()


@pytest.mark.parametrize("projection", PROJECTIONS)
def should_accept_every_hugin_projection_with_auto_fov(projection):
    settings = _nona(projection=projection, projection_framing={"auto_fov": True})
    assert settings.projection == projection


def should_validate_projection_parameters_and_dynamic_fov():
    assert maximum_projection_fov("general-panini", (0, 0, 0)) == pytest.approx(160)
    assert maximum_projection_fov("general-panini", (100, 0, 0)) > 300
    assert maximum_projection_fov("biplane", (45, 0)) == 224
    # The limit is only checked against a fixed FOV, and the baseline ships
    # auto_fov, so name both explicitly rather than leaning on the default.
    with pytest.raises(ValueError, match="projection limit"):
        _nona(
            projection="rectilinear",
            projection_framing={"auto_fov": False, "horizontal_fov": 180},
        )
    with pytest.raises(ValueError, match="increments"):
        projection_parameters("general-panini", [100.001, 0, 0])
    with pytest.raises(ValueError, match="exactly"):
        projection_parameters("biplane", [45, 0.5])


def should_fingerprint_effective_settings_and_preserve_inactive_tuning():
    config = {
        "stitching": {
            "mapping_backend": "opencv-magsac",
            "projection_parameters": {"general-panini": [50, 1, 2]},
        }
    }
    before = copy.deepcopy(config)
    settings = read_stitching_settings(config)
    assert settings.parameters == ()
    assert config == before
    assert settings.manifest() != replace(settings, horizontal_fov=120).manifest()
    assert json.loads(settings.manifest()["calibration_settings"])["camera_config"] == "auto"


def should_invalidate_cache_after_camera_or_framing_change(tmp_path):
    write_generation(tmp_path)
    settings = _nona()
    (tmp_path / ".stitching_artifacts.json").write_text(json.dumps(settings.manifest()))
    args = (tmp_path / "hm_project.pto", tmp_path / "autooptimiser_out.pto")
    assert configure_stitching._stitch_project_is_complete(*args, settings=settings)
    for modified in (
        replace(settings, horizontal_fov=110),
        replace(settings, framing=replace(settings.framing, rotation_degrees=(0, -20, 0))),
        replace(settings, max_output_width=1920),
    ):
        assert not configure_stitching._stitch_project_is_complete(*args, settings=modified)


def _pto(projection=19, fov=180, parameters=' P"100 0 0"', crop=""):
    return f'p f{projection} w1000 h500 v{fov}{parameters}{crop} n"TIFF_m c:LZW r:CROP"\n'


@pytest.mark.parametrize(
    "pto, message",
    [
        (_pto(projection=1), "requested projection"),
        (_pto(fov=170), "clamped"),
        (_pto(parameters=' P"99 0 0"'), "parameters"),
        (_pto(crop=" S-1,1000,0,500"), "crop"),
    ],
)
def should_reject_changed_hugin_output_without_replacing_input(tmp_path, pto, message):
    project = tmp_path / "autooptimiser_out.pto"
    original = _pto(projection=2, parameters="")
    project.write_text(original)

    def run(command):
        Path(command[command.index("-o") + 1]).write_text(pto)

    # A clamped FOV is only detectable against a fixed request, and the fixture
    # PTO reports 180, so pin the framing to match instead of inheriting the
    # baseline's auto_fov.
    settings = _nona(projection_framing={"auto_fov": False, "horizontal_fov": 180})
    with pytest.raises(ValueError, match=message):
        apply_projection(project, settings, run)
    assert project.read_text() == original
    assert list(tmp_path.iterdir()) == [project]


def should_apply_rotation_and_manual_crop_before_mapping(tmp_path):
    project = tmp_path / "autooptimiser_out.pto"
    project.write_text(_pto(projection=2, parameters=""))
    commands = []
    settings = _nona(
        projection_framing={"crop": [0.1, 0.9, 0.2, 0.8], "rotation_degrees": [0, -25, 2]}
    )

    def run(command):
        commands.append(command)
        Path(command[command.index("-o") + 1]).write_text(_pto(crop=" S100,900,100,400"))

    result = apply_projection(project, settings, run)
    assert result.effective_size == (800, 300)
    assert "--rotate=0,-25,2" in commands[0]
    assert "--crop=10,90,20,80%" in commands[0]
    assert "--projection-parameter=100 0 0" in commands[0]


@pytest.mark.parametrize(
    "source_size, source_crop, capped_size, capped_crop",
    [
        ((16446, 8440), (1195, 14904, 3886, 8341), (1920, 984), (140, 1740, 454, 974)),
        ((4000, 2011), (100, 3900, 670, 1900), (1920, 964), (48, 1872, 322, 912)),
    ],
)
def should_preserve_centered_crop_when_capping_canvas(
    tmp_path, source_size, source_crop, capped_size, capped_crop
):
    project = tmp_path / "autooptimiser_out.pto"
    project.write_text(
        _pto(
            fov=183,
            crop=" S" + ",".join(map(str, source_crop)),
        ).replace("w1000 h500", f"w{source_size[0]} h{source_size[1]}")
    )

    def run(command):
        assert f"--canvas={capped_size[0]}x{capped_size[1]}" in command
        Path(command[command.index("-o") + 1]).write_text(
            _pto(fov=183, crop=" S" + ",".join(map(str, capped_crop))).replace(
                "w1000 h500", f"w{capped_size[0]} h{capped_size[1]}"
            )
        )

    result = cap_projection_canvas(project, _nona(max_output_width=1920), run)
    assert result.crop == capped_crop


def should_level_between_projection_and_one_final_nona_enblend_pass(tmp_path, monkeypatch):
    images = [tmp_path / "left.png", tmp_path / "right.png"]
    for image in images:
        assert cv2.imwrite(str(image), np.zeros((3, 4, 3), np.uint8))
    project = tmp_path / "hm_project.pto"
    project.write_text('p f2 w4 h3 v180\ni w4 h3 f0 v90 n"left.png"\ni w4 h3 f0 v90 n"right.png"\n')
    settings = _nona(projection="equirectangular")
    events = []

    def optimize(command, _project):
        events.append("optimizer")
        shutil.copyfile(project, command[command.index("-o") + 1])

    def frame(path, selected, *_args):
        events.append("projection")
        if events.count("projection") == 1:
            Path(path).write_text("initially framed")
        else:
            assert Path(path).read_text().startswith("p f2 w4 h3")

    def cap(*_args, **_kwargs):
        events.append("cap")

    def select(aligned, framed, source_images, current):
        events.append("leveling")
        assert aligned.read_text().startswith("p f2 w4 h3")
        assert framed.read_text() == "initially framed"
        assert source_images == [str(path.resolve()) for path in images]
        return replace(
            current,
            framing=replace(current.framing, rotation_degrees=(0, -23, 2)),
        )

    def run(command):
        tool = Path(command[0]).name
        if tool == "nona":
            events.append("nona")
            for index in range(2):
                (tmp_path / f"mapping_{index:04}.tif").write_bytes(b"mapping")
        elif tool == "enblend":
            events.append("enblend")
            assert cv2.imwrite(str(tmp_path / "seam_file.png"), np.array([[0, 255]], np.uint8))
        else:
            raise AssertionError(command)
        return ""

    monkeypatch.setattr(configure_stitching, "_optimize_hugin_geometry", optimize)
    monkeypatch.setattr(
        configure_stitching, "_set_hugin_optimization_variables", lambda *args: None
    )
    monkeypatch.setattr(configure_stitching, "write_control_points", lambda *args: None)
    monkeypatch.setattr(configure_stitching, "apply_projection_framing", frame)
    monkeypatch.setattr(configure_stitching, "cap_projection_canvas", cap)
    monkeypatch.setattr(configure_stitching, "_run_stitching_command", run)
    monkeypatch.setattr(configure_stitching, "get_enblend_bin", lambda: "enblend")
    monkeypatch.setattr(
        configure_stitching, "get_pixel_value_percentages", lambda _path: {0: 50, 255: 50}
    )
    assert configure_stitching._build_stitching_project_in_place(
        str(project),
        [str(path) for path in images],
        20,
        skip_if_exists=False,
        settings=settings,
        control_points={},
        calibration_leveling=select,
    )
    assert events == [
        "optimizer",
        "projection",
        "leveling",
        "projection",
        "cap",
        "nona",
        "enblend",
    ]


@pytest.mark.skipif(
    not shutil.which("pano_modify") or not shutil.which("pto_gen"),
    reason="Hugin binaries unavailable",
)
def should_apply_projection_and_canvas_cap_with_real_hugin(tmp_path):
    images = [tmp_path / "left.png", tmp_path / "right.png"]
    for image in images:
        assert cv2.imwrite(str(image), np.zeros((240, 320, 3), dtype=np.uint8))
    project = tmp_path / "autooptimiser_out.pto"
    subprocess.run(
        ["pto_gen", "-p", "0", "-f", "108", "-o", str(project), *map(str, images)],
        check=True,
        capture_output=True,
    )
    settings = _nona(
        max_output_width=200,
        projection_framing={
            "auto_fov": True,
            "rotation_degrees": [0, -25, 0],
            "crop": [0.1, 0.9, 0.1, 0.9],
        },
    )
    result = apply_projection(
        project, settings, lambda command: subprocess.run(command, check=True, capture_output=True)
    )
    assert result.width <= 200
    assert result.projection == 19
    assert result.parameters == (100, 0, 0)
    assert read_panorama_geometry(project) == result


def should_forward_effective_config_to_calibration_worker(monkeypatch, tmp_path):
    config = {
        "stitching": {
            "control_point_matcher": "loftr",
            "camera_config": "gopro-hero-11",
            "max_output_width": 1920,
        }
    }
    captured = {}

    def worker(**kwargs):
        captured.update(kwargs)
        return "pto", 0, 0

    monkeypatch.setattr(configure_stitching, "_configure_video_stitching_locked", worker)
    assert configure_stitching.configure_video_stitching(
        str(tmp_path), "left", "right", 1500, game_config=config
    ) == ("pto", 0, 0)
    assert captured["settings"].control_point_matcher == "loftr"
    assert captured["settings"].horizontal_fov == 108
    assert captured["settings"].max_output_width == 1920


@pytest.mark.parametrize(
    "values",
    [
        {"rink_config": "vallco"},
        {"projection_framing": {"rotation_degrees": [0, -20, 0]}},
        {"projection_framing": {"crop": [0.1, 0.9, 0, 1]}},
        {"projection_framing": {"auto_crop": True}},
        # The baseline ships auto_fov, so turning it off is the real ask; a FOV
        # only counts as one once it is going to be read.
        {"projection_framing": {"auto_fov": False}},
        {"projection_framing": {"auto_fov": False, "horizontal_fov": 150}},
        {"projection_framing": {"auto_canvas": False}},
    ],
)
def should_require_nona_for_framing_that_asks_for_something(values):
    with pytest.raises(ValueError, match="requires mapping_backend=nona"):
        read_stitching_settings({"stitching": {"mapping_backend": "opencv-magsac", **values}})


@pytest.mark.parametrize("backend", ["opencv-magsac", "opencv-affine-ransac"])
def should_accept_baseline_framing_on_opencv_backends(backend):
    """A stock game must reach the OpenCV backends.

    `get_config` merges baseline.yaml into every real config, so the framing an
    operator never touched still arrives populated. Resolving the default from
    a literal rather than the baseline silently made that stock framing look
    operator-chosen and rejected every OpenCV run.
    """
    baseline = yaml.safe_load(
        (
            Path(settings_module.__file__).resolve().parents[1] / "config" / "baseline.yaml"
        ).read_text()
    )
    stitching = dict(baseline["stitching"])
    stitching.update(
        {"mapping_backend": backend, "projection": "rectilinear", "run_autooptimizer": False}
    )
    merged = read_stitching_settings({"stitching": stitching})
    assert merged.mapping_backend == backend

    # A config that never saw the baseline must resolve the same framing, or the
    # two paths disagree on calibration provenance for one game.
    bare = read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": backend,
                "projection": "rectilinear",
                "run_autooptimizer": False,
            }
        }
    )
    assert bare.framing == merged.framing
    assert (merged.framing.auto_fov, merged.framing.horizontal_fov) == (
        baseline["stitching"]["projection_framing"]["auto_fov"],
        baseline["stitching"]["projection_framing"]["horizontal_fov"],
    )


@pytest.mark.parametrize("renderer", ["native", "hugin", "something-else", None])
def should_carry_the_native_canvas_renderer_without_interpreting_it(renderer):
    """`stitching.canvas_renderer` belongs to native HStream's calibration.

    The shared baseline names who renders a native calibration's maps, seam and
    panorama. Python keeps the key and reads nothing from it: its own
    calibration runs the Hugin tools as before, and the choice is no
    calibration provenance, so no value of it changes the resolved settings or
    their manifest. Validating the value is HStream's.
    """
    baseline = yaml.safe_load(
        (
            Path(settings_module.__file__).resolve().parents[1] / "config" / "baseline.yaml"
        ).read_text()
    )
    assert baseline["stitching"]["canvas_renderer"] == "native"
    shipped = read_stitching_settings({"stitching": baseline["stitching"]})
    chosen = read_stitching_settings(
        {"stitching": {**baseline["stitching"], "canvas_renderer": renderer}}
    )
    assert chosen == shipped
    assert chosen.manifest() == shipped.manifest()
    assert "canvas_renderer" not in json.dumps(chosen.manifest())


def _bundle_baseline(tmp_path, monkeypatch, remove=(), **framing):
    """Point settings.py at a copy of the baseline with framing overridden.

    ``remove`` deletes keys outright; passing ``None`` through ``framing``
    instead writes an explicit YAML ``null``, which is how baseline.yaml spells
    "unset" and is a different thing to resolve.
    """
    source = Path(settings_module.__file__).resolve().parents[1] / "config" / "baseline.yaml"
    document = yaml.safe_load(source.read_text())
    block = document["stitching"]["projection_framing"]
    for key in remove:
        del block[key]
    block.update(framing)
    bundled = tmp_path / "hmlib" / "config" / "baseline.yaml"
    bundled.parent.mkdir(parents=True)
    bundled.write_text(yaml.safe_dump(document))
    monkeypatch.setattr(
        settings_module, "__file__", str(tmp_path / "hmlib" / "stitching" / "settings.py")
    )


@pytest.mark.parametrize(
    "key, value", [("rotation_degrees", [0, -5, 0]), ("crop", [0.1, 0.9, 0, 1])]
)
def should_reject_a_baseline_that_claims_rotation_or_crop(tmp_path, monkeypatch, key, value):
    """Rotation and crop belong to the rink profile or the operator.

    If the baseline named one, `get_config` would deep-merge it into the game
    config, where it is indistinguishable from an operator's value and beats the
    rink -- while a config that never saw the baseline would still take the
    rink. One game would resolve two ways, which is the split this module is
    supposed to have closed. Fail at the sync instead.
    """
    _bundle_baseline(tmp_path, monkeypatch, **{key: value})
    with pytest.raises(ValueError, match=f"must not name {key}"):
        read_stitching_settings({"stitching": {"mapping_backend": "nona"}})


@pytest.mark.parametrize("key", ["rotation_degrees", "crop"])
def should_allow_a_baseline_to_spell_rotation_or_crop_null(tmp_path, monkeypatch, key):
    """`null` is how both repositories spell "inherit", so it is not a claim.

    HStream's own parser reads a null framing entry as inherited, and
    `baseline.yaml` uses `null` for "unset" throughout. It cannot split the two
    config paths the way a real value would, because `_defaulted` passes it
    through to the same fallback either way -- so refusing it would brick every
    entry point over a legal upstream spelling.
    """
    _bundle_baseline(tmp_path, monkeypatch, **{key: None})
    game = {"mapping_backend": "nona", "rink_config": "vallco"}
    bare = read_stitching_settings({"stitching": dict(game)})
    assert bare.framing.rotation_degrees == (0.0, -23.8, 4.3)
    assert bare.framing.crop == (0.0, 1.0, 0.0, 1.0)


def should_take_the_rink_rotation_when_the_game_selects_one():
    """The rink profile supplies the rotation the baseline is forbidden to."""
    settings = read_stitching_settings(
        {"stitching": {"mapping_backend": "nona", "rink_config": "vallco"}}
    )
    assert settings.framing.rotation_degrees == (0.0, -23.8, 4.3)
    # And an explicit zero still cancels it.
    cancelled = read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": "nona",
                "rink_config": "vallco",
                "projection_framing": {"rotation_degrees": [0, 0, 0]},
            }
        }
    )
    assert cancelled.framing.rotation_degrees == (0.0, 0.0, 0.0)


def should_blame_the_baseline_for_its_own_unknown_framing_key(tmp_path, monkeypatch):
    """A key HStream adds must be reported against the baseline, on both paths.

    `get_config` deep-merges the baseline, so the new key is also in the game
    config. Checking the game layer first would report a sync error as an
    operator typo, on the path the application actually runs.
    """
    _bundle_baseline(tmp_path, monkeypatch, auto_rotate=True)
    merged = {"projection_framing": {"auto_rotate": True, "auto_fov": True}}
    with pytest.raises(ValueError, match=r"baseline\.yaml.*unsupported key: auto_rotate"):
        read_stitching_settings({"stitching": merged})


def should_reject_a_baseline_framing_key_it_does_not_understand(tmp_path, monkeypatch):
    """HStream owns this vocabulary, so an unknown key means the sync drifted."""
    _bundle_baseline(tmp_path, monkeypatch, auto_rotate=True)
    with pytest.raises(ValueError, match="unsupported key: auto_rotate"):
        read_stitching_settings({"stitching": {}})


def should_keep_reaching_opencv_when_the_baseline_moves_an_inert_fov(tmp_path, monkeypatch):
    """Moving horizontal_fov under auto_fov must not strand the OpenCV backends.

    This is the original failure from the other side: the baseline names a
    value, the game config asks for nothing, and an OpenCV run still has to
    start. A fixed FOV is only a request once auto_fov is off.
    """
    _bundle_baseline(tmp_path, monkeypatch, auto_fov=True, horizontal_fov=171.5)
    settings = read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": "opencv-magsac",
                "projection": "rectilinear",
                "run_autooptimizer": False,
            }
        }
    )
    assert settings.framing.horizontal_fov == 171.5


def should_accept_an_unread_fov_that_differs_from_the_baseline():
    """Only a FOV that is going to be read counts as a request.

    While auto_fov holds, horizontal_fov is read by no backend, NONA included,
    so differing from the baseline is not something the OpenCV path can drop.
    Rejecting on bare inequality would refuse a config that renders identically.
    """
    settings = read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": "opencv-magsac",
                "projection": "rectilinear",
                "run_autooptimizer": False,
                "projection_framing": {"auto_fov": True, "horizontal_fov": 150},
            }
        }
    )
    assert settings.framing.horizontal_fov == 150
    assert settings.framing.auto_fov is True


@pytest.mark.parametrize("spelling", ["absent", "null"])
def should_reject_a_baseline_that_stops_naming_framing(tmp_path, monkeypatch, spelling):
    """Losing a key during a sync must fail loudly, not revert to a literal.

    `null` matters as much as a deleted key: baseline.yaml spells "unset" that
    way throughout, and it resolves back to the same stale literal.
    """
    if spelling == "absent":
        _bundle_baseline(tmp_path, monkeypatch, remove=("auto_fov",))
    else:
        _bundle_baseline(tmp_path, monkeypatch, auto_fov=None)
    with pytest.raises(ValueError, match="is missing auto_fov"):
        read_stitching_settings({"stitching": {}})


def should_allow_explicit_zero_rotation_to_disable_native_rink_default():
    settings = read_stitching_settings(
        {
            "stitching": {
                "mapping_backend": "opencv-magsac",
                "rink_config": "vallco",
                "projection_framing": {"rotation_degrees": [0, 0, 0]},
            }
        }
    )
    assert settings.mapping_backend == "opencv-magsac"


@pytest.mark.skipif(
    not shutil.which("pano_modify") or not shutil.which("pto_gen"),
    reason="Hugin binaries unavailable",
)
@pytest.mark.parametrize("auto_canvas", [False, True])
def should_preserve_relative_scale_after_real_hugin_projection(tmp_path, auto_canvas):
    images = [tmp_path / "left.png", tmp_path / "right.png"]
    for image in images:
        assert cv2.imwrite(str(image), np.zeros((240, 320, 3), dtype=np.uint8))
    original = tmp_path / "original.pto"
    subprocess.run(
        ["pto_gen", "-p", "0", "-f", "108", "-o", str(original), *map(str, images)],
        check=True,
        capture_output=True,
    )
    settings = _nona(projection_framing={"auto_canvas": auto_canvas, "crop": [0.1, 0.9, 0.2, 0.8]})
    sizes = {}
    for scale in (1.0, 0.5, 2.0):
        project = tmp_path / f"scaled-{scale}.pto"
        project.write_bytes(original.read_bytes())
        sizes[scale] = apply_projection(
            project,
            settings,
            lambda cmd: subprocess.run(cmd, check=True, capture_output=True),
            scale=scale,
        )
    for scale in (0.5, 2.0):
        actual, baseline = sizes[scale], sizes[1.0]
        assert actual.width == max(2, int(baseline.width * scale) // 2 * 2)
        assert actual.height == max(2, int(baseline.height * scale) // 2 * 2)
        assert actual.horizontal_fov == baseline.horizontal_fov
        assert actual.projection == baseline.projection
        for index, edge in enumerate(actual.crop):
            ratio = actual.width / baseline.width if index < 2 else actual.height / baseline.height
            assert abs(edge - baseline.crop[index] * ratio) <= 1.01
    capped = tmp_path / "capped.pto"
    capped.write_bytes(original.read_bytes())
    constrained = _nona(
        max_output_width=sizes[1.0].width, projection_framing={"auto_canvas": auto_canvas}
    )
    result = apply_projection(
        capped,
        constrained,
        lambda cmd: subprocess.run(cmd, check=True, capture_output=True),
        scale=2,
    )
    assert result.width <= sizes[1.0].width


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), True])
def should_reject_invalid_scale_before_hugin_mutation(tmp_path, scale):
    project = tmp_path / "original.pto"
    project.write_text(_pto())
    before = project.read_bytes()
    calls = []
    with pytest.raises(ValueError, match="scale"):
        apply_projection(project, _nona(), lambda cmd: calls.append(cmd), scale=scale)
    assert not calls
    assert project.read_bytes() == before
