import argparse

import pytest


def should_show_scaled_imply_show_image_and_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--show-scaled", "0.5"])

    # Mimic hmtrack ordering: apply arg->config overrides before hm_opts.init.
    game_config = {"video_out": {"show_image": False, "show_scaled": None}}
    hm_opts.apply_arg_config_overrides(game_config, args, parser=parser)
    args.game_config = game_config
    args = hm_opts.init(args, parser)

    assert args.show_image is True
    assert args.game_config["video_out"]["show_image"] is True


def should_camera_ui_imply_show_image_and_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--camera-ui=1"])
    args.game_config = {"video_out": {"show_image": False}}

    args = hm_opts.init(args, parser)

    assert args.camera_ui_backend == "rust"
    assert args.show_image is True
    assert args.game_config["video_out"]["show_image"] is True


def should_accept_deprecated_rust_camera_ui_backend_option() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--camera-ui-backend=rust"])

    assert args.camera_ui_backend == "rust"


def should_reject_removed_opencv_camera_ui_backend_option() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(["--camera-ui-backend=opencv"])


def should_map_stitch_frame_time_arg_into_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--stitch-frame-time", "00:00:07"])

    game_config = {"stitching": {"stitch_frame_time": "00:00:00"}}
    hm_opts.apply_arg_config_overrides(game_config, args, parser=parser)

    assert game_config["stitching"]["stitch_frame_time"] == "00:00:07"


def should_map_aspen_cuda_graph_arg_into_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--aspen-cuda-graph"])

    game_config = {"aspen": {"pipeline": {"cuda_graph": False}}}
    hm_opts.apply_arg_config_overrides(game_config, args, parser=parser)

    assert game_config["aspen"]["pipeline"]["cuda_graph"] is True


def should_map_no_aspen_cuda_graph_arg_into_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--no-aspen-cuda-graph"])

    game_config = {"aspen": {"pipeline": {"cuda_graph": True}}}
    hm_opts.apply_arg_config_overrides(game_config, args, parser=parser)

    assert game_config["aspen"]["pipeline"]["cuda_graph"] is False


def should_read_stitch_frame_time_from_loaded_config_when_cli_missing() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args([])
    args.game_config = {"stitching": {"stitch_frame_time": "00:00:42"}}

    args = hm_opts.init(args, parser)

    assert args.stitch_frame_time == "00:00:42"


def should_not_read_private_stitch_frame_time_when_ignore_private_config(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(["--game-id", "test-game", "--ignore-private-config", "1"])
    args.game_config = {}

    monkeypatch.setattr(
        hm_opts_module,
        "get_game_config_private",
        lambda game_id: {"stitching": {"stitch_frame_time": "00:00:33"}},
    )

    args = hm_opts.init(args, parser)

    assert args.stitch_frame_time is None


def should_not_apply_parser_defaults_as_config_overrides() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args([])

    game_config = {"stitching": {"blend_mode": "multiblend"}}
    hm_opts.apply_arg_config_overrides(game_config, args, parser=parser)

    assert game_config["stitching"]["blend_mode"] == "multiblend"


def should_default_yaml_backed_args_to_none_and_show_baseline_help() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    help_text = parser.format_help()

    assert parser.get_default("blend_mode") is None
    assert parser.get_default("camera_window") is None
    assert parser.get_default("show_image") is None
    assert "stitching.blend_mode=laplacian" in help_text
    assert "rink.camera.camera_window=8" in help_text
    assert "video_out.show_image=false" in help_text


def should_backfill_yaml_backed_args_from_effective_config() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args([])

    args = hm_opts.init(args, parser)

    assert args.blend_mode == "laplacian"
    assert args.camera_window == 8
    assert args.show_image is False
    assert args.python_blender is False


def should_apply_map_driven_camera_arg_overrides_in_init() -> None:
    from hmlib.hm_opts import hm_opts

    argv = ["--camera-window", "12", "--cancel-stop-on-opposite-dir", "0"]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.explicit_arg_names = hm_opts.collect_explicit_arg_names(parser, argv)
    args.game_config = {
        "rink": {
            "camera": {
                "camera_window": 8,
                "cancel_stop_on_opposite_dir": True,
            }
        }
    }

    args = hm_opts.init(args, parser)

    assert args.camera_window == 12
    assert args.game_config["rink"]["camera"]["camera_window"] == 12
    assert args.game_config["rink"]["camera"]["cancel_stop_on_opposite_dir"] is False


def should_backfill_late_added_yaml_backed_args_in_init() -> None:
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    parser.add_argument(
        "--cam-ignore-largest",
        dest="cam_ignore_largest",
        default=False,
        action="store_true",
        help="late-added yaml-backed flag",
    )
    args = parser.parse_args([])
    args.explicit_arg_names = set()
    args.game_config = {"rink": {"tracking": {"cam_ignore_largest": True}}}

    args = hm_opts.init(args, parser)

    assert parser.get_default("cam_ignore_largest") is None
    assert args.cam_ignore_largest is True


def should_persist_explicit_yaml_backed_cli_args_to_private_config(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    argv = [
        "--persist",
        "--game-id",
        "test-game",
        "--output",
        "cli-output.mp4",
        "--show-scaled",
        "0.5",
        "--camera-window",
        "12",
    ]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.explicit_arg_names = hm_opts.collect_explicit_arg_names(parser, argv)

    args.game_config = {
        "video_out": {
            "output_video_path": "yaml-output.mp4",
            "show_image": False,
            "show_scaled": None,
        },
        "rink": {"camera": {"camera_window": 8}},
    }

    hm_opts.apply_arg_config_overrides(
        args.game_config,
        args,
        parser=parser,
        explicit_arg_names=args.explicit_arg_names,
    )
    args = hm_opts.init(args, parser)

    saved = {}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: saved.update(data),
    )

    changed = hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=args.game_config,
        explicit_arg_names=args.explicit_arg_names,
        verbose=False,
    )

    assert changed is True
    assert saved["video_out"]["output_video_path"] == "cli-output.mp4"
    assert saved["video_out"]["show_scaled"] == 0.5
    assert saved["video_out"]["show_image"] is True
    assert saved["rink"]["camera"]["camera_window"] == 12


def should_not_persist_backfilled_yaml_values_when_explicit_args_are_derived(monkeypatch) -> None:
    import sys

    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    monkeypatch.setattr(sys, "argv", ["hmtrack.py", "--persist", "--game-id", "test-game"])
    args = parser.parse_args(["--persist", "--game-id", "test-game"])
    args.game_config = {"video_out": {"show_image": False}}

    args = hm_opts.init(args, parser)

    saved = {}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: saved.update(data),
    )

    changed = hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=args.game_config,
        verbose=False,
    )

    assert args.show_image is False
    assert changed is False
    assert saved == {}


def should_not_persist_private_config_without_persist_flag(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    argv = [
        "--game-id",
        "test-game",
        "--output",
        "cli-output.mp4",
    ]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.explicit_arg_names = hm_opts.collect_explicit_arg_names(parser, argv)
    args.game_config = {"video_out": {"output_video_path": "yaml-output.mp4"}}

    hm_opts.apply_arg_config_overrides(
        args.game_config,
        args,
        parser=parser,
        explicit_arg_names=args.explicit_arg_names,
    )
    args = hm_opts.init(args, parser)

    calls = {"count": 0}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: calls.__setitem__("count", calls["count"] + 1),
    )

    changed = hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=args.game_config,
        explicit_arg_names=args.explicit_arg_names,
        verbose=False,
    )

    assert changed is False
    assert calls["count"] == 0


def should_persist_config_override_to_private_config(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    argv = [
        "--persist",
        "--game-id",
        "test-game",
        "--config-override",
        "stitching.max_blend_levels=7",
    ]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.explicit_arg_names = hm_opts.collect_explicit_arg_names(parser, argv)
    args.game_config = {"stitching": {"max_blend_levels": 4}}

    args = hm_opts.init(args, parser)

    saved = {}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: saved.update(data),
    )

    changed = hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=args.game_config,
        explicit_arg_names=args.explicit_arg_names,
        verbose=False,
    )

    assert changed is True
    assert saved["stitching"]["max_blend_levels"] == 7


@pytest.mark.parametrize(
    "argv",
    [
        ["--blend-mode", "alpha", "--python-blender", "1"],
        ["--config-override", "stitching.blend_mode=alpha", "--python-blender", "1"],
        [
            "--blend-mode",
            "alpha",
            "--python-blender",
            "1",
            "--config-override",
            "aspen.plugins.stitching.params.python_blender=false",
        ],
    ],
)
def should_reject_an_unrenderable_blend_before_persisting(monkeypatch, argv) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    command = ["--persist", "--game-id", "test-game", *argv]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(command)
    explicit = hm_opts.collect_explicit_arg_names(parser, command)
    config = {
        "stitching": {"blend_mode": "laplacian", "python_blender": False},
        "aspen": {
            "plugins": {
                "stitching": {
                    "params": {
                        "blend_mode": "GLOBAL.stitching.blend_mode",
                        "python_blender": "GLOBAL.stitching.python_blender",
                    }
                }
            }
        },
    }
    writes = []
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda *args, **kwargs: writes.append((args, kwargs)),
    )

    with pytest.raises(ValueError, match="cannot be rendered by the Python blender"):
        hm_opts.persist_private_config_overrides(
            args,
            parser=parser,
            config=config,
            explicit_arg_names=explicit,
        )

    assert writes == []


def should_accept_an_explicit_null_aspen_mode_when_both_blends_can_render(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    command = [
        "--persist",
        "--game-id",
        "test-game",
        "--blend-mode",
        "alpha",
        "--config-override",
        "aspen.plugins.stitching.params.python_blender=true",
    ]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(command)
    config = {
        "stitching": {"blend_mode": "laplacian", "python_blender": False},
        "aspen": {
            "plugins": {
                "stitching": {
                    "params": {
                        "blend_mode": None,
                        "python_blender": "GLOBAL.stitching.python_blender",
                    }
                }
            }
        },
    }
    saved = {}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: saved.update(data),
    )

    assert hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=config,
        explicit_arg_names=hm_opts.collect_explicit_arg_names(parser, command),
    )
    assert saved["stitching"]["blend_mode"] == "alpha"
    assert saved["aspen"]["plugins"]["stitching"]["params"]["python_blender"] is True


def should_skip_dormant_aspen_blend_validation_when_persisting(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    command = ["--persist", "--game-id", "test-game", "--blend-mode", "alpha"]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(command)
    config = {
        "stitching": {"blend_mode": "laplacian", "python_blender": False},
        "aspen": {
            "plugins": {
                "stitching": {
                    "enabled": False,
                    "params": {"blend_mode": "multiblend", "python_blender": False},
                }
            }
        },
    }
    saved = {}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: saved.update(data),
    )

    assert hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=config,
        explicit_arg_names=hm_opts.collect_explicit_arg_names(parser, command),
    )
    assert saved["stitching"]["blend_mode"] == "alpha"


def should_not_write_private_config_when_ignored(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    argv = [
        "--persist",
        "--game-id",
        "test-game",
        "--ignore-private-config",
        "1",
        "--blend-mode",
        "gpu-hard-seam",
    ]
    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.explicit_arg_names = hm_opts.collect_explicit_arg_names(parser, argv)
    args.game_config = {"stitching": {"blend_mode": "laplacian"}}

    args = hm_opts.init(args, parser)

    calls = {"count": 0}
    monkeypatch.setattr(hm_opts_module, "get_game_config_private", lambda game_id: {})
    monkeypatch.setattr(
        hm_opts_module,
        "save_private_config",
        lambda game_id, data, verbose=True: calls.__setitem__("count", calls["count"] + 1),
    )

    changed = hm_opts.persist_private_config_overrides(
        args,
        parser=parser,
        config=args.game_config,
        explicit_arg_names=args.explicit_arg_names,
        verbose=False,
    )

    assert changed is False
    assert calls["count"] == 0


def should_raise_when_effective_config_load_fails(monkeypatch) -> None:
    import hmlib.hm_opts as hm_opts_module
    from hmlib.hm_opts import hm_opts

    parser = hm_opts.parser(argparse.ArgumentParser())
    args = parser.parse_args([])

    def _raise_get_config(**kwargs):
        raise RuntimeError("bad config")

    monkeypatch.setattr(hm_opts_module, "get_config", _raise_get_config)

    with pytest.raises(RuntimeError, match="bad config"):
        hm_opts.init(args, parser)
