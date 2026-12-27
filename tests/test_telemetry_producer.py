import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from hmlib.aspen.plugins.save_plugins import (
    SaveCameraPlugin,
    SaveDetectionsPlugin,
    SaveTrackingPlugin,
)
from hmlib.camera.camera_database import (
    discover_database_games,
    load_database_frames,
    load_database_rink,
)
from hmlib.camera.camera_transformer import CameraNorm
from hmlib.telemetry.database import discover_runs, read_database
from hmlib.telemetry.recorder import TelemetryRecorder, complete_recording, configuration_snapshot
from hmlib.telemetry.tracking import DatabaseTrackingDataFrame


def context(frames=(0, 1), mask=None):
    if mask is None:
        mask = torch.ones((40, 80), dtype=torch.bool)
    samples = []
    for frame in frames:
        inst = SimpleNamespace(
            bboxes=torch.tensor([[1.0, 2.0, 8.0, 12.0], [0.0, 0.0, 0.0, 0.0]]),
            scores=torch.tensor([0.9, 0.0]),
            labels=torch.tensor([0, -1]),
            num_detections=torch.tensor(1),
            num_tracks=torch.tensor(1),
            instances_id=np.array([2**63 + 5, 0], dtype=np.uint64),
        )
        samples.append(
            SimpleNamespace(
                metainfo={"frame_id": frame}, pred_instances=inst, pred_track_instances=inst
            )
        )
    return {
        "data_samples": [samples],
        "original_images": torch.zeros(len(frames), 3, 40, 80),
        "frame_ids": torch.tensor(frames),
        "frame_id": frames[0],
        "fps": 30.0,
        "rink_profile": {"combined_mask": mask},
        "current_box": torch.tensor([[0.0, 0.0, 80.0, 40.0]] * len(frames)),
        "current_fast_box_list": torch.tensor([[2.0, 3.0, 72.0, 38.0]] * len(frames)),
        "camera_policy_events": [],
    }


def capture(recorder, ctx, *, stages=("detections", "tracks", "cameras")):
    batch = recorder.new_batch()
    ctx["telemetry_batch"] = batch
    for kind in stages:
        batch.capture(kind, ctx)
    return batch


def should_write_compressed_mask_once_and_read_training_data(tmp_path, monkeypatch):
    encodes = []
    original = cv2.imencode
    monkeypatch.setattr(cv2, "imencode", lambda *args: (encodes.append(args[0]) or original(*args)))
    recorder = TelemetryRecorder(tmp_path, "game-a", {}, {"detections", "tracks", "cameras"})
    ctx = context()
    ctx["camera_policy_events"] = [{"frame": 0, "kind": "startup", "policy": {"zoom": 1}}]
    capture(recorder, ctx)
    ctx["frame_ids"] = torch.tensor([2, 3])
    ctx["camera_policy_events"] = [{"frame": 3, "kind": "change", "policy": {"zoom": 2}}]
    # Include a genuine zero-track sample, separately from static padded allocations.
    ctx["data_samples"][0][1].pred_track_instances = None
    capture(recorder, ctx)
    recorder.close()
    with pytest.raises(ValueError, match="incomplete"):
        discover_runs([recorder.path])
    complete_recording(recorder.path)
    assert encodes == [".png"]
    games, _ = discover_database_games([recorder.path])
    grid = load_database_rink(games[0], CameraNorm(80, 40, 50), height=4, width=8)
    assert grid.any()
    tracks, program, fast, frames, boundaries = load_database_frames(games[0])
    assert frames == {1, 2, 3, 4}
    assert len(tracks) == 3 and len(program) == len(fast) == 4
    assert {1, 4} <= boundaries
    with read_database(recorder.path) as db:
        assert db.execute("SELECT tracking_id FROM tracks LIMIT 1").fetchone()[0] == str(2**63 + 5)
        geometry = db.execute("SELECT * FROM geometries").fetchone()
        assert len(geometry["mask"]) < 40 * 80
        decoded = cv2.imdecode(np.frombuffer(geometry["mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(decoded, ctx["rink_profile"]["combined_mask"].numpy() * 255)
        assert db.execute("SELECT sum(detection_count) FROM frames").fetchone()[0] == 4


def should_snapshot_at_save_stages_and_emit_no_csv(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"detections", "tracks", "cameras"})
    ctx = context((5,))
    ctx["telemetry_batch"] = recorder.new_batch()
    ctx["work_dir"] = str(tmp_path)
    SaveDetectionsPlugin().forward(ctx)
    # Mutating the shared detection object after its save stage cannot alter the archive.
    ctx["data_samples"][0][0].pred_instances.bboxes[0, 0] = 3
    SaveTrackingPlugin().forward(ctx)
    SaveCameraPlugin().forward(ctx)
    recorder.close()
    complete_recording(recorder.path)
    with read_database(recorder.path) as db:
        assert db.execute("SELECT left FROM detections").fetchone()[0] == 1
        assert db.execute("SELECT left FROM tracks").fetchone()[0] == 3
    assert not list(tmp_path.glob("*.csv"))


def should_preserve_exact_pre_role_boxes_and_existing_attributes(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"detections", "tracks", "cameras"})
    ctx = context((0,))
    track_id = 2**63 + 5
    exact = [298.6500244140625, 0.0, 465.4499816894531, 150.0]
    ctx["jersey_results"] = [[{"tracking_id": track_id, "number": 7}]]
    ctx["native_replay"] = [
        {
            "arena": [0, 0, 80, 40],
            "stepped": True,
            "has_received_tracks": True,
            "edge_rotation": [0, 0],
            "tracks": [],  # The ref was excluded from camera subjects.
            "ranking_tracks": [[track_id, *exact]],
            "checkpoint": None,
        }
    ]
    capture(recorder, ctx)
    recorder.close()
    with read_database(recorder.path) as db:
        attributes = json.loads(db.execute("SELECT attributes_json FROM tracks").fetchone()[0])
        assert attributes["camera_box_tlbr"] == exact
        assert attributes["jersey_results"]["number"] == 7
        assert db.execute("SELECT count(*) FROM replay_tracks").fetchone()[0] == 0


def should_order_parallel_batches_and_archive_geometry_changes(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks", "cameras"})
    first, second = recorder.new_batch(), recorder.new_batch()
    a, b = context((8, 9)), context((3, 4), torch.eye(40, 80, dtype=torch.bool))
    second.capture("cameras", b)
    second.capture("tracks", b)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(first.capture, kind, a) for kind in ("cameras", "tracks")]
        for future in futures:
            future.result()
    recorder.close()
    complete_recording(recorder.path)
    with read_database(recorder.path) as db:
        assert [
            tuple(row)
            for row in db.execute("SELECT source_frame,seek_epoch FROM frames ORDER BY sample_id")
        ] == [(8, 0), (9, 0), (3, 1), (4, 1)]
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 2


def should_fail_missing_stages_and_never_complete(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks", "cameras"})
    capture(recorder, context(), stages=("tracks",))
    with pytest.raises(RuntimeError, match="missing"):
        recorder.close()
    with pytest.raises(ValueError, match="empty|incomplete"):
        complete_recording(recorder.path)


def should_propagate_late_writer_errors(tmp_path, monkeypatch):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks"}, capacity=1)
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    capture(recorder, context(), stages=("tracks",))
    with pytest.raises(RuntimeError, match="encode"):
        recorder.close()
    with read_database(recorder.path) as db:
        assert db.execute("SELECT completed FROM runs").fetchone()[0] == 0


def should_reject_mismatched_frames_and_duplicate_stages(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks", "cameras"})
    batch = recorder.new_batch()
    batch.capture("tracks", context((1,)))
    with pytest.raises(ValueError, match="duplicate"):
        batch.capture("tracks", context((1,)))
    batch.capture("cameras", context((2,)))
    with pytest.raises(RuntimeError, match="frame IDs"):
        recorder.close()


def should_reuse_recorded_tracks_and_preserve_empty_frames(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks"})
    ctx = context()
    ctx["data_samples"][0][0].pred_track_instances.instances_id = torch.tensor([77, 0])
    ctx["data_samples"][0][1].pred_track_instances = None
    capture(recorder, ctx, stages=("tracks",))
    recorder.close()
    complete_recording(recorder.path)
    tracks = DatabaseTrackingDataFrame(input_file=recorder.path, input_batch_size=1)
    assert tracks.get_data_dict_by_frame(0)["tracking_ids"].tolist() == [77]
    assert tracks.get_data_dict_by_frame(1)["tracking_ids"].tolist() == []
    with pytest.raises(ValueError, match="absent"):
        tracks.get_data_dict_by_frame(2)


def should_preserve_prior_working_recordings_and_config_cycles(tmp_path):
    config = {"resolution": [80, 40]}
    config["initial_args"] = {"game_config": config, "runtime": object()}
    snapshot = configuration_snapshot(config)
    assert snapshot["initial_args"]["game_config"] == {"reference": "root"}
    paths = []
    for _ in range(2):
        recorder = TelemetryRecorder(tmp_path, "game", config, {"tracks"})
        capture(recorder, context(), stages=("tracks",))
        recorder.close()
        complete_recording(recorder.path)
        paths.append(recorder.path)
    assert paths[0] != paths[1]
    assert [path.name for path in paths] == ["game_telemetry-1.db", "game_telemetry-2.db"]
    assert len(discover_runs(paths)) == 2


def should_advance_working_generations_beyond_existing_recordings(tmp_path):
    for name in ["hm_telemetry-4.db", "hstream_telemetry-6.db", "game_telemetry-9.db"]:
        (tmp_path / name).write_bytes(b"previous run")
    recorder = TelemetryRecorder(tmp_path, "game", {}, {"tracks"})
    capture(recorder, context(), stages=("tracks",))
    recorder.close()
    complete_recording(recorder.path)
    assert recorder.path.name == "game_telemetry-10.db"
    assert (tmp_path / "game_telemetry-9.db").read_bytes() == b"previous run"


@pytest.mark.parametrize("previous_database", ["hstream_telemetry-5.db", "game_telemetry-5.db"])
def should_publish_only_current_database_and_keep_calibration_png(tmp_path, previous_database):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work = tmp_path / "work"
    game = tmp_path / "game"
    game.mkdir()
    (game / "rink_mask_0.png").write_bytes(b"calibration")
    (game / previous_database).write_bytes(b"old generation")
    recorder = TelemetryRecorder(work, "game", {}, {"tracks"})
    capture(recorder, context(), stages=("tracks",))
    recorder.close()
    complete_recording(recorder.path)
    (work / "tracking.csv").write_text("stale CSV")
    (work / "rink_mask_0.png").write_bytes(b"stale snapshot")
    (work / "hm_telemetry-999.db").write_bytes(b"unrelated working run")
    _deploy_output_artifacts(
        output_video_path=None,
        output_video=None,
        results_folder=str(work),
        target_deploy_dir=str(game),
        game_id="game",
        telemetry_path=recorder.path,
    )
    assert (game / "rink_mask_0.png").read_bytes() == b"calibration"
    assert (game / "game_telemetry-6.db").is_file()
    assert not list(game.glob("*.csv"))
    assert [p.name for p in game.glob("rink_mask_*.png")] == ["rink_mask_0.png"]


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("fail_shutdown", [False, True])
def should_integrate_with_pipeline_and_keep_failed_shutdown_incomplete(
    tmp_path, monkeypatch, threaded, fail_shutdown
):
    from hmlib.aspen import AspenNet
    from hmlib.tasks.tracking import run_mmtrack

    class Loader:
        batch_size = 2
        fps = 30.0

        def __len__(self):
            return 2

        def __iter__(self):
            for frames in ((0, 1), (2, 3)):
                ctx = context(frames)
                yield {
                    "pano": {
                        "original_images": ctx["original_images"],
                        "img_info": {"frame_id": frames[0]},
                        "ids": ctx["frame_ids"],
                        "data_samples": ctx["data_samples"],
                    }
                }

    if fail_shutdown:
        original = AspenNet.finalize

        def fail(net):
            original(net)
            raise OSError("late encoder shutdown failure")

        monkeypatch.setattr(AspenNet, "finalize", fail)
    device = torch.device("cuda" if threaded and torch.cuda.is_available() else "cpu")
    (tmp_path / "variant_pose.csv").write_text("previous run pose")
    cfg = {
        "game_id": "test",
        "game_dir": str(tmp_path),
        "work_dir": str(tmp_path),
        "output_label": "variant",
        "save_pose_data": True,
        "aspen": {
            "threaded_trunks": threaded,
            "pipeline": {
                "threaded": threaded,
                "graph": device.type == "cuda",
                "cuda_streams": device.type == "cuda",
                "queue_size": 1,
            },
            "graph": {"minimal_context": True},
            "plugins": {
                "save_tracking": {
                    "class": "hmlib.aspen.plugins.save_plugins.SaveTrackingPlugin",
                    "depends": [],
                    "params": {},
                },
                "save_pose": {
                    "class": "hmlib.aspen.plugins.save_plugins.SavePosePlugin",
                    "depends": ["save_tracking"],
                    "params": {"output_filename": "custom_pose.csv"},
                },
            },
        },
    }
    if fail_shutdown:
        with pytest.raises(Exception, match="late encoder"):
            run_mmtrack(None, cfg, Loader(), None, device=device, no_cuda_streams=True)
        path = tmp_path / "test_telemetry-1.db"
    else:
        artifacts = run_mmtrack(None, cfg, Loader(), None, device=device, no_cuda_streams=True)
        path = artifacts.telemetry_path
        assert artifacts.supplementary_paths == (tmp_path / "custom_pose--variant.csv",)
        assert (tmp_path / "variant_pose.csv").read_text() == "previous run pose"
    with read_database(path) as db:
        assert db.execute("SELECT completed FROM runs").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM frames").fetchone()[0] == 4
    if not fail_shutdown:
        complete_recording(path)
        assert len(discover_runs([path])) == 1


def should_keep_loaded_tracks_in_experiment_recording_graph():
    from hmlib.cli.hmtrack import _enable_load_tracking_plugin

    cfg = {
        "aspen": {
            "plugins": {
                name: {"enabled": True}
                for name in (
                    "tracker",
                    "save_tracking",
                    "save_detections",
                    "image_prep",
                    "camera_controller",
                    "ice_config",
                )
            }
        }
    }
    cfg["aspen"]["plugins"]["team_affiliation"] = {"depends": ["tracker"]}
    _enable_load_tracking_plugin(cfg, disable_detector=True)
    _enable_load_tracking_plugin(cfg, disable_detector=True)
    plugins = cfg["aspen"]["plugins"]
    assert plugins["save_tracking"]["enabled"]
    assert plugins["save_tracking"]["depends"] == ["load_tracking"]
    assert not plugins["tracker"]["enabled"]
    assert plugins["team_affiliation"]["depends"] == ["load_tracking"]
    assert plugins["camera_controller"]["depends"] == ["replay_camera_join"]
    assert plugins["replay_camera_join"]["depends"] == ["load_tracking", "ice_config"]


def should_publish_exact_labeled_supplements_without_stale_outputs(tmp_path):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work, game = tmp_path / "work", tmp_path / "game"
    writer = TelemetryRecorder(work, "game", {}, {"tracks"})
    capture(writer, context(), stages=("tracks",))
    writer.close()
    complete_recording(writer.path)
    pose = work / "variant_pose.csv"
    action = work / "variant_actions.csv"
    pose.write_text("current pose")
    action.write_text("current actions")
    (work / "pose.csv").write_text("stale pose")
    (work / "actions.csv").write_text("stale actions")
    _deploy_output_artifacts(
        output_video_path=None,
        output_video=None,
        results_folder=str(work),
        target_deploy_dir=str(game),
        game_id="game",
        telemetry_path=writer.path,
        supplementary_paths=(pose, action),
    )
    assert (game / "variant_pose-1.csv").read_text() == "current pose"
    assert (game / "variant_actions-1.csv").read_text() == "current actions"
    assert not (game / "pose-1.csv").exists()
    assert not (game / "actions-1.csv").exists()


@pytest.mark.parametrize(
    "previous_database",
    ["hm_telemetry-1.db", "hstream_telemetry-01.sqlite", "game_telemetry-001.db"],
)
def should_reject_explicit_video_version_occupied_by_database_alias(tmp_path, previous_database):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work, game = tmp_path / "work", tmp_path / "game"
    writer = TelemetryRecorder(work, "game", {}, {"tracks"})
    capture(writer, context(), stages=("tracks",))
    writer.close()
    complete_recording(writer.path)
    video = work / "output.mp4"
    video.write_bytes(b"current video")
    game.mkdir()
    legacy = game / previous_database
    legacy.write_bytes(b"previous recording")
    with pytest.raises(FileExistsError, match="generation 1 already exists"):
        _deploy_output_artifacts(
            output_video_path=str(video),
            output_video=str(game / "custom-1.mp4"),
            results_folder=str(work),
            target_deploy_dir=str(game),
            game_id="game",
            telemetry_path=writer.path,
        )
    assert legacy.read_bytes() == b"previous recording"
    assert not (game / "game_telemetry-1.db").exists()
    assert not (game / "custom-1.mp4").exists()
    assert video.read_bytes() == b"current video"


def should_capture_real_instance_metadata_and_mask(tmp_path):
    from mmdet.structures import DetDataSample, TrackDataSample
    from mmengine.structures import InstanceData

    writer = TelemetryRecorder(tmp_path, "game", {}, {"detections", "tracks"})
    ctx = context((0,))
    sample = DetDataSample()
    detection = InstanceData()
    detection.bboxes = torch.tensor([[1.0, 2.0, 8.0, 12.0], [0.0, 0.0, 0.0, 0.0]])
    detection.scores = torch.tensor([0.9, 0.0])
    detection.labels = torch.tensor([0, -1])
    detection.set_metainfo({"num_valid_after_nms": torch.tensor(1)})
    tracks = InstanceData()
    tracks.bboxes = detection.bboxes.clone()
    tracks.scores = detection.scores.clone()
    tracks.labels = detection.labels.clone()
    tracks.instances_id = torch.tensor([99, -1])
    tracks.set_metainfo({"num_tracks": torch.tensor(1)})
    sample.pred_instances = detection
    sample.pred_track_instances = tracks
    sample.set_metainfo({"frame_id": 0})
    clip = TrackDataSample()
    clip.video_data_samples = [sample]
    ctx["data_samples"] = [clip]
    capture(writer, ctx, stages=("detections", "tracks"))
    writer.close()
    complete_recording(writer.path)
    with read_database(writer.path) as db:
        assert tuple(db.execute("SELECT detection_count,track_count FROM frames").fetchone()) == (
            1,
            1,
        )
        assert db.execute("SELECT tracking_id FROM tracks").fetchone()[0] == "99"


@pytest.mark.parametrize("number", ["37", "0", "00"])
def should_replay_settled_labels_verbatim_and_expire_after_database_round_trip(
    tmp_path, monkeypatch, number
):
    from mmdet.structures import DetDataSample, TrackDataSample

    from hmlib.actions.action_tracker import ActionTracker
    from hmlib.aspen.player_semantics import JerseyLabel, SettledActions, SettledJerseys
    from hmlib.aspen.plugins.load_plugins import LoadTrackingPlugin
    from hmlib.aspen.plugins.overlay_plugin import OverlayPlugin
    from hmlib.camera.play_tracker import PlayTracker

    recorder = TelemetryRecorder(tmp_path, "labels", {}, {"tracks"})
    ctx = context(tuple(range(121)))
    for sample in ctx["data_samples"][0]:
        sample.pred_track_instances.instances_id = torch.tensor([77, 0])
    ctx["jersey_results"] = [
        SettledJerseys([JerseyLabel(77, number, 1.0)] if frame <= 90 else [])
        for frame in range(121)
    ]
    action = {"tracking_id": 77, "label": "skating", "label_index": 2, "score": 0.95}
    ctx["action_results"] = [
        SettledActions([action] if frame <= 90 else []) for frame in range(121)
    ]
    capture(recorder, ctx, stages=("tracks",))
    recorder.close()
    complete_recording(recorder.path)

    replay = {
        "shared": {"tracking_data_path": recorder.path},
        "frame_id": 90,
        "frame_ids": torch.tensor([90, 120]),
        "data_samples": TrackDataSample(video_data_samples=[DetDataSample(), DetDataSample()]),
    }
    replay.update(LoadTrackingPlugin().forward(replay))
    drawn_jerseys, drawn_actions = [], []

    def draw_jersey(image, text, *args, **kwargs):
        drawn_jerseys.append(text)
        return image

    def draw_action(image, text, *args, **kwargs):
        drawn_actions.append(text)
        return image

    monkeypatch.setattr("hmlib.vis.player_labels.draw_label_box", draw_jersey)
    monkeypatch.setattr("hmlib.jersey.jersey_tracker.draw_label_box", draw_jersey)
    monkeypatch.setattr("hmlib.actions.action_tracker.vis.my_put_text", draw_action)
    images = torch.zeros((2, 40, 80, 3), dtype=torch.uint8)
    OverlayPlugin(plot_jersey_numbers=True)._draw_jerseys(images, replay)
    tracker = SimpleNamespace(_action_tracker=ActionTracker(show=True))
    for index, frame in enumerate((90, 120)):
        PlayTracker.process_actions_info(tracker, index, frame, replay)
        tracker._action_tracker.draw(
            images[index], torch.tensor([77]), torch.tensor([[1.0, 2.0, 7.0, 10.0]])
        )
    assert drawn_jerseys == [number]
    assert drawn_actions == ["skating"]
    assert tracker._action_tracker._actions == {}


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("with_jerseys", [False, True])
def should_capture_action_labels_after_analytics_branches_join(
    tmp_path, monkeypatch, threaded, with_jerseys
):
    from hmlib.aspen import AspenNet
    from hmlib.aspen.player_semantics import JerseyLabel, SettledActions, SettledJerseys
    from hmlib.ui.analytics_graph import apply_analytics_preferences

    if threaded and not torch.cuda.is_available():
        pytest.skip("Aspen threaded graph mode uses CUDA streams")
    monkeypatch.chdir(tmp_path)
    action = {"tracking_id": 77, "label": "skating", "label_index": 2, "score": 0.95}
    outputs = {"tracker": {}, "actions": {"action_results": [SettledActions([action])]}}
    if with_jerseys:
        outputs["jersey_numbers"] = {"jersey_results": [SettledJerseys([JerseyLabel(77, "00", 1)])]}
    plugins = {name: {"class": "placeholder", "depends": []} for name in outputs}
    plugins["save_tracking"] = {
        "class": "hmlib.aspen.plugins.save_plugins.SaveTrackingPlugin",
        "depends": ["tracker"],
    }
    config = {"aspen": {"plugins": plugins}, "hm_ui": {"run": {"analytics": "pose-actions"}}}
    apply_analytics_preferences(config)
    # Replace model inference only; retain the configured joins, save stage,
    # source samples and real threaded Aspen/SQLite recording path.
    for name, values in outputs.items():
        plugins[name] = {
            "class": "hmlib.aspen.plugins.test_threaded_graph_plugin.KeyPlugin",
            "depends": [],
            "params": {"outputs": values},
        }
    config["aspen"]["pipeline"] = {"threaded": threaded, "graph": True, "queue_size": 1}
    recorder = TelemetryRecorder(tmp_path, "labels", {}, {"tracks"})
    ctx = context((90,))
    ctx["data_samples"][0][0].pred_track_instances.instances_id = torch.tensor([77, 0])
    ctx["telemetry_batch"] = recorder.new_batch()
    if threaded:
        ctx["device"] = "cuda"
    net = AspenNet("analytics_recording", config["aspen"])
    try:
        net(ctx)
    finally:
        net.finalize()
    recorder.close()
    complete_recording(recorder.path)
    replay = DatabaseTrackingDataFrame(input_file=recorder.path, input_batch_size=1)
    recorded = replay.get_data_dict_by_frame(90)
    assert isinstance(recorded["action_results"], SettledActions)
    assert recorded["action_results"] == [action]
    if with_jerseys:
        assert isinstance(recorded["jersey_results"], SettledJerseys)
        assert recorded["jersey_results"][0].number == "00"


def should_save_fresh_replay_actions_without_appending_to_input_tracks(tmp_path):
    from mmdet.structures import DetDataSample, TrackDataSample

    from hmlib.aspen.player_semantics import SettledActions
    from hmlib.aspen.plugins.load_plugins import LoadTrackingPlugin
    from hmlib.aspen.plugins.save_plugins import SaveActionsPlugin
    from hmlib.tracking_utils.action_dataframe import ActionDataFrame

    recorder = TelemetryRecorder(tmp_path, "replay", {}, {"tracks"})
    ctx = context((0,))
    ctx["data_samples"][0][0].pred_track_instances.instances_id = torch.tensor([77, 0])
    capture(recorder, ctx, stages=("tracks",))
    recorder.close()
    complete_recording(recorder.path)
    before = recorder.path.read_bytes()
    replay = {
        "shared": {"tracking_data_path": recorder.path},
        "work_dir": str(tmp_path / "fresh"),
        "frame_id": 0,
        "frame_ids": torch.tensor([0]),
        "data_samples": TrackDataSample(video_data_samples=[DetDataSample()]),
    }
    replay.update(LoadTrackingPlugin(load_actions=False).forward(replay))
    assert "action_results" not in replay
    replay["action_results"] = [SettledActions()]
    saver = SaveActionsPlugin()
    saver.forward(replay)
    saver.finalize()
    saved = ActionDataFrame(input_file=tmp_path / "fresh/actions.csv")
    assert saved.get_data_dict_by_frame(0) == {"actions": []}
    assert replay["tracking_dataframe"]._dataframe_list == []
    assert recorder.path.read_bytes() == before


def should_keep_native_camera_before_optional_rink_guidance(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "guided", {}, {"cameras"})
    ctx = context((0,))
    ctx["native_current_box"] = torch.tensor([[10.0, 5.0, 70.0, 35.0]])
    capture(recorder, ctx, stages=("cameras",))
    recorder.close()
    complete_recording(recorder.path)
    with read_database(recorder.path) as db:
        cameras = {
            row["role"]: (row["left"], row["top"], row["width"], row["height"])
            for row in db.execute("SELECT * FROM cameras")
        }
    assert cameras["program"] == (0, 0, 80, 40)
    assert cameras["program-native"] == (10, 5, 60, 30)


def should_record_native_camera_without_track_capture(tmp_path):
    recorder = TelemetryRecorder(tmp_path, "camera-only", {}, {"cameras"})
    ctx = context((0,))
    track = [2**63 + 5, 1.0, 2.0, 8.0, 12.0]
    excluded_ref = [17, 10.0, 2.0, 30.0, 38.0]
    ctx["native_replay"] = [
        {
            "arena": [0, 0, 80, 40],
            "stepped": True,
            "has_received_tracks": True,
            "edge_rotation": [0, 0],
            "tracks": [track],
            "ranking_tracks": [excluded_ref, track],
            "checkpoint": None,
        }
    ]
    capture(recorder, ctx, stages=("cameras",))
    recorder.close()
    complete_recording(recorder.path)
    with read_database(recorder.path) as db:
        assert db.execute("SELECT count(*) FROM tracks").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM replay_tracks").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM cameras").fetchone()[0] == 2
        ranking = db.execute(
            "SELECT sample_boundary,key,value FROM config_events WHERE kind='native-ranking'"
        ).fetchone()
        assert tuple(ranking[:2]) == (1, "tlbr-v1")
        assert json.loads(ranking[2]) == [excluded_ref, track]
