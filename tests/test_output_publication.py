from __future__ import annotations

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hmlib.utils import output_publication as publication


def _sources(directory):
    directory.mkdir()
    files = {
        "tracking.csv": b"1,7,10,20,30,40\n",
        "camera.csv": b"1,10,20,30,40\n",
        "camera_fast.csv": b"1,11,21,30,40\n",
        "detections.csv": b"",
    }
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return {name: directory / name for name in files}


def _visible(directory):
    return sorted(path.name for path in directory.iterdir() if not path.name.startswith("."))


def _assert_no_staging(directory):
    assert not list(directory.glob(".hm-publish-*"))


@pytest.mark.parametrize("label", ["", "trial", "1_2", "2nd"])
def should_publish_complete_independent_copies_with_tracking_last(tmp_path, monkeypatch, label):
    from hmlib.utils.output_label import add_output_label

    sources = _sources(tmp_path / "work")
    video = tmp_path / "work" / "zgame-tracking_output.mp4"
    video.write_bytes(b"video")
    sources[video.name] = video
    sources = {str(add_output_label(name, label)): path for name, path in sources.items()}
    tracking = str(add_output_label("tracking.csv", label))
    tracking_output = publication.artifact_name(tracking, 1)
    destination = tmp_path / "game"
    links = []
    original_link = os.link
    original_sync = publication._sync_directory
    events = []

    def sync(directory):
        original_sync(directory)
        events.append("sync")

    def link(source, target, **kwargs):
        assert (
            Path(source).read_bytes()
            == sources[Path(target).stem.removesuffix("-1") + Path(target).suffix].read_bytes()
        )
        if Path(target).name == tracking_output:
            assert events[-1] == "sync"
            assert all(
                (destination / publication.artifact_name(name, 1)).exists()
                for name in sources
                if name != tracking
            )
        links.append(Path(target).name)
        events.append(Path(target).name)
        original_link(source, target, **kwargs)

    monkeypatch.setattr(publication.os, "link", link)
    monkeypatch.setattr(publication, "_sync_directory", sync)
    result = publication.publish_artifacts(
        sources, destination, suffix=1, exact=True, output_label=label
    )
    assert result.suffix == 1
    assert links[-1] == tracking_output
    for name, source in sources.items():
        assert result.files[name].read_bytes() == source.read_bytes()
        assert result.files[name].stat().st_ino != source.stat().st_ino
        assert result.files[name].stat().st_mode == source.stat().st_mode
    sources[tracking].write_bytes(b"changed")
    assert result.files[tracking].read_bytes() != b"changed"
    _assert_no_staging(destination)


def should_choose_generation_above_existing_companion_suffix(tmp_path):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "camera-12.csv").write_bytes(b"old")
    result = publication.publish_artifacts(sources, destination)
    assert result.suffix == 13
    assert result.files["tracking.csv"].name == "tracking-13.csv"
    assert (destination / "camera-12.csv").read_bytes() == b"old"


def should_treat_dangling_symlink_as_occupied_generation(tmp_path):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "camera.csv").symlink_to("missing")
    result = publication.publish_artifacts(sources, destination)
    assert result.suffix == 1
    assert (destination / "camera.csv").is_symlink()


def should_serialize_concurrent_generation_reservations(tmp_path):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(
            pool.map(lambda _: publication.publish_artifacts(sources, destination), range(3))
        )
    assert sorted(result.suffix for result in results) == [1, 2, 3]
    for result in results:
        assert len(result.files) == 4
        assert all(path.exists() for path in result.files.values())
    _assert_no_staging(destination)


@pytest.mark.parametrize("failure_stage", ["copy", "fsync", "fsync_after_marker", "link"])
def should_rollback_partial_publication_and_retain_working_files(
    tmp_path, monkeypatch, failure_stage
):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    if failure_stage == "copy":

        def fail_copy(source, target, name):
            target.write(b"incomplete")
            raise OSError(errno.ENOSPC, "copy full")

        monkeypatch.setattr(publication, "_copy_complete", fail_copy)
    elif failure_stage.startswith("fsync"):
        original_sync = os.fsync
        calls = []

        def fail_sync(descriptor):
            calls.append(descriptor)
            if len(calls) == (6 if failure_stage == "fsync_after_marker" else 5):
                raise OSError(errno.EIO, "directory fsync failed")
            original_sync(descriptor)

        monkeypatch.setattr(publication.os, "fsync", fail_sync)
    else:
        original_link = os.link

        def fail_link(source, target, **kwargs):
            if Path(target).name == "tracking-1.csv":
                raise OSError(errno.ENOSPC, "link full")
            original_link(source, target, **kwargs)

        monkeypatch.setattr(publication.os, "link", fail_link)
    with pytest.raises(OSError):
        publication.publish_artifacts(sources, destination, suffix=1, exact=True)
    assert _visible(destination) == []
    assert all(path.exists() for path in sources.values())
    _assert_no_staging(destination)


def should_handle_nfs_link_error_after_successful_link(tmp_path, monkeypatch):
    sources = _sources(tmp_path / "work")
    original_link = os.link

    def ambiguous_link(source, target, **kwargs):
        original_link(source, target, **kwargs)
        raise OSError(errno.EIO, "NFS response lost")

    monkeypatch.setattr(publication.os, "link", ambiguous_link)
    result = publication.publish_artifacts(sources, tmp_path / "game")
    assert all(path.exists() for path in result.files.values())


def should_never_overwrite_an_exact_destination(tmp_path):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "camera-1.csv").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        publication.publish_artifacts(sources, destination, suffix=1, exact=True)
    assert _visible(destination) == ["camera-1.csv"]
    assert (destination / "camera-1.csv").read_bytes() == b"existing"


def should_publish_suffixed_tracking_after_companions(tmp_path, monkeypatch):
    sources = _sources(tmp_path / "work")
    sources = {publication.artifact_name(name, 7): path for name, path in sources.items()}
    original_link = os.link
    links = []

    def record_link(source, target, **kwargs):
        links.append(Path(target).name)
        original_link(source, target, **kwargs)

    monkeypatch.setattr(publication.os, "link", record_link)
    publication.publish_artifacts(sources, tmp_path / "game", exact=True)
    assert links[-1] == "tracking-7.csv"


def should_deploy_video_and_csvs_as_one_generation(tmp_path):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    sources = _sources(tmp_path / "work")
    video = tmp_path / "work" / "tracking_output-with-audio.mp4"
    video.write_bytes(b"video")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "camera-2.csv").write_bytes(b"old")
    published_video = _deploy_output_artifacts(
        output_video_path=str(video),
        output_video=None,
        results_folder=str(video.parent),
        target_deploy_dir=str(destination),
        game_id="game",
    )
    assert published_video.name == "game-tracking_output-with-audio-3.mp4"
    assert published_video.read_bytes() == b"video"
    assert (destination / "tracking-3.csv").read_bytes() == sources["tracking.csv"].read_bytes()


@pytest.mark.parametrize("game_id", ["rink-4k", "stitched-rink"])
@pytest.mark.parametrize(
    "explicit_name", [None, "stitched-4k-custom.mkv", "stitched-4k-custom-9.mkv"]
)
def should_publish_logical_roles_with_exact_automatic_and_custom_paths(
    tmp_path, monkeypatch, game_id, explicit_name
):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work = tmp_path / "work"
    work.mkdir()
    primary, stitched, four_k = [
        work / name for name in ("tracking_output.mkv", "side-view.mkv", "large-view.mkv")
    ]
    for path in (primary, stitched, four_k):
        path.write_bytes(path.name.encode())
    receipt = tmp_path / "receipt.json"
    monkeypatch.setenv("HM_BACKEND_PUBLICATION_FILE", str(receipt))
    game = tmp_path / game_id
    result = _deploy_output_artifacts(
        output_video_path=str(primary),
        output_video=str(game / explicit_name) if explicit_name else None,
        results_folder=str(work),
        target_deploy_dir=str(game),
        game_id=game_id,
        supplementary_paths=(stitched, four_k),
        recorded_output_paths=(primary, stitched, four_k),
        recorded_output_kinds=(
            (primary, "program"),
            (stitched, "stitched"),
            (four_k, "program-4k"),
        ),
    )
    records = json.loads(receipt.read_text())
    by_kind = {record["kind"]: record for record in records}
    assert set(by_kind) == {"program", "stitched", "program-4k"}
    assert by_kind["program"]["path"] == str(result)
    assert Path(by_kind["stitched"]["path"]).read_bytes() == stitched.read_bytes()
    assert Path(by_kind["program-4k"]["path"]).read_bytes() == four_k.read_bytes()
    assert len({record["version"] for record in records}) == 1


def should_publish_current_segments_without_republishing_a_stale_primary(tmp_path):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work = tmp_path / "work"
    work.mkdir()
    stale = work / "tracking_output.mp4"
    stale.write_bytes(b"previous run")
    segment = work / "stitched_output.mkv"
    segment.write_bytes(b"current run")
    manifest = work / "recording_segments.json"
    manifest.write_text('{"schema": 1, "segments": []}')
    destination = tmp_path / "game"
    result = _deploy_output_artifacts(
        output_video_path=str(stale),
        output_video=None,
        results_folder=str(work),
        target_deploy_dir=str(destination),
        game_id="game",
        supplementary_paths=(segment, manifest),
        recorded_output_paths=(segment,),
    )
    assert result is None
    assert _visible(destination) == [
        "game-stitched_output-1.mkv",
        "recording_segments-1.json",
    ]


def should_preserve_explicit_video_name_and_matching_csv_suffix(tmp_path):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    _sources(tmp_path / "work")
    video = tmp_path / "work" / "output.mp4"
    video.write_bytes(b"video")
    destination = tmp_path / "game"
    explicit = destination / "my-movie-4.mp4"
    published_video = _deploy_output_artifacts(
        output_video_path=str(video),
        output_video=str(explicit),
        results_folder=str(video.parent),
        target_deploy_dir=str(destination),
        game_id="game",
    )
    assert published_video == explicit
    assert (destination / "tracking-4.csv").exists()
    with pytest.raises(FileExistsError):
        _deploy_output_artifacts(
            output_video_path=str(video),
            output_video=str(explicit),
            results_folder=str(video.parent),
            target_deploy_dir=str(destination),
            game_id="game",
        )


def should_reject_symlinked_source_artifacts(tmp_path):
    source = tmp_path / "link.csv"
    original = tmp_path / "original.csv"
    original.write_bytes(b"private")
    source.symlink_to(original)
    destination = tmp_path / "game"
    with pytest.raises(OSError):
        publication.publish_artifacts({"tracking.csv": source}, destination)
    assert _visible(destination) == []
    _assert_no_staging(destination)


def should_preserve_replaced_files_during_failed_publication(tmp_path, monkeypatch, caplog):
    sources = _sources(tmp_path / "work")
    destination = tmp_path / "game"
    original_link = os.link

    def replace_companion(source, target, **kwargs):
        if Path(target).name == "tracking-1.csv":
            camera = destination / "camera-1.csv"
            camera.unlink()
            camera.write_bytes(b"new owner")
            raise OSError("tracking link failed")
        original_link(source, target, **kwargs)

    monkeypatch.setattr(publication.os, "link", replace_companion)
    with pytest.raises(OSError, match="tracking link failed"):
        publication.publish_artifacts(sources, destination, suffix=1, exact=True)
    assert _visible(destination) == ["camera-1.csv"]
    assert (destination / "camera-1.csv").read_bytes() == b"new owner"
    assert "changed ownership" in caplog.text
    _assert_no_staging(destination)


@pytest.mark.parametrize(
    "history,expected",
    [
        ([], 1),
        (["game-tracking_output-with-audio.mp4"], 1),
        (
            [
                "game-tracking_output-with-audio-1.mp4",
                "game-tracking_output-with-audio-3.mp4",
                "game-stitched_output-with-audio-3.mp4",
                "game-stitched_output-with-audio-4.mp4",
            ],
            5,
        ),
        (["stitched_output-1001.mkv"], 1002),
        (["rink_mask_0-17.png"], 18),
    ],
)
def should_number_videos_csvs_and_run_mask_above_both_video_histories(tmp_path, history, expected):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    sources = _sources(tmp_path / "work")
    video = tmp_path / "work" / "tracking_output-with-audio.mp4"
    video.write_bytes(b"video")
    mask = tmp_path / "work" / "rink_mask_0.png"
    mask.write_bytes(b"the mask used for this run")
    destination = tmp_path / "game"
    destination.mkdir()
    for name in history:
        (destination / name).write_bytes(b"preserved")
    published = _deploy_output_artifacts(
        output_video_path=str(video),
        output_video=None,
        results_folder=str(video.parent),
        target_deploy_dir=str(destination),
        game_id="game",
    )
    assert published.name == f"game-tracking_output-with-audio-{expected}.mp4"
    for name, source in sources.items():
        assert (
            destination / publication.artifact_name(name, expected)
        ).read_bytes() == source.read_bytes()
    mask.write_bytes(b"next run mask")
    assert (
        destination / f"rink_mask_0-{expected}.png"
    ).read_bytes() == b"the mask used for this run"
    for name in history:
        assert (destination / name).read_bytes() == b"preserved"


@pytest.mark.parametrize("separate_video_directory", [False, True])
def should_number_unnumbered_explicit_output_without_overwriting_calibration(
    tmp_path, separate_video_directory
):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    _sources(tmp_path / "work")
    video = tmp_path / "work" / "output.mp4"
    video.write_bytes(b"video")
    (video.parent / "rink_mask_0.png").write_bytes(b"run mask")
    game = tmp_path / "game"
    game.mkdir()
    (game / "rink_mask_0.png").write_bytes(b"current calibration")
    (game / "game-stitched_output-with-audio-4.mp4").write_bytes(b"old video")
    video_dir = tmp_path / "movies" if separate_video_directory else game
    published = _deploy_output_artifacts(
        output_video_path=str(video),
        output_video=str(video_dir / "custom.mp4"),
        results_folder=str(video.parent),
        target_deploy_dir=str(game),
        game_id="game",
    )
    assert published == video_dir / "custom-5.mp4"
    assert published.read_bytes() == b"video"
    assert (game / "tracking-5.csv").exists()
    assert (game / "rink_mask_0-5.png").read_bytes() == b"run mask"
    assert (game / "rink_mask_0.png").read_bytes() == b"current calibration"


@pytest.mark.parametrize("suffix", ["-1", "-007"])
def should_preserve_literal_explicit_video_suffix_for_all_companions(tmp_path, suffix):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    sources = _sources(tmp_path / "work")
    video = tmp_path / "work" / "output.mp4"
    video.write_bytes(b"video")
    (video.parent / "rink_mask_0.png").write_bytes(b"run mask")
    game = tmp_path / "game"
    game.mkdir()
    (game / "rink_mask_0.png").write_bytes(b"calibration")
    explicit = game / f"custom{suffix}.mp4"
    published = _deploy_output_artifacts(
        output_video_path=str(video),
        output_video=str(explicit),
        results_folder=str(video.parent),
        target_deploy_dir=str(game),
        game_id="game",
    )
    assert published == explicit and published.read_bytes() == b"video"
    for name, source in sources.items():
        assert (game / f"{Path(name).stem}{suffix}.csv").read_bytes() == source.read_bytes()
    assert (game / f"rink_mask_0{suffix}.png").read_bytes() == b"run mask"
    assert (game / "rink_mask_0.png").read_bytes() == b"calibration"


@pytest.mark.parametrize("version", [0, -1])
def should_reject_nonpositive_publication_versions(tmp_path, version):
    sources = _sources(tmp_path / "work")
    with pytest.raises(ValueError, match="start at one"):
        publication.publish_artifacts(sources, tmp_path / "game", suffix=version)
    assert not (tmp_path / "game").exists()


def should_reject_unnumbered_or_zero_exact_artifacts(tmp_path):
    sources = _sources(tmp_path / "work")
    with pytest.raises(ValueError, match="positive version"):
        publication.publish_artifacts(sources, tmp_path / "game", exact=True)
    with pytest.raises(ValueError, match="positive version"):
        publication.publish_artifacts(
            {"tracking-0.csv": sources["tracking.csv"]}, tmp_path / "game", exact=True
        )


def should_reject_explicit_video_version_zero_before_publication(tmp_path):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    _sources(tmp_path / "work")
    video = tmp_path / "work" / "output.mp4"
    video.write_bytes(b"video")
    with pytest.raises(ValueError, match="start at one"):
        _deploy_output_artifacts(
            output_video_path=str(video),
            output_video=str(tmp_path / "game" / "custom-0.mp4"),
            results_folder=str(video.parent),
            target_deploy_dir=str(tmp_path / "game"),
            game_id="game",
        )
    assert not (tmp_path / "game").exists()


@pytest.mark.parametrize("in_game_directory", [False, True])
def should_version_automatic_audio_outputs_from_one(tmp_path, monkeypatch, in_game_directory):
    from hmlib import game_audio

    directory = tmp_path / "game" if in_game_directory else tmp_path
    directory.mkdir(exist_ok=True)
    video = tmp_path / "tracking_output.mkv"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        game_audio, "get_game_dir", lambda _: str(directory) if in_game_directory else None
    )

    def copy_audio(**kwargs):
        Path(kwargs["output_video"]).write_bytes(b"with audio")

    monkeypatch.setattr(game_audio, "copy_audio", copy_audio)
    first = game_audio.transfer_audio("game", "audio.mp4", str(video))
    assert first == directory / "tracking_output-with-audio-1.mp4"
    (directory / "tracking_output-with-audio-3.mp4").write_bytes(b"previous version")
    next_output = game_audio.transfer_audio("game", "audio.mp4", str(video))
    assert next_output == directory / "tracking_output-with-audio-4.mp4"
    assert first.read_bytes() == b"with audio"
    assert not (directory / "tracking_output-with-audio.mp4").exists()


def should_version_explicit_audio_basename_and_reject_zero(tmp_path, monkeypatch):
    from hmlib import game_audio

    def copy_audio(**kwargs):
        Path(kwargs["output_video"]).write_bytes(b"with audio")

    monkeypatch.setattr(game_audio, "copy_audio", copy_audio)
    published = game_audio.transfer_audio(
        "game", "audio.mp4", "video.mkv", str(tmp_path / "custom.mp4")
    )
    assert published == tmp_path / "custom-1.mp4"
    with pytest.raises(ValueError, match="start at one"):
        game_audio.transfer_audio("game", "audio.mp4", "video.mkv", str(tmp_path / "custom-0.mp4"))
    with pytest.raises(FileExistsError):
        game_audio.transfer_audio("game", "audio.mp4", "video.mkv", str(published))


def should_share_generation_across_labels_and_unlabeled_exports(tmp_path):
    from hmlib.telemetry.database import database_generation
    from hmlib.utils.output_publication import publish_artifacts

    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    names = {"game-tracking_output-with-audio.mp4": source, "game_telemetry.db": source}
    first = publish_artifacts(names, destination, output_label="camera trial-2")
    assert first.suffix == 1
    assert {p.name for p in first.files.values()} == {
        "game-tracking_output-with-audio-camera_trial_2-1.mp4",
        "game_telemetry-camera_trial_2-1.db",
    }
    second = publish_artifacts(names, destination, output_label="next")
    third = publish_artifacts(names, destination)
    assert (second.suffix, third.suffix) == (2, 3)
    assert database_generation("game_telemetry-camera_trial_2-1.db") == 1
    assert all(p.read_bytes() == b"complete" for p in first.files.values())


def should_count_every_labelled_file_in_the_games_generations(tmp_path):
    # A label stands behind one dash, the `lookahead` of a run that planned its camera like any
    # other. A labelled archive, companion and database each hold a number of the game's one
    # series. None of these four is an artifact that is being published, so each is read by its
    # known stem.
    from hmlib.utils.output_publication import publish_artifacts

    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    destination.mkdir()
    names = {"game-tracking_output-with-audio.mp4": source, "game_telemetry.db": source}
    (destination / "game-program_8k_output-with-audio-trial-4.mp4").write_bytes(b"archive")
    assert publish_artifacts(names, destination).suffix == 5
    (destination / "camera_fast-2nd_try-8.csv").write_bytes(b"companion")
    assert publish_artifacts(names, destination).suffix == 9
    (destination / "rink_mask_0-trial-11.png").write_bytes(b"companion")
    assert publish_artifacts(names, destination).suffix == 12
    (destination / "earlier_name_telemetry-lookahead_camera_trial_2-15.db").write_bytes(b"planned")
    assert publish_artifacts(names, destination).suffix == 16
    # Two dashes there are no label: nothing reads such a name, and it holds no number.
    (destination / "game-program_8k_output-with-audio--trial-40.mp4").write_bytes(b"other")
    (destination / "game-tracking_output-with-audio--trial-41.mp4").write_bytes(b"other")
    (destination / "camera_fast--trial-42.csv").write_bytes(b"other")
    (destination / "rink_mask_0--trial-43.png").write_bytes(b"other")
    (destination / "game_telemetry--trial-44.db").write_bytes(b"other")
    assert publish_artifacts(names, destination).suffix == 17


def should_version_custom_names_across_labels(tmp_path):
    from hmlib.utils.output_publication import publish_artifacts

    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    first = publish_artifacts({"custom.mp4": source}, destination, output_label="first")
    second = publish_artifacts({"custom.mp4": source}, destination, output_label="second")
    assert (first.suffix, second.suffix) == (1, 2)


def should_number_a_name_that_carries_the_runs_label_above_every_label(tmp_path):
    # A save plugin labels its file before it is published. The run's own label is taken off the
    # name as it is written, so the artifact's generations count under any label and under none.
    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "pose-first-3.csv").write_bytes(b"an earlier run")
    (destination / "pose-6.csv").write_bytes(b"a run without a label")
    result = publication.publish_artifacts(
        {"pose-second.csv": source}, destination, output_label="second"
    )
    assert result.suffix == 7
    assert result.files["pose-second.csv"].name == "pose-second-7.csv"


def should_not_take_the_last_word_of_a_free_name_for_a_label(tmp_path):
    # A name's stem is not a known one, so no word of it is a label by its form: `my-other` is
    # another artifact than `my-video`, under this run's label and without one.
    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "my-other-9.mp4").write_bytes(b"another artifact")
    labelled = publication.publish_artifacts(
        {"my-video.mp4": source}, destination, output_label="trial"
    )
    assert labelled.files["my-video.mp4"].name == "my-video-trial-1.mp4"
    assert publication.publish_artifacts({"my-video.mp4": source}, destination).suffix == 2


def should_number_a_with_audio_name_above_its_generations_under_any_label(tmp_path):
    # The `-audio` that ends `-with-audio` is not the run's label `audio`, and a label that a step
    # left ahead of `-with-audio` is the run's: both names are published as `x-with-audio-LABEL-N`.
    source = tmp_path / "source"
    source.write_bytes(b"complete")
    destination = tmp_path / "game"
    destination.mkdir()
    (destination / "x-with-audio-audio-3.mp4").write_bytes(b"an earlier run")
    result = publication.publish_artifacts(
        {"x-with-audio.mp4": source}, destination, output_label="audio"
    )
    assert result.files["x-with-audio.mp4"].name == "x-with-audio-audio-4.mp4"
    (destination / "x-with-audio-first-6.mp4").write_bytes(b"a run under another label")
    result = publication.publish_artifacts(
        {"x-trial-with-audio.mp4": source}, destination, output_label="trial"
    )
    assert result.files["x-trial-with-audio.mp4"].name == "x-with-audio-trial-7.mp4"


def should_tell_a_discovery_marker_by_its_stem_label_and_number():
    for name in (
        "tracking.csv",
        "tracking-trial-3.csv",
        "tracking-1_2.csv",
        "game-tracking-3.csv",
        "game_telemetry.db",
        "game_telemetry-trial-3.db",
    ):
        assert publication._is_discovery_marker(name), name
    for name in (
        "tracking_output-with-audio-3.mp4",
        "tracking--trial-3.csv",
        "game_telemetry--trial-3.db",
        "camera-3.csv",
    ):
        assert not publication._is_discovery_marker(name), name


def should_keep_one_text_for_a_labels_part_of_a_name():
    # HockeyMONStream and the browser service read names with the same text. The web content
    # module is copied into the browser service whole, so it holds the text a second time.
    from hmlib.ui import hstream_web_content
    from hmlib.utils.output_label import PUBLISHED_LABEL

    assert PUBLISHED_LABEL == r"(?:-[0-9]*[A-Za-z_][A-Za-z0-9_]*)"
    assert hstream_web_content.LABEL == PUBLISHED_LABEL


def should_reject_unsafe_labels_before_creating_outputs(tmp_path):
    import pytest

    from hmlib.utils.output_label import normalize_label
    from hmlib.utils.output_publication import publish_artifacts

    for label in ("../escape", "a/b", "a\\b", "a\nb", "é", "a" * 65, "--", "123"):
        with pytest.raises(ValueError):
            publish_artifacts(
                {"custom.mp4": tmp_path / "source"}, tmp_path / "game", output_label=label
            )
    assert not (tmp_path / "game").exists()
    assert normalize_label("  camera  trial-2  ") == "camera_trial_2"
    assert normalize_label(" ") == ""


def should_refuse_a_label_that_is_a_number_alone():
    # Behind one dash a number is the run's generation, so a number alone is no label.
    from hmlib.utils.output_label import add_output_label, normalize_label

    for label in ("2", "007", " 12 "):
        with pytest.raises(ValueError, match="^Output label cannot be a number alone$"):
            normalize_label(label)
    with pytest.raises(ValueError, match="^Output label cannot be a number alone$"):
        add_output_label("game.mp4", "2")
    assert normalize_label("1 2") == "1_2"
    assert normalize_label("trial 2") == "trial_2"


@pytest.mark.parametrize(
    ("path", "label", "labelled"),
    [
        ("game.mp4", "trial", "game-trial.mp4"),
        ("game-trial.mp4", "trial", "game-trial.mp4"),
        ("/tmp/game-17.mp4", "trial", "/tmp/game-trial-17.mp4"),
        ("game-trial-17.mp4", "trial", "game-trial-17.mp4"),
        ("game-17.mp4", "1_2", "game-1_2-17.mp4"),
        ("game-1_2-17.mp4", "1_2", "game-1_2-17.mp4"),
        # A step that appended `-with-audio` to a labelled name: the label moves behind it.
        ("x-trial-with-audio.mp4", "trial", "x-with-audio-trial.mp4"),
        ("x-with-audio-trial.mp4", "trial", "x-with-audio-trial.mp4"),
        ("x-with-audio.mp4", "audio", "x-with-audio-audio.mp4"),
        ("x-with-audio-audio.mp4", "audio", "x-with-audio-audio.mp4"),
        # No other label is recognised, behind one dash or behind two.
        ("game-first.mp4", "trial", "game-first-trial.mp4"),
        ("game--old.mp4", "trial", "game--old-trial.mp4"),
    ],
)
def should_put_a_label_behind_one_dash_ahead_of_the_number(path, label, labelled):
    from hmlib.utils.output_label import add_output_label

    assert add_output_label(path, label) == labelled
    assert add_output_label(Path(path), label) == Path(labelled)


def should_put_with_audio_ahead_of_the_runs_own_label_and_number():
    from hmlib.cli.hmtrack import _with_audio_output_path

    assert (
        _with_audio_output_path("tracking_output-trial.mkv", "trial")
        == "tracking_output-with-audio-trial.mp4"
    )
    assert (
        _with_audio_output_path("tracking_output-trial-3.mkv", "trial")
        == "tracking_output-with-audio-trial-3.mp4"
    )
    assert _with_audio_output_path("x-with-audio-trial.mkv", "trial") == "x-with-audio-trial.mp4"
    # A name's stem is not a known one: only the run's own label is taken for a label there.
    assert _with_audio_output_path("my-video.mkv") == "my-video-with-audio.mp4"
    assert _with_audio_output_path("my-video.mkv", "trial") == "my-video-with-audio.mp4"
    assert _with_audio_output_path("my-video-3.mkv", "trial") == "my-video-with-audio-3.mp4"
    assert _with_audio_output_path("my-video-3.mkv") == "my-video-with-audio-3.mp4"
    # The `-audio` that ends `-with-audio` is not the run's label `audio`.
    assert _with_audio_output_path("x-with-audio.mkv", "audio") == "x-with-audio.mp4"
    assert _with_audio_output_path("x-audio.mkv", "audio") == "x-with-audio-audio.mp4"
    assert _with_audio_output_path("x-with-audio-audio.mkv", "audio") == "x-with-audio-audio.mp4"


@pytest.mark.parametrize("explicit", [None, "custom.mp4", "custom-4.mp4"])
@pytest.mark.parametrize("label", ["trial", "1_2", "2nd"])
def should_publish_labeled_audio_from_the_actual_writer_path(tmp_path, explicit, label):
    from types import SimpleNamespace

    from hmlib.aspen.plugins.video_out_plugin import VideoOutPlugin
    from hmlib.cli.hmtrack import _deploy_output_artifacts, _with_audio_output_path
    from hmlib.utils.output_label import add_output_label

    work = tmp_path / "work"
    work.mkdir()
    planned = _with_audio_output_path(
        str(add_output_label(work / "tracking_output.mkv", label)), label
    )
    actual = Path(
        VideoOutPlugin._resolve_output_path(
            SimpleNamespace(_out_path=planned), {}, {"shared": {"output_label": label}}
        )
    )
    assert actual == work / f"tracking_output-with-audio-{label}.mp4"
    assert planned == str(actual)
    actual.write_bytes(b"recorded audio and video")
    destination = tmp_path / "game"
    result = _deploy_output_artifacts(
        output_video_path=planned,
        output_video=str(destination / explicit) if explicit else None,
        results_folder=str(work),
        target_deploy_dir=str(destination),
        game_id="game",
        recorded_output_paths=(actual,),
        recorded_output_kinds=((actual, "program"),),
        output_label=label,
    )
    assert result == destination / (
        (f"custom-{label}-{4 if explicit == 'custom-4.mp4' else 1}.mp4")
        if explicit
        else f"game-tracking_output-with-audio-{label}-1.mp4"
    )
    assert result.read_bytes() == b"recorded audio and video"


@pytest.mark.parametrize("current_companion", [False, True])
def should_publish_only_current_labeled_companions_without_telemetry(tmp_path, current_companion):
    from hmlib.cli.hmtrack import _deploy_output_artifacts

    work = tmp_path / "work"
    work.mkdir()
    (work / "pose-first.csv").write_bytes(b"old run")
    current = work / "pose-second.csv"
    current.write_bytes(b"current run")
    destination = tmp_path / "game"
    result = _deploy_output_artifacts(
        output_video_path=None,
        output_video=None,
        results_folder=str(work),
        target_deploy_dir=str(destination),
        game_id="game",
        telemetry_path=None,
        supplementary_paths=(current,) if current_companion else (),
        recorded_output_paths=(),
        output_label="second",
    )
    assert result is None
    files = _visible(destination) if destination.exists() else []
    assert files == (["pose-second-1.csv"] if current_companion else [])
    if current_companion:
        assert (destination / files[0]).read_bytes() == b"current run"


@pytest.mark.parametrize("label", ["trial", "1_2", "2nd"])
def should_require_a_real_version_after_labels_for_exact_names(tmp_path, label):
    source = tmp_path / "source.csv"
    source.write_bytes(b"complete")
    with pytest.raises(ValueError, match="positive version"):
        publication.publish_artifacts(
            {f"tracking-{label}.csv": source}, tmp_path / "game", exact=True
        )
    # The number behind the label is the generation.
    numbered = f"tracking-{label}-3.csv"
    result = publication.publish_artifacts({numbered: source}, tmp_path / "game", exact=True)
    assert (result.suffix, result.files[numbered].name) == (3, numbered)
