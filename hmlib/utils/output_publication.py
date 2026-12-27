"""Publish complete output generations without exposing partially copied CSVs."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmlib.telemetry.database import database_generation
from hmlib.utils.finalization import finalize_resources
from hmlib.utils.output_label import PUBLISHED_LABEL, add_output_label, normalize_label


@dataclass(frozen=True)
class PublishedArtifacts:
    suffix: int
    files: dict[str, Path]


def artifact_name(name: str, suffix: int) -> str:
    path = Path(name)
    if path.name != name or name in ("", ".", ".."):
        raise ValueError(f"Artifact name must be a filename: {name!r}")
    if suffix < 1:
        raise ValueError("Artifact version must start at one")
    return f"{path.stem}-{suffix}{path.suffix}"


def _is_discovery_marker(name: str) -> bool:
    # A tracking CSV or a game's telemetry database, with or without a label and a number.
    stem = Path(name).stem
    tail = PUBLISHED_LABEL + r"?(?:-\d+)?"
    return re.fullmatch(r"(?:.*-)?tracking" + tail, stem) is not None or (
        Path(name).suffix == ".db" and re.fullmatch(r".*_telemetry" + tail, stem) is not None
    )


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    return info.st_dev, info.st_ino


def _remove_owned(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = _identity(path)
    except FileNotFoundError:
        return
    if current != identity:
        raise RuntimeError(f"Published artifact changed ownership during cleanup: {path}")
    path.unlink()


def _copy_complete(source: Path, target, source_name: str) -> None:
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as input_file:
        before = os.fstat(input_file.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Output artifact is not a regular file: {source}")
        shutil.copyfileobj(input_file, target, length=1024 * 1024)
        after = os.fstat(input_file.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Output artifact changed during publication: {source_name}")
        os.fchmod(target.fileno(), stat.S_IMODE(before.st_mode))
        target.flush()
        os.fsync(target.fileno())


def publish_artifacts(
    sources: Mapping[str, str | Path],
    directory: str | Path,
    *,
    suffix: int | None = None,
    exact: bool = False,
    generation_directories: Sequence[str | Path] = (),
    kinds: Mapping[str, str] | None = None,
    output_label: str = "",
) -> PublishedArtifacts:
    """Copy a generation into destination storage and publish tracking last.

    A persistent directory lock serializes suffix selection with other HM
    publishers. Files are fully copied and synced in hidden staging files on
    the destination filesystem, then linked to final names without replacing
    existing entries. Hard links remain within that filesystem, including NFS;
    published files are independent of the working source files.

    ``exact`` reserves exactly the requested positive suffix and raises on collisions.
    With no suffix, exact publication accepts already numbered filenames sharing
    one positive version and preserves their spelling, including leading zeroes.
    Otherwise numbering starts at one, above every existing tracking/stitched
    video or companion generation, even when some numbers are missing. On
    failure, only names still owned by this attempt are removed; all source
    artifacts remain available for recovery.

    Additional ``generation_directories`` contribute their existing numbers
    when an explicit video is saved separately from its game-directory CSVs.
    Exact companion publication still rejects concurrent destination collisions.
    ``kinds`` carries the producer's logical video/telemetry roles into the
    desktop receipt; filenames and game IDs never determine those roles.
    """
    output_label = normalize_label(output_label)
    directory = Path(directory)
    web_program = "HM_WEB_PROGRAM_REQUEST" in os.environ
    if web_program:
        from hmlib.ui.hstream_web import validate_publication_directory

        validate_publication_directory(directory, generation_directories)
    names = list(sources)
    kinds = {} if kinds is None else dict(kinds)
    if set(kinds) - set(sources) or set(kinds.values()) - {
        "program",
        "stitched",
        "program-4k",
        "telemetry",
    }:
        raise ValueError(
            "Publication kinds must identify selected artifacts with supported logical roles"
        )
    literal_names = exact and suffix is None
    if literal_names:
        versions = set()
        for name in names:
            # A label is never a number alone, so the number a stem ends in is its generation.
            match = re.search(r"-(\d+)$", Path(name).stem)
            if match is None or int(match[1]) < 1:
                raise ValueError(f"Exact artifact name needs a positive version: {name!r}")
            versions.add(int(match[1]))
        if len(versions) > 1:
            raise ValueError("Exact artifacts must share one version")
        suffix = next(iter(versions), 1)
    elif suffix is None:
        suffix = 1
    for name in names:
        artifact_name(name, suffix)
    if not names:
        return PublishedArtifacts(suffix, {})
    directory.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(
        directory / ".hm-output-publication.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise ValueError("Output publication lock is not a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if not exact:
            suffix = max(1, suffix)
            # Every generation of an artifact that is being published counts, under any label. A
            # name's stem is not a known one and a save plugin may have labelled it already, so
            # no label is guessed from its form: the stem looked for is the one this run
            # publishes the name under, less its number and its own label as they are written.
            own_label = "-" + output_label if output_label else ""

            def unlabelled_stem(name: str) -> str:
                published = Path(add_output_label(artifact_name(name, 1), output_label)).stem
                return published.removesuffix("-1").removesuffix(own_label)

            patterns = [
                re.compile(
                    "^"
                    + re.escape(unlabelled_stem(name))
                    + PUBLISHED_LABEL
                    + r"?(?:-(\d+))?"
                    + re.escape(Path(name).suffix)
                    + "$"
                )
                for name in names
            ]
            patterns.extend(
                [
                    re.compile(
                        r"^(?:.*-)?(?:tracking|stitched|program_8k|program_4k|program_mobile)"
                        r"_output(?:-with-audio)?" + PUBLISHED_LABEL + r"?"
                        r"(?:-(\d+))?\.(?:mp4|mkv|mov|m4v|avi)(?:\.hstream-pin)?$",
                        re.IGNORECASE,
                    ),
                    re.compile(
                        r"^(?:tracking|detections|camera|camera_fast|hstream_frame_index|"
                        r"hstream_config_events)" + PUBLISHED_LABEL + r"?(?:-(\d+))?\.csv$"
                    ),
                    re.compile(
                        r"^(?:rink_mask_\d+|hstream_telemetry|hstream_replay)"
                        + PUBLISHED_LABEL
                        + r"?(?:-(\d+))?\.(?:png|json|jsonl)$"
                    ),
                ]
            )
            patterns.append(
                re.compile(r"^.+_telemetry" + PUBLISHED_LABEL + r"?(?:-(\d+))?\.(?:db|sqlite)$")
            )
            for history in {directory, *(Path(path) for path in generation_directories)}:
                if not history.exists():
                    continue
                for existing in history.iterdir():
                    for pattern in patterns:
                        match = pattern.fullmatch(existing.name)
                        if match:
                            suffix = max(suffix, int(match.group(1) or 0) + 1)
        candidates = {
            name: directory
            / add_output_label(name if literal_names else artifact_name(name, suffix), output_label)
            for name in names
        }
        if (
            exact
            and any(database_generation(path.name) is not None for path in candidates.values())
            and any(database_generation(path.name) == suffix for path in directory.iterdir())
        ):
            # A renamed database must not claim a version occupied by an old
            # producer, a different extension, or another spelling of the number.
            raise FileExistsError(f"Output generation {suffix} already exists in {directory}")
        while any(os.path.lexists(path) for path in candidates.values()):
            if exact:
                raise FileExistsError(f"Output generation {suffix} already exists in {directory}")
            suffix += 1
            candidates = {
                name: directory / add_output_label(artifact_name(name, suffix), output_label)
                for name in names
            }

        staged: dict[str, tuple[Path, tuple[int, int]]] = {}
        published: list[tuple[Path, tuple[int, int]]] = []
        committed = False
        try:
            for name in names:
                with tempfile.NamedTemporaryFile(
                    mode="w+b",
                    prefix=".hm-publish-",
                    suffix=".partial",
                    dir=directory,
                    delete=False,
                ) as output:
                    path = Path(output.name)
                    staged[name] = (path, _identity(path))
                    _copy_complete(Path(sources[name]), output, name)
            ordered = sorted(names, key=lambda name: (_is_discovery_marker(name), name))
            for name in ordered:
                if _is_discovery_marker(name):
                    _sync_directory(directory)
                stage, identity = staged[name]
                destination = candidates[name]
                try:
                    os.link(stage, destination, follow_symlinks=False)
                except OSError as link_error:
                    # NFS can report an error after committing the link. Only
                    # accept that result when it names this exact staged inode.
                    try:
                        linked_identity = _identity(destination)
                    except FileNotFoundError:
                        raise link_error
                    if linked_identity != identity:
                        raise
                published.append((destination, identity))
            _sync_directory(directory)
            committed = True
        finally:
            actions = []
            if not committed:
                # Discovery markers are linked last, so rollback removes them first.
                actions.extend(
                    (
                        f"rollback {path}",
                        lambda path=path, identity=identity: _remove_owned(path, identity),
                    )
                    for path, identity in reversed(published)
                )
            actions.extend(
                (
                    f"staging cleanup {path}",
                    lambda path=path, identity=identity: _remove_owned(path, identity),
                )
                for path, identity in staged.values()
            )
            actions.append(
                (f"sync publication directory {directory}", lambda: _sync_directory(directory))
            )
            finalize_resources(actions, primary_error=sys.exc_info()[1])
        receipt = os.environ.get("HM_BACKEND_PUBLICATION_FILE")
        if receipt:
            import json

            from hmlib.ui.workspace.files import write_json

            path = Path(receipt)
            if web_program:
                from hmlib.ui.hstream_web import read_publications

                expected = (
                    Path(os.environ["HM_WEB_PROGRAM_REQUEST"]).parent
                    / "work/hockeymon-session/publication.json"
                )
                if path != expected:
                    raise ValueError("Web publication journal escaped its private session")
                records = read_publications(Path(os.environ["HM_WEB_PROGRAM_REQUEST"]).parent)
            else:
                records = json.loads(path.read_text()) if path.exists() else []
            additions = [
                {
                    "name": name,
                    "path": str(target.resolve()),
                    "version": suffix,
                    **({"kind": kinds[name]} if name in kinds else {}),
                }
                for name, target in candidates.items()
            ]
            if web_program:
                from hmlib.ui.hstream_web import _write_json, publication_records

                expected_receipt = (
                    Path(os.environ["HM_WEB_PROGRAM_REQUEST"]).parent
                    / "work/hockeymon-session/publication.json"
                )
                if path != expected_receipt:
                    raise ValueError("Web publication journal escaped its private session")
                records.extend(publication_records(additions))
                _write_json(path, records)
            else:
                records.extend(additions)
                write_json(path, records)
        return PublishedArtifacts(suffix, candidates)
    finally:
        os.close(lock_fd)
