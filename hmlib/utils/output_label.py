"""The shared artifact label spelling; the last -N always denotes a generation."""

import re
from pathlib import Path


# A label's part of a published name, between the name's stem and its number, as a pattern.
# HockeyMONStream writes `--label` for a run's own label and one dash, `-lookahead` or
# `-lookahead_label`, for a run that planned its camera (its `output_label::kPublishedPattern`).
# What reads a game's published names here takes both.
PUBLISHED_LABEL = r"(?:--[A-Za-z0-9_]+|-lookahead(?:_[A-Za-z0-9_]+)?)"


def normalize_label(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Output label must be text")
    if re.search(r"[^A-Za-z0-9 _-]", value):
        raise ValueError(
            "Output label accepts only ASCII letters, numbers, spaces, hyphens and underscores"
        )
    label = re.sub(r"[ _-]+", "_", value).strip("_")
    if len(label) > 64:
        raise ValueError("Output label must fit 64 filename characters")
    if not label and value.strip(" "):
        raise ValueError("Output label must contain a letter or number")
    return label


def add_output_label(path: str | Path, label: str) -> str | Path:
    normalized = normalize_label(label)
    if not normalized:
        return path
    source = Path(path)
    stem = re.sub(r"--[A-Za-z0-9_]+(?=-with-audio|-[0-9]+$|$)", "", source.stem)
    version = re.search(r"-[0-9]+$", stem)
    index = version.start() if version else len(stem)
    result = source.with_name(stem[:index] + "--" + normalized + stem[index:] + source.suffix)
    return result if isinstance(path, Path) else str(result)


def resolve_label(config: dict, output_label: str | None, label: str | None) -> str:
    # Explicit empty CLI text clears an inherited label.
    selected = output_label if output_label is not None else label
    if selected is None:
        selected = config["output"]["label"]
    return normalize_label(selected)
