"""The shared artifact label spelling; the last -N always denotes a generation."""

import re
from pathlib import Path

# A label's part of a published name, as a pattern: one dash, then a word of letters, digits and
# underscores that holds a character that is not a digit, so that it is never a generation number.
# It is read only after a known stem, ahead of the number, and is optional there. HockeyMONStream
# keeps the same text as `output_label::kPublishedPattern`.
PUBLISHED_LABEL = r"(?:-[0-9]*[A-Za-z_][A-Za-z0-9_]*)"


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
    if label.isdigit():
        # Behind one dash a number is the run's generation.
        raise ValueError("Output label cannot be a number alone")
    if not label and value.strip(" "):
        raise ValueError("Output label must contain a letter or number")
    return label


def add_output_label(path: str | Path, label: str) -> str | Path:
    normalized = normalize_label(label)
    if not normalized:
        return path
    source = Path(path)
    version = re.search(r"-[0-9]+$", source.stem)
    index = version.start() if version else len(source.stem)
    head, number = source.stem[:index], source.stem[index:]
    suffix, audio = "-" + normalized, "-with-audio"
    if head.endswith(audio):
        # A step that appended `-with-audio` to a labelled name left the label ahead of it.
        base = head[: -len(audio)]
        head = base.removesuffix(suffix) + audio
    elif head.endswith(suffix):
        return path
    result = source.with_name(head + suffix + number + source.suffix)
    return result if isinstance(path, Path) else str(result)


def resolve_label(config: dict, output_label: str | None, label: str | None) -> str:
    # Explicit empty CLI text clears an inherited label.
    selected = output_label if output_label is not None else label
    if selected is None:
        selected = config["output"]["label"]
    return normalize_label(selected)
