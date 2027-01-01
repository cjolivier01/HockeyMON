from __future__ import annotations

import os
import sys
from pathlib import Path

# A bare pytest loads this file before it imports a test. ONNX Runtime's Python package starts an
# event client of Microsoft's when it is imported, unless this reads 1 by then, and a test can
# import it, or kornia, mmcv or a package built on mmcv, which import it, before anything of hmlib
# (AGENTS.md, "Security & Configuration Tips").
os.environ["ORT_DISABLE_TELEMETRY"] = "1"


def _ensure_repo_root_on_path() -> None:
    repo_root = Path(__file__).resolve().parent
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


_ensure_repo_root_on_path()
