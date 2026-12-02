"""Module-level worker for the spawn-based cross-process test (spawn must import it by name)."""

import time
from pathlib import Path

from cellgemma_kit.assets.cache import build_once


def _build(d: Path) -> None:
    with (d.parent / "calls").open("a") as f:
        f.write("1\n")
    time.sleep(0.2)
    (d / "x").write_text("ok")


def build_slowly(root: str) -> None:
    build_once(Path(root) / "t", _build)
