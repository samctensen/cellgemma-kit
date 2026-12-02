"""Where the library's assets come from: the Hub, or a local directory laid out like it."""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from cellgemma_kit.assets.hub import HubSource
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.registry import DECODERS, get_decoder

__all__ = ["AssetSource", "HubSource", "LocalDirSource", "default_source", "warm"]

_DECODER_FILES = ("config.json", "mean_delta_global.json", "model.safetensors")


class AssetSource(Protocol):
    """Resolves a repo-relative filename to a readable local file."""

    @property
    def repo(self) -> str: ...

    @property
    def revision(self) -> str: ...

    def path(self, filename: str) -> Path:
        """Return the local file, or raise ``AssetNotFoundError`` naming ``filename``."""
        ...


def default_source() -> AssetSource:
    """The pinned Hub repo, unless ``CELLGEMMA_KIT_REPO`` or ``..._REVISION`` override it."""
    repo = os.environ.get("CELLGEMMA_KIT_REPO") or DEFAULT_REPO
    revision = os.environ.get("CELLGEMMA_KIT_REVISION") or DEFAULT_REVISION
    return HubSource(repo=repo, revision=revision)


def warm(
    decoders: str | Iterable[str] | None = None,
    *,
    kg: bool = True,
    source: AssetSource | None = None,
) -> tuple[Path, ...]:
    """Pre-fetch assets so a GPU box or CI image need not fetch on first request.

    ``decoders`` of ``None`` means all thirteen. Fetches each decoder's three small
    files, ``controls_sample.json`` if any chosen decoder bundles controls, and
    ``kg_sentences.json`` when ``kg``. Returns the local paths, in fetch order.
    """
    if decoders is None:
        names = sorted(DECODERS)
    elif isinstance(decoders, str):
        names = [decoders]
    else:
        names = sorted(set(decoders))
    specs = [get_decoder(name) for name in names]  # validate everything before any download
    src = source if source is not None else default_source()
    wanted = [f"decoders/{s.name}/{f}" for s in specs for f in _DECODER_FILES]
    if any(s.has_bundled_controls for s in specs):
        wanted.append("controls_sample.json")
    if kg:
        wanted.append("kg_sentences.json")
    return tuple(src.path(filename) for filename in wanted)
