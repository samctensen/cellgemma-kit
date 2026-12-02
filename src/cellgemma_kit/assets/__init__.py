"""Where the library's assets come from: the Hub, or a local directory laid out like it."""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.registry import DECODERS, get_decoder

if TYPE_CHECKING:
    from cellgemma_kit.assets.hub import HubSource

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


def __getattr__(name: str) -> object:
    """Load ``HubSource`` on first use: importing it pulls in ``huggingface_hub`` and its HTTP
    client, which ``import cellgemma_kit`` must not do."""
    if name == "HubSource":
        from cellgemma_kit.assets.hub import HubSource  # noqa: PLC0415

        return HubSource
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)


def default_source() -> AssetSource:
    """The pinned Hub repo, unless ``CELLGEMMA_KIT_REPO`` or ``..._REVISION`` override it."""
    from cellgemma_kit.assets.hub import HubSource  # noqa: PLC0415 (see __getattr__)

    repo = os.environ.get("CELLGEMMA_KIT_REPO") or DEFAULT_REPO
    revision = os.environ.get("CELLGEMMA_KIT_REVISION") or DEFAULT_REVISION
    return HubSource(repo=repo, revision=revision)


def warm(
    decoders: str | Iterable[str] | None = None,
    *,
    kg: bool = True,
    source: AssetSource | None = None,
) -> tuple[Path, ...]:
    """Pre-fetch and pre-transcode assets, so a GPU box or CI image does neither on first request.

    ``decoders`` of ``None`` means all thirteen. Fetches each decoder's three small
    files, ``controls_sample.json`` if any chosen decoder bundles controls, and
    ``kg_sentences.json`` when ``kg``; then builds the derived stores (``cells.npy`` from the
    controls, ``kg.sqlite`` from the sentences), idempotently. Returns the fetched local
    paths, in fetch order.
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
    paths = tuple(src.path(filename) for filename in wanted)
    from cellgemma_kit.assets.controls import ControlStore  # noqa: PLC0415 (they import this module)
    from cellgemma_kit.assets.kg import KGStore  # noqa: PLC0415
    if any(s.has_bundled_controls for s in specs):
        ControlStore.open(src)
    if kg:
        KGStore.open(src)
    return paths
