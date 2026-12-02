"""The kit's own cache of derived, random-access artifacts: built once, swapped in atomically."""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from filelock import FileLock

from cellgemma_kit.assets import AssetSource

# Bump whenever the layout or content of any derived artifact changes, e.g. a file added to a
# directory: build_once returns an existing target untouched, so without a bump every cache
# built earlier keeps the old layout and fails later, at the accessor that needs the new file
# (this happened when controls gained cell_ids.txt). A new SCHEMA is a new directory and
# forces the rebuild.
SCHEMA = 2

_SAFE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_UNSAFE_RUN = re.compile(r"[^A-Za-z0-9._-]+")
_DIGEST_CHARS = 8
_MAX_READABLE = 100  # a path component is limited to 255 bytes; the digest keeps it unique


def _slug(raw: str) -> str:
    """One path component that cannot escape its parent and does not collide with another input."""
    if _SAFE_PART.fullmatch(raw) and ".." not in raw and len(raw) <= _MAX_READABLE:
        return raw
    cleaned = _UNSAFE_RUN.sub("--", raw).replace("..", ".")
    cleaned = cleaned[-_MAX_READABLE:].strip("-.") or "x"  # the tail is the distinctive part
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:_DIGEST_CHARS]
    return f"{cleaned}-{digest}"


def _cache_root() -> Path:
    override = os.environ.get("CELLGEMMA_KIT_CACHE")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "cellgemma-kit"


def cache_dir(source: AssetSource) -> Path:
    """Directory holding every artifact derived from ``source``; keyed by repo, revision, SCHEMA.

    Nothing is created. There is no TTL: a new revision or a new ``SCHEMA`` is a new directory.
    """
    return _cache_root() / _slug(source.repo) / _slug(source.revision) / f"v{SCHEMA}"


def build_once(
    target: Path,
    build: Callable[[Path], None],
    *,
    directory: bool = True,
) -> Path:
    """Return ``target``, building it with ``build`` if it does not exist yet.

    ``build`` receives a sibling temporary path (a fresh empty directory when ``directory``,
    otherwise a path the builder must create as a file) and fills it in. The result is moved
    into place with ``os.replace`` while a file lock on ``target`` is held, so concurrent
    callers, threads or processes alike, produce one build and the rest wait, and nobody ever
    sees a half-built ``target``. If ``build`` raises, the temporary path is removed, nothing
    is left at ``target``, and the exception propagates.
    """
    if target.exists():  # no lock traffic, and works on a read-only prebuilt cache
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(target.with_name(f"{target.name}.lock")):
        if target.exists():
            return target
        tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
        for debris in target.parent.glob(f"{target.name}.tmp-*"):
            _remove(debris)  # a crashed builder's leftovers; we hold the lock, so none is live
        try:
            if directory:
                tmp.mkdir()
            build(tmp)
            tmp.replace(target)
        except BaseException:
            _remove(tmp)
            raise
    return target


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def record_manifest(source: AssetSource, filename: str) -> None:
    """Note in ``manifest.json`` which source file (and its size) a derived artifact came from."""
    manifest = cache_dir(source) / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(manifest.with_name("manifest.json.lock")):
        data: dict[str, object] = json.loads(manifest.read_text()) if manifest.exists() else {}
        sources = data.get("sources")
        recorded: dict[str, int] = dict(sources) if isinstance(sources, dict) else {}  # pyright: ignore[reportUnknownArgumentType]
        recorded[filename] = source.path(filename).stat().st_size
        try:
            kit_version = version("cellgemma-kit")
        except PackageNotFoundError:  # running from a source tree that was never installed
            kit_version = "unknown"
        data.update(schema=SCHEMA, kit_version=kit_version, sources=recorded)
        staged = manifest.with_name(f"manifest.json.tmp-{os.getpid()}")
        staged.write_text(json.dumps(data, indent=2, sort_keys=True))
        staged.replace(manifest)
