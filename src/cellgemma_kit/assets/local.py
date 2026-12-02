"""A directory laid out like the model repo: for tests, air-gapped boxes and pre-mirrored assets."""

from pathlib import Path, PurePosixPath

from cellgemma_kit.errors import AssetNotFoundError


def check_relative(filename: str) -> None:
    """Refuse empty, absolute and parent-escaping names, whichever source they go to."""
    parts = PurePosixPath(filename).parts
    if not parts or PurePosixPath(filename).is_absolute() or ".." in parts:
        message = f"{filename!r} is not a relative path inside the asset repository"
        raise AssetNotFoundError(message)


class LocalDirSource:
    """Serves files from a local directory; nothing leaves the root it was given."""

    def __init__(self, path: Path, revision: str = "local") -> None:
        root = Path(path).resolve()
        if not root.is_dir():
            message = f"asset directory {str(path)!r} does not exist or is not a directory"
            raise AssetNotFoundError(message)
        self._root = root
        self._revision = revision

    @property
    def repo(self) -> str:
        return str(self._root)

    @property
    def revision(self) -> str:
        return self._revision

    def path(self, filename: str) -> Path:
        check_relative(filename)
        candidate = (self._root / filename).resolve()
        if not candidate.is_relative_to(self._root):  # e.g. a symlink pointing outside
            message = f"{filename!r} resolves outside {self._root}"
            raise AssetNotFoundError(message)
        if not candidate.is_file():
            message = f"{filename!r} not found in {self._root}"
            raise AssetNotFoundError(message)
        return candidate
