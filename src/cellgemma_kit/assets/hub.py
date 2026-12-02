"""The Hugging Face Hub source. Fetches one named file at a time, never a whole snapshot."""

import warnings
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from cellgemma_kit.assets.local import check_relative
from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.errors import AssetNotFoundError, AssetRepoError, CellGemmaKitWarning

_warned_revisions: set[str] = set()


@dataclass(frozen=True, slots=True)
class HubSource:
    """Per-file ``hf_hub_download`` from ``repo`` at an exact ``revision``."""

    repo: str = DEFAULT_REPO
    revision: str = DEFAULT_REVISION

    def __post_init__(self) -> None:
        if self.revision != DEFAULT_REVISION and self.revision not in _warned_revisions:
            _warned_revisions.add(self.revision)
            warnings.warn(
                f"Using revision {self.revision!r} instead of the pinned {DEFAULT_REVISION!r}. "
                "Prompts and decoders were validated against the pinned revision only.",
                CellGemmaKitWarning,
                stacklevel=3,
            )

    def path(self, filename: str) -> Path:
        check_relative(filename)
        try:
            return Path(hf_hub_download(self.repo, filename, revision=self.revision))
        except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError) as exc:
            message = (
                f"Cannot fetch {filename!r}: repo {self.repo!r} at revision {self.revision!r} "
                f"was not found or is gated ({type(exc).__name__}). The default revision is "
                f"pinned to {DEFAULT_REPO}, so overriding only CELLGEMMA_KIT_REPO fails; set "
                f"CELLGEMMA_KIT_REPO and CELLGEMMA_KIT_REVISION together, and check both."
            )
            raise AssetRepoError(message) from exc
        except (EntryNotFoundError, LocalEntryNotFoundError, OfflineModeIsEnabled) as exc:
            message = (
                f"{filename!r} is not available from {self.repo}@{self.revision} "
                f"(missing from the repository, or offline and not cached)"
            )
            raise AssetNotFoundError(message) from exc
