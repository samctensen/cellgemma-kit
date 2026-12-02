import pytest

from cellgemma_kit.assets.local import LocalDirSource
from mini_repo import MINI_REPO_DIR


@pytest.fixture(scope="session")
def mini_source() -> LocalDirSource:
    """The committed offline mini repo; no network, no generation step."""
    return LocalDirSource(MINI_REPO_DIR, revision="mini")
