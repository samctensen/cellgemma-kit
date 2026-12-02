from collections.abc import Callable

import pytest

from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.perturbations import GeneKnockdown, Perturbation, SmallMolecule
from cellgemma_kit.prompt import Prompt, build_prompt
from mini_repo import MINI_REPO_DIR


@pytest.fixture(scope="session")
def mini_source() -> LocalDirSource:
    """The committed offline mini repo; no network, no generation step."""
    return LocalDirSource(MINI_REPO_DIR, revision="mini")


# --- fixtures for the decode tests (additive; test_prompt.py keeps its own copies) --------


class _StubKG:
    def sentence(self, gene: str) -> str:
        return f"{gene} is a gene."


@pytest.fixture
def small_index() -> GeneIndex:
    return GeneIndex.from_symbols(["MYC", "TP53", "EGFR", "BRCA1"])


@pytest.fixture
def mini_ctx(mini_source: LocalDirSource) -> DecoderContext:
    return load_context("k562", source=mini_source)


@pytest.fixture
def mini_ctx_sm(mini_source: LocalDirSource) -> DecoderContext:
    """A small-molecule decoder that shares k562's gene list in the mini repo."""
    return load_context("tahoe", source=mini_source)


@pytest.fixture
def a_prompt() -> Callable[[DecoderContext], Prompt]:
    """A real, sealed prompt for ``ctx`` on its first bundled control, with no KG download."""

    def make(ctx: DecoderContext) -> Prompt:
        perturbation: Perturbation = (
            GeneKnockdown("MYC") if "genetic" in ctx.spec.modalities else _a_drug()
        )
        return build_prompt(ctx.control(0), perturbation, ctx, kg=_StubKG())

    return make


def _a_drug() -> SmallMolecule:
    return SmallMolecule("Panobinostat", smiles="CC(=O)N", concentration="0.5")
