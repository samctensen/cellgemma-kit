import importlib
import re
import sys
import warnings
from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
import pytest

from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.decoder import decode
from cellgemma_kit.errors import CellGemmaKitWarning
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.parse import parse_response
from cellgemma_kit.perturbations import GeneKnockdown, Perturbation, SmallMolecule
from cellgemma_kit.prediction import Prediction
from cellgemma_kit.profile import CellProfile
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


# --- fixtures for the AnnData adapter (real anndata; nothing here is a stub) ----------------

# anndata 0.13 on pandas 3 warns about a pandas option on every AnnData construction. That is
# anndata's to fix; the filter is this one message, so any other warning still fails a test.
_ANNDATA_PANDAS_NOISE = re.escape("The 'future.infer_string' option is deprecated")


# anndata's matrix and frame attributes are unions pyright cannot narrow, so the adapter's tests
# treat an AnnData as untyped and check behaviour by value.
AData: TypeAlias = Any


def make_adata(**kwargs: Any) -> AData:  # noqa: ANN401
    """``anndata.AnnData(**kwargs)`` with the one known third-party warning muted."""
    anndata = importlib.import_module("anndata")  # only the tests that need it pay for it
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_ANNDATA_PANDAS_NOISE)
        return anndata.AnnData(**kwargs)


def _frame(data: Any = None, **kwargs: Any) -> AData:  # noqa: ANN401
    return importlib.import_module("pandas").DataFrame(data, **kwargs)


_PANEL_ONLY = ("NOTINPANEL1", "NOTINPANEL2")


def _tiny_counts() -> np.ndarray[Any, Any]:
    """Three cells over the 30 mini genes plus two the decoder does not know. Cells differ."""
    rng = np.random.default_rng(7)
    rates = np.array([[6.0] * 15 + [1.0] * 15 + [3.0, 3.0], [1.0] * 15 + [6.0] * 15 + [0.5, 0.5],
                      [2.0] * 30 + [9.0, 0.0]])  # fmt: skip
    return rng.poisson(rates).astype(np.float32)


@pytest.fixture
def tiny_adata(mini_ctx: DecoderContext) -> AData:
    """3 cells of raw counts; ``var_names`` are the mini panel's symbols plus two strangers."""
    names = [*mini_ctx.genes.symbols, *_PANEL_ONLY]
    return make_adata(
        X=_tiny_counts(),
        obs=_frame(index=["c0", "c1", "c2"]),
        var=_frame(index=names),
    )


@pytest.fixture
def tiny_adata_with_ids(mini_ctx: DecoderContext) -> AData:
    """The same counts, but ``var_names`` are Ensembl-style ids and symbols sit in ``symbol``.

    A few symbols are mixed-case on purpose: real ``var`` columns are rarely upper-cased.
    """
    symbols = [s.capitalize() if i % 4 == 0 else s for i, s in enumerate(mini_ctx.genes.symbols)]
    symbols += list(_PANEL_ONLY)
    ids = [f"ENSG{i:011d}" for i in range(len(symbols))]
    return make_adata(
        X=_tiny_counts(),
        obs=_frame(index=["c0", "c1", "c2"]),
        var=_frame({"symbol": symbols}, index=ids),
    )


def _prediction(
    ctx: DecoderContext, perturbation: Perturbation, text: str, tag: str | None, control: int = 0
) -> Prediction:
    prompt = build_prompt(ctx.control(control), perturbation, ctx, kg=_StubKG())
    response = parse_response(text, ctx.genes, finish_reason="stop")
    return decode(response, prompt, ctx, runner="fake", tag=tag)


@pytest.fixture
def two_predictions(mini_ctx: DecoderContext) -> list[Prediction]:
    """Two real predictions on one gene list: different controls and perturbations, one tagged."""
    return [
        _prediction(mini_ctx, GeneKnockdown("MYC"), "+MYC -TP53 +EP300", "first"),
        _prediction(mini_ctx, GeneKnockdown("TP53"), "-MYC +TP53", None, control=1),
    ]


@pytest.fixture
def mixed_predictions(
    two_predictions: list[Prediction], mini_source: LocalDirSource
) -> list[Prediction]:
    """One k562 prediction and one from ``sciplex``, whose gene list is another fingerprint."""
    other = load_context("sciplex", source=mini_source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellGemmaKitWarning)  # a user baseline always warns
        baseline = CellProfile.from_mapping(dict.fromkeys(other.genes.symbols, 1.0), other.genes)
    prompt = build_prompt(baseline, _a_drug(), other, kg=_StubKG())
    response = parse_response("+MYC -TP53", other.genes, finish_reason="stop")
    return [two_predictions[0], decode(response, prompt, other, runner="fake")]


@pytest.fixture
def no_anndata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import anndata`` fail as if the extra were absent, whether or not it is installed.

    A ``None`` entry in ``sys.modules`` is how the import system records a blocked import: every
    ``import anndata`` raises ``ImportError`` and nothing is uninstalled.
    """
    monkeypatch.setitem(sys.modules, "anndata", None)
