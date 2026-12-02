"""Whole prompts against Google's own model-card code, and 200 real cells. Needs the Hub."""

from decimal import Decimal
from pathlib import Path

import pytest

from cellgemma_kit.assets import default_source
from cellgemma_kit.assets.controls import ControlStore
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.perturbations import GeneKnockdown, Perturbation, SmallMolecule
from cellgemma_kit.prompt import build_prompt, ranked_gene_sentence, wrap_chat

pytestmark = pytest.mark.network

GOLDEN = Path(__file__).parent / "fixtures" / "golden"

# The Tahoe example in the model card, verbatim.
_PANOBINOSTAT = SmallMolecule(
    "Panobinostat",
    smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    concentration=Decimal("0.5"),
)
_CASES: dict[str, tuple[str, Perturbation, int]] = {
    "k562_myc": ("k562", GeneKnockdown("MYC"), 0),
    "tahoe_panobinostat_cell0": ("tahoe", _PANOBINOSTAT, 0),
    "tahoe_panobinostat_cell1": ("tahoe", _PANOBINOSTAT, 1),
}


@pytest.fixture(scope="module")
def contexts() -> dict[str, DecoderContext]:
    source = default_source()
    return {name: load_context(name, source=source) for name in ("k562", "tahoe")}


@pytest.mark.parametrize("case", list(_CASES))
def test_build_prompt_reproduces_the_captured_golden(
    case: str, contexts: dict[str, DecoderContext]
) -> None:
    decoder, perturbation, index = _CASES[case]
    ctx = contexts[decoder]
    prompt = build_prompt(ctx.control(index), perturbation, ctx)
    expected = (GOLDEN / f"prompt_{case}.txt").read_text(encoding="utf-8")
    assert prompt.body == expected
    assert prompt.wrapped == wrap_chat(expected)
    assert prompt.validated is True


@pytest.mark.parametrize("decoder", ["k562", "tahoe"])
def test_source_sentence_matches_the_shipped_one_for_every_bundled_cell(
    decoder: str, contexts: dict[str, DecoderContext]
) -> None:
    ctx = contexts[decoder]
    store = ControlStore.open(default_source())
    assert ctx.n_controls == 100
    for i in range(ctx.n_controls):
        sentence, _ = ranked_gene_sentence(ctx.control(i).expression, ctx.genes)
        assert sentence == store.prompt_sentence(decoder, i), f"{decoder} cell {i}"
