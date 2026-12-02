import dataclasses

import pytest

from cellgemma_kit.errors import UnknownDecoderError
from cellgemma_kit.perturbations import (
    Clinical,
    Combination,
    Cytokine,
    GeneActivation,
    GeneKnockdown,
    Perturbation,
    RawPerturbation,
    SmallMolecule,
)
from cellgemma_kit.registry import DECODERS, DecoderSpec, decoders_for, get_decoder

THIRTEEN = {
    "dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000", "norman",
    "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc",
}  # fmt: skip


def _names(p: Perturbation) -> set[str]:
    return {s.name for s in decoders_for(p)}


def test_registry_has_the_thirteen_decoders() -> None:
    assert set(DECODERS) == THIRTEEN


def test_every_key_matches_its_spec_name() -> None:
    assert all(key == spec.name for key, spec in DECODERS.items())


def test_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        DECODERS["k562"] = DECODERS["tahoe"]  # type: ignore[index]


def test_only_k562_and_tahoe_have_bundled_controls() -> None:
    assert {n for n, s in DECODERS.items() if s.has_bundled_controls} == {"k562", "tahoe"}


def test_norman_is_the_only_activation_decoder() -> None:
    assert {n for n, s in DECODERS.items() if s.genetic_label == "activation"} == {"norman"}


def test_genetic_label_present_exactly_for_genetic_decoders() -> None:
    for name, spec in DECODERS.items():
        assert (spec.genetic_label is not None) == ("genetic" in spec.modalities), name
    knockdown = {n for n, s in DECODERS.items() if s.genetic_label == "knockdown"}
    assert knockdown == {"hepg2", "jurkat", "k562", "rpe1", "vcc"}


def test_cell_line_decoders_are_exactly_the_card_alias_ones() -> None:
    cell_line = {n for n, s in DECODERS.items() if s.keyed_by == "cell_line"}
    aliased = {n for n, s in DECODERS.items() if s.card_alias == "nadig/replogle"}
    assert cell_line == aliased == {"hepg2", "jurkat", "k562", "rpe1"}
    assert all(s.keyed_by == "dataset" for n, s in DECODERS.items() if n not in cell_line)
    assert all(s.card_alias is None for n, s in DECODERS.items() if n not in aliased)


def test_modality_assignment_of_every_decoder() -> None:
    expected = {
        "genetic": {"hepg2", "jurkat", "k562", "rpe1", "vcc", "norman"},
        "small_molecule": {"tahoe", "l1000", "emeraldbay", "sciplex"},
        "cytokine": {"parse", "dong"},
        "clinical": {"tisch"},
    }
    for name, spec in DECODERS.items():
        assert len(spec.modalities) == 1, name
    for modality, names in expected.items():
        assert {n for n, s in DECODERS.items() if modality in s.modalities} == names


def test_cytokine_and_clinical_split() -> None:
    assert DECODERS["parse"].modalities == DECODERS["dong"].modalities == frozenset({"cytokine"})
    assert DECODERS["tisch"].modalities == frozenset({"clinical"})


def test_every_decoder_has_a_description() -> None:
    assert all(s.description.strip() for s in DECODERS.values())


def test_get_decoder_returns_the_spec() -> None:
    assert get_decoder("k562") is DECODERS["k562"]


def test_unknown_decoder_error_suggests_close_matches() -> None:
    with pytest.raises(UnknownDecoderError, match="k562") as excinfo:
        get_decoder("k526")
    assert excinfo.value.name == "k526"
    assert "k562" in excinfo.value.suggestions


def test_unknown_decoder_error_without_close_match_lists_nothing_misleading() -> None:
    with pytest.raises(UnknownDecoderError, match="zzzzzz") as excinfo:
        get_decoder("zzzzzz")
    assert excinfo.value.suggestions == ()


def test_decoders_for_knockdown_returns_the_five_and_never_auto_picks() -> None:
    assert _names(GeneKnockdown("MYC")) == {"hepg2", "jurkat", "k562", "rpe1", "vcc"}


def test_decoders_for_activation_returns_norman_only() -> None:
    assert _names(GeneActivation("MYC")) == {"norman"}


def test_decoders_for_knockdown_excludes_norman() -> None:
    assert "norman" not in _names(GeneKnockdown("MYC"))


def test_decoders_for_other_modalities() -> None:
    drug = SmallMolecule("P", smiles="CC", concentration="1")
    assert _names(drug) == {"tahoe", "l1000", "emeraldbay", "sciplex"}
    assert _names(Cytokine("IL6")) == {"parse", "dong"}
    assert _names(Clinical("anti-PD1")) == {"tisch"}


def test_decoders_for_raw_perturbation_uses_its_declared_modality() -> None:
    assert _names(RawPerturbation("x", modality="clinical")) == {"tisch"}


def test_decoders_for_raw_genetic_returns_all_six_genetic_decoders() -> None:
    assert _names(RawPerturbation("x", modality="genetic")) == {
        "hepg2", "jurkat", "k562", "rpe1", "vcc", "norman",
    }  # fmt: skip


def test_raw_genetic_leaf_contributes_no_label_so_the_filter_still_applies() -> None:
    combo = Combination((GeneKnockdown("MYC"), RawPerturbation("x", modality="genetic")))
    assert _names(combo) == {"hepg2", "jurkat", "k562", "rpe1", "vcc"}


def test_decoders_for_mixed_combination_is_empty() -> None:
    combo = Combination((GeneKnockdown("MYC"), SmallMolecule("P", smiles="CC", concentration="1")))
    assert decoders_for(combo) == ()


def test_decoders_for_genetic_only_combination_follows_the_label() -> None:
    assert _names(Combination((GeneKnockdown("MYC"), GeneKnockdown("TP53")))) == {
        "hepg2", "jurkat", "k562", "rpe1", "vcc",
    }  # fmt: skip
    assert _names(Combination((GeneActivation("MYC"), GeneActivation("TP53")))) == {"norman"}


def test_decoders_for_knockdown_plus_activation_is_empty() -> None:
    assert decoders_for(Combination((GeneKnockdown("MYC"), GeneActivation("TP53")))) == ()


def test_decoders_for_is_deterministic_and_sorted() -> None:
    names = [s.name for s in decoders_for(GeneKnockdown("MYC"))]
    assert names == sorted(names)


def test_spec_rejects_genetic_modality_without_label() -> None:
    with pytest.raises(ValueError, match="genetic_label"):
        DecoderSpec(
            name="x", modalities=frozenset({"genetic"}), keyed_by="dataset",
            card_alias=None, description="d", has_bundled_controls=False, genetic_label=None,
        )  # fmt: skip


def test_spec_rejects_label_on_non_genetic_decoder() -> None:
    with pytest.raises(ValueError, match="genetic_label"):
        DecoderSpec(
            name="x", modalities=frozenset({"cytokine"}), keyed_by="dataset",
            card_alias=None, description="d", has_bundled_controls=False,
            genetic_label="knockdown",
        )  # fmt: skip


def test_spec_rejects_empty_modalities() -> None:
    with pytest.raises(ValueError, match="modalities"):
        DecoderSpec(
            name="x", modalities=frozenset(), keyed_by="dataset", card_alias=None,
            description="d", has_bundled_controls=False, genetic_label=None,
        )  # fmt: skip


def test_spec_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        DECODERS["k562"].name = "x"  # type: ignore[misc]
