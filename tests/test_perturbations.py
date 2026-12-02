import dataclasses
from decimal import Decimal

import pytest

from cellgemma_kit.errors import (
    EmptyGeneSymbolError,
    InternalWhitespaceError,
    PerturbationFormatError,
)
from cellgemma_kit.perturbations import (
    Clinical,
    Combination,
    Cytokine,
    GeneActivation,
    GeneKnockdown,
    RawPerturbation,
    SmallMolecule,
    contains_raw,
    modalities_of,
)


def _drug(**overrides: object) -> SmallMolecule:
    fields: dict[str, object] = {"name": "P", "smiles": "CC", "concentration": "1"}
    fields.update(overrides)
    return SmallMolecule(**fields)  # type: ignore[arg-type]


def test_small_molecule_rejects_float_concentration() -> None:
    with pytest.raises(TypeError, match="Decimal"):
        SmallMolecule("Panobinostat", smiles="CC", concentration=0.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [1, True, None, [Decimal(1)]])
def test_small_molecule_rejects_every_non_decimal_non_str_concentration(bad: object) -> None:
    with pytest.raises(TypeError, match="Decimal"):
        _drug(concentration=bad)


def test_small_molecule_accepts_decimal_and_str() -> None:
    assert SmallMolecule("P", smiles="CC", concentration=Decimal("0.5")).concentration == Decimal(
        "0.5"
    )
    assert _drug(concentration="0.5").concentration == "0.5"


@pytest.mark.parametrize("bad", ["", " 1", "1 ", "1_0", "abc", "1e3", "-1", "NaN", "٣"])
def test_str_concentration_must_be_a_plain_decimal(bad: str) -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(concentration=bad)


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("Infinity"), Decimal(-1)])
def test_decimal_concentration_must_be_finite_and_non_negative(bad: Decimal) -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(concentration=bad)


@pytest.mark.parametrize("field", ["name", "smiles"])
def test_newline_in_any_field_is_rejected(field: str) -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(**{field: "a\nb"})


@pytest.mark.parametrize("sep", ["\r", "\x0b", "\x0c", "\x85", "\u2028", "\u2029", "\x00", "\t"])
def test_every_line_break_or_control_char_is_rejected(sep: str) -> None:
    with pytest.raises(PerturbationFormatError):
        Clinical(treatment=f"a{sep}b")


@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_free_text_is_rejected(empty: str) -> None:
    with pytest.raises(PerturbationFormatError):
        Clinical(treatment=empty)
    with pytest.raises(PerturbationFormatError):
        _drug(name=empty)
    with pytest.raises(PerturbationFormatError):
        RawPerturbation(text=empty, modality="clinical")


@pytest.mark.parametrize(
    "bad", ["Source:", "Target:", "Mean Global prediction:", "<bos>", "<eos>", "<turn|>", "<|turn>"]
)
def test_reserved_markers_are_rejected_anywhere_in_a_field(bad: str) -> None:
    with pytest.raises(PerturbationFormatError):
        Clinical(treatment=f"pembrolizumab {bad}")
    with pytest.raises(PerturbationFormatError):
        _drug(name=f"{bad} x")
    with pytest.raises(PerturbationFormatError):
        RawPerturbation(text=f"x{bad}y", modality="clinical")


def test_non_ascii_names_are_allowed_unchanged() -> None:
    # Escapes: gamma U+03B3, beta U+03B2, en dash U+2013 (the literal glyphs trip RUF001).
    gamma, beta, dash = "\u03b3", "\u03b2", "\u2013"
    assert Clinical(treatment=f"IFN-{gamma} therapy").treatment == f"IFN-{gamma} therapy"
    assert _drug(name=f"TGF-{beta} inhibitor").name == f"TGF-{beta} inhibitor"
    assert Clinical(treatment=f"a{dash}b").treatment.encode() == f"a{dash}b".encode()
    assert RawPerturbation(text=f"IFN-{gamma}", modality="cytokine").text == f"IFN-{gamma}"
    assert not f"IFN-{gamma}".isascii()


def test_non_str_free_text_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="str"):
        Clinical(treatment=5)  # type: ignore[arg-type]


def test_smiles_must_have_balanced_brackets_and_no_whitespace() -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(smiles="C(C")
    with pytest.raises(PerturbationFormatError):
        _drug(smiles="C C")


@pytest.mark.parametrize("bad", ["C)C(", "C[C", "C]C", "[C(])", "", "C(C]"])
def test_smiles_brackets_must_nest_properly(bad: str) -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(smiles=bad)


def test_smiles_with_balanced_brackets_is_accepted() -> None:
    assert _drug(smiles="C[C@H](N)C(=O)O").smiles == "C[C@H](N)C(=O)O"


def test_unit_outside_allowlist_is_rejected() -> None:
    with pytest.raises(PerturbationFormatError, match="uM"):
        _drug(unit="molar")


def test_default_unit_is_um() -> None:
    assert _drug().unit == "uM"


def test_combination_requires_two_parts_and_forbids_nesting() -> None:
    with pytest.raises(PerturbationFormatError):
        Combination((GeneKnockdown("MYC"),))
    with pytest.raises(PerturbationFormatError):
        Combination(())
    inner = Combination((GeneKnockdown("A"), GeneKnockdown("B")))
    with pytest.raises(PerturbationFormatError):
        Combination((inner, GeneKnockdown("C")))  # type: ignore[arg-type]


def test_combination_parts_must_be_perturbations() -> None:
    with pytest.raises(TypeError, match="Perturbation"):
        Combination(("MYC", "TP53"))  # type: ignore[arg-type]


def test_combination_rejects_a_bare_str_rather_than_iterating_characters() -> None:
    with pytest.raises(TypeError):
        Combination("ab")  # type: ignore[arg-type]


def test_combination_normalises_a_list_to_a_tuple() -> None:
    combo = Combination([GeneKnockdown("A"), GeneKnockdown("B")])  # type: ignore[arg-type]
    assert isinstance(combo.parts, tuple)
    hash(combo)


def test_modalities_of_combination_is_the_union() -> None:
    combo = Combination((GeneKnockdown("MYC"), _drug()))
    assert modalities_of(combo) == frozenset({"genetic", "small_molecule"})


def test_modalities_of_each_leaf() -> None:
    assert modalities_of(GeneActivation("MYC")) == frozenset({"genetic"})
    assert modalities_of(GeneKnockdown("MYC")) == frozenset({"genetic"})
    assert modalities_of(Cytokine("IFNG")) == frozenset({"cytokine"})
    assert modalities_of(Clinical("x")) == frozenset({"clinical"})
    assert modalities_of(_drug()) == frozenset({"small_molecule"})
    assert modalities_of(RawPerturbation("x", "cytokine")) == frozenset({"cytokine"})


def test_raw_perturbation_rejects_unknown_modality() -> None:
    with pytest.raises(PerturbationFormatError, match="modality"):
        RawPerturbation("x", "nonsense")  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", [GeneKnockdown, GeneActivation, Cytokine])
def test_gene_fields_are_stored_normalised(cls: type) -> None:
    assert cls(" myc ").gene == "MYC"


@pytest.mark.parametrize("cls", [GeneKnockdown, GeneActivation, Cytokine])
def test_gene_fields_reject_blank_and_internal_whitespace(cls: type) -> None:
    with pytest.raises(EmptyGeneSymbolError):
        cls("  ")
    with pytest.raises(InternalWhitespaceError):
        cls("MY C")


def test_replace_re_runs_validation() -> None:
    drug = _drug()
    with pytest.raises(PerturbationFormatError):
        dataclasses.replace(drug, name="a\nb")
    with pytest.raises(TypeError):
        dataclasses.replace(drug, concentration=0.5)
    assert dataclasses.replace(GeneKnockdown("a"), gene="b").gene == "B"


def test_instances_are_frozen_and_hashable() -> None:
    drug = _drug()
    with pytest.raises(dataclasses.FrozenInstanceError):
        drug.name = "Q"  # type: ignore[misc]
    assert hash(drug) == hash(_drug())


@pytest.mark.parametrize("bad", [Decimal("1E+2"), Decimal("1E-7"), Decimal("-0"), Decimal("0E+3")])
def test_decimal_concentration_must_render_as_a_plain_decimal(bad: Decimal) -> None:
    with pytest.raises(PerturbationFormatError):
        _drug(concentration=bad)


@pytest.mark.parametrize("ok", [Decimal(100), Decimal("0.5"), Decimal(0), Decimal("0.001")])
def test_plain_decimal_concentrations_still_accepted(ok: Decimal) -> None:
    assert _drug(concentration=ok).concentration == ok


def test_contains_raw_detects_bare_and_combined_raw() -> None:
    raw = RawPerturbation("x", "clinical")
    assert contains_raw(raw)
    assert contains_raw(Combination((GeneKnockdown("MYC"), raw)))


def test_contains_raw_is_false_for_fully_typed_perturbations() -> None:
    assert not contains_raw(GeneKnockdown("MYC"))
    assert not contains_raw(Combination((GeneKnockdown("MYC"), _drug())))


def test_contains_raw_sees_through_nesting_that_construction_forbids() -> None:
    inner = Combination((GeneKnockdown("A"), RawPerturbation("x", "clinical")))
    outer = Combination((GeneKnockdown("B"), GeneKnockdown("C")))
    object.__setattr__(outer, "parts", (inner, GeneKnockdown("D")))  # bypass the nesting ban
    assert contains_raw(outer)
