import dataclasses

import pytest

from cellgemma_kit.errors import (
    EmptyGeneSymbolError,
    InternalWhitespaceError,
    UnknownGeneError,
    ValidationError,
)
from cellgemma_kit.genes import GeneIndex, normalize_symbol


def test_normalize_strips_and_uppercases() -> None:
    assert normalize_symbol("  myc\n") == "MYC"


def test_position_round_trips_and_get_returns_none_for_unknown() -> None:
    idx = GeneIndex.from_symbols(["TP53", "MYC"])
    assert idx.position("myc") == 1
    assert idx.position("TP53") == 0
    assert idx.get("NOPE") is None
    assert idx.get(" tp53 ") == 0


def test_position_raises_for_unknown() -> None:
    with pytest.raises(UnknownGeneError, match="MYC"):
        GeneIndex.from_symbols(["TP53"]).position("MYC")


def test_from_symbols_rejects_duplicates_after_normalisation() -> None:
    with pytest.raises(ValidationError, match="MYC"):
        GeneIndex.from_symbols(["MYC", "Myc"])


def test_direct_construction_enforces_the_same_invariants() -> None:
    with pytest.raises(ValidationError, match="MYC"):
        GeneIndex(("MYC", "myc"))
    assert GeneIndex(("myc", "tp53")).symbols == ("MYC", "TP53")


def test_symbols_are_normalised_and_order_preserved() -> None:
    assert GeneIndex.from_symbols(iter(["b", " a", "C"])).symbols == ("B", "A", "C")


def test_len_and_contains() -> None:
    idx = GeneIndex.from_symbols(["A", "B"])
    assert len(idx) == 2
    assert "b" in idx
    assert "C" not in idx
    assert 5 not in idx


def test_fingerprint_is_order_sensitive_and_stable() -> None:
    a, b = GeneIndex.from_symbols(["A", "B"]), GeneIndex.from_symbols(["B", "A"])
    assert a.fingerprint != b.fingerprint
    assert a.fingerprint == GeneIndex.from_symbols(["a", "b"]).fingerprint


def test_fingerprint_is_pinned_to_a_literal() -> None:
    # sha256("A\nB\nC") = 2e70d7238a20934f7a8a145e8750ee44d6e043a7a8c9b3a1a0979d640e62af8c
    assert GeneIndex.from_symbols(["A", "B", "C"]).fingerprint == "2e70d7238a20934f"


def test_fingerprint_does_not_confuse_boundaries() -> None:
    assert (
        GeneIndex.from_symbols(["AB", "C"]).fingerprint
        != GeneIndex.from_symbols(["A", "BC"]).fingerprint
    )


@pytest.mark.parametrize("bad", ["A B", "A\nB", "A\tB", " A  B "])
def test_internal_whitespace_is_rejected(bad: str) -> None:
    with pytest.raises(InternalWhitespaceError):
        normalize_symbol(bad)
    with pytest.raises(ValidationError):
        GeneIndex.from_symbols(["TP53", bad])
    with pytest.raises(InternalWhitespaceError):
        GeneIndex((bad,))


def test_newline_symbol_cannot_alias_two_genes() -> None:
    with pytest.raises(InternalWhitespaceError):
        GeneIndex(("A\nB",))


def test_bare_string_is_rejected() -> None:
    with pytest.raises(TypeError):
        GeneIndex("TP53")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GeneIndex.from_symbols("TP53")  # type: ignore[arg-type]


def test_index_is_frozen() -> None:
    idx = GeneIndex.from_symbols(["A"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        idx.symbols = ("B",)  # type: ignore[misc]


def test_equality_follows_symbols() -> None:
    assert GeneIndex.from_symbols(["A", "B"]) == GeneIndex.from_symbols(["a", "b"])
    assert GeneIndex.from_symbols(["A", "B"]) != GeneIndex.from_symbols(["B", "A"])


def test_large_index_lookup() -> None:
    names = [f"G{i}" for i in range(20_000)]
    idx = GeneIndex.from_symbols(names)
    assert idx.position("g19999") == 19_999


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_symbols_are_rejected(blank: str) -> None:
    with pytest.raises(EmptyGeneSymbolError):
        normalize_symbol(blank)
    with pytest.raises(ValidationError):
        GeneIndex.from_symbols(["TP53", blank])
    with pytest.raises(ValidationError):
        GeneIndex((blank,))


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_lookups_are_absent_not_errors(blank: str) -> None:
    idx = GeneIndex.from_symbols(["TP53"])
    assert idx.get(blank) is None
    assert blank not in idx
    with pytest.raises(UnknownGeneError):
        idx.position(blank)
