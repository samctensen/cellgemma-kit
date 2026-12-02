import dataclasses
import inspect
import warnings

import numpy as np
import pytest

from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    ProfileCoverageError,
    ProfileDuplicateGeneError,
    ProfileScaleError,
    ProfileShapeError,
    ProfileSparseError,
    ProfileValueError,
)
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.profile import MIN_EXPRESSED_GENES, CellProfile
from mini_repo import MINI_DECODER_GENES

USER_WARNING = "normalis"


@pytest.fixture
def small_index() -> GeneIndex:
    return GeneIndex.from_symbols(["TP53", "MYC", "EP300", "BRCA1"])


@pytest.fixture
def big_index() -> GeneIndex:
    return GeneIndex.from_symbols(["MYC", *(f"G{i:04d}" for i in range(999))])


def _user(values: dict[str, float], genes: GeneIndex, **kw: object) -> CellProfile:
    with pytest.warns(CellGemmaKitWarning, match=USER_WARNING):
        return CellProfile.from_mapping(values, genes, **kw)  # type: ignore[arg-type]


def test_from_mapping_aligns_to_the_index_and_zero_fills(small_index: GeneIndex) -> None:
    p = _user({"myc": 2.0}, small_index, min_coverage=0.0)
    assert p.expression[small_index.position("MYC")] == 2.0
    assert p.expression.sum() == 2.0
    assert p.expression.dtype == np.float32
    assert p.origin == "user"
    assert p.genes is small_index


def test_alignment_follows_each_decoders_own_panel() -> None:
    for decoder, panel in MINI_DECODER_GENES.items():
        genes = GeneIndex.from_symbols(panel)
        p = _user({panel[-1].lower(): 3.0, panel[0]: 1.0}, genes, min_coverage=0.0)
        assert p.expression.shape == (len(panel),), decoder
        assert p.expression[0] == 1.0
        assert p.expression[len(panel) - 1] == 3.0


def test_from_vector_aligns_symbols_to_the_index(small_index: GeneIndex) -> None:
    with pytest.warns(CellGemmaKitWarning, match=USER_WARNING):
        p = CellProfile.from_vector([1.5, 2.5], ["brca1", "tp53"], small_index, min_coverage=0.0)
    assert list(p.expression) == [2.5, 0.0, 0.0, 1.5]


def test_label_is_kept_and_optional(small_index: GeneIndex) -> None:
    assert _user({"MYC": 1.0}, small_index, min_coverage=0.0).label is None
    labelled = _user({"MYC": 1.0}, small_index, min_coverage=0.0, label="GGGACCTGTCATGGCC-1")
    assert labelled.label == "GGGACCTGTCATGGCC-1"


def test_from_mapping_rejects_case_colliding_duplicates(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileDuplicateGeneError) as info:
        CellProfile.from_mapping({"Myc": 1.0, "MYC": 5.0}, small_index)
    assert info.value.symbol == "MYC"
    assert set(info.value.raw) == {"Myc", "MYC"}


def test_from_vector_rejects_duplicates_in_either_order(small_index: GeneIndex) -> None:
    for symbols in (["MYC", "myc"], ["myc", "MYC"]):
        with pytest.raises(ProfileDuplicateGeneError) as info:
            CellProfile.from_vector([1.0, 5.0], symbols, small_index, min_coverage=0.0)
        assert info.value.symbol == "MYC"


def test_collision_is_detected_even_for_genes_outside_the_index(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileDuplicateGeneError) as info:
        CellProfile.from_mapping({"Zzz": 1.0, "ZZZ": 2.0, "MYC": 1.0}, small_index)
    assert info.value.symbol == "ZZZ"


def test_from_vector_length_mismatch_raises(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileShapeError) as info:
        CellProfile.from_vector([1.0, 2.0, 3.0], ["MYC", "TP53"], small_index, min_coverage=0.0)
    assert (info.value.expression, info.value.expected) == (3, 2)


def test_coverage_is_computed_before_zero_filling(small_index: GeneIndex) -> None:
    # Two of four genes supplied; one of those is an explicit zero. Coverage counts supplied.
    p = _user({"MYC": 1.0, "TP53": 0.0}, small_index, min_coverage=0.0)
    assert p.coverage == 0.5
    assert int((p.expression != 0).sum()) == 1


def test_genes_outside_the_index_do_not_count_towards_coverage(small_index: GeneIndex) -> None:
    p = _user({"MYC": 1.0, "NOT_IN_PANEL": 4.0}, small_index, min_coverage=0.0)
    assert p.coverage == 0.25


def test_coverage_below_threshold_raises_naming_the_fraction(big_index: GeneIndex) -> None:
    with pytest.raises(ProfileCoverageError) as info:
        CellProfile.from_mapping({"MYC": 1.0}, big_index, min_coverage=0.8)
    assert info.value.min_coverage == 0.8
    assert info.value.supplied == 1
    assert info.value.total == 1000
    assert "0.8" in str(info.value)


def test_coverage_at_exactly_the_threshold_passes(small_index: GeneIndex) -> None:
    p = _user({"MYC": 1.0, "TP53": 2.0}, small_index, min_coverage=0.5)
    assert p.coverage == 0.5


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_non_finite_or_negative_values_raise(small_index: GeneIndex, bad: float) -> None:
    with pytest.raises(ProfileValueError) as info:
        CellProfile.from_mapping({"MYC": bad, "TP53": 1.0}, small_index, min_coverage=0.0)
    assert info.value.symbols == ("MYC",)


def test_values_beyond_float32_range_raise(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileValueError) as info:
        CellProfile.from_mapping({"MYC": 1e300}, small_index, min_coverage=0.0)
    assert info.value.symbols == ("MYC",)


def test_huge_ints_raise_a_typed_error(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileValueError) as info:
        CellProfile.from_mapping({"MYC": 10**400}, small_index, min_coverage=0.0)
    assert info.value.symbols == ("MYC",)
    assert info.value.reason == "not numeric"


def _line() -> int:
    """Line number of the call to this helper; the call under test goes two lines below."""
    return inspect.stack()[1].lineno


def test_user_warning_is_pinned_to_the_callers_line_when_constructed_directly(
    small_index: GeneIndex,
) -> None:
    expected = _line() + 2
    with pytest.warns(CellGemmaKitWarning) as record:
        CellProfile(small_index, np.ones(4, np.float32), "user", 1.0)
    assert [(w.filename, w.lineno) for w in record] == [(__file__, expected)]


def test_user_warning_is_pinned_to_the_callers_line_from_from_mapping(
    small_index: GeneIndex,
) -> None:
    expected = _line() + 2
    with pytest.warns(CellGemmaKitWarning) as record:
        CellProfile.from_mapping({"MYC": 1.0}, small_index, min_coverage=0.0)
    assert [(w.filename, w.lineno) for w in record] == [(__file__, expected)]


def test_user_warning_is_pinned_to_the_callers_line_from_from_vector(
    small_index: GeneIndex,
) -> None:
    expected = _line() + 2
    with pytest.warns(CellGemmaKitWarning) as record:
        CellProfile.from_vector([1.0], ["MYC"], small_index, min_coverage=0.0)
    assert [(w.filename, w.lineno) for w in record] == [(__file__, expected)]


def test_public_constructor_has_no_warning_plumbing() -> None:
    assert "stacklevel" not in inspect.signature(CellProfile).parameters
    assert "warn_stacklevel" not in inspect.signature(CellProfile).parameters


def test_non_numeric_values_raise(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileValueError):
        CellProfile.from_mapping({"MYC": "high"}, small_index, min_coverage=0.0)  # type: ignore[dict-item]


def test_values_that_look_like_raw_counts_raise(big_index: GeneIndex) -> None:
    counts = {g: float(i * 7 % 500) for i, g in enumerate(big_index.symbols)}
    with pytest.raises(ProfileScaleError) as info:
        CellProfile.from_mapping(counts, big_index)
    assert info.value.maximum == 499.0
    assert "counts" in str(info.value)


def test_normalised_but_unlogged_values_also_raise(big_index: GeneIndex) -> None:
    # CP10k floats: non-integral, so an integrality test alone would let them through.
    values = {g: 1.0 + (i % 50) * 3.7 + 0.31 for i, g in enumerate(big_index.symbols)}
    with pytest.raises(ProfileScaleError):
        CellProfile.from_mapping(values, big_index)


def test_scale_boundary_is_inclusive_of_the_ceiling(big_index: GeneIndex) -> None:
    ceiling = 15.0
    base = dict.fromkeys(big_index.symbols, 1.0)
    ok = _user({**base, "MYC": ceiling}, big_index)
    assert ok.expression.max() == ceiling
    with pytest.raises(ProfileScaleError):
        CellProfile.from_mapping({**base, "MYC": ceiling + 0.01}, big_index)


def test_sparse_small_integer_log1p_profile_is_not_mistaken_for_counts(
    big_index: GeneIndex,
) -> None:
    values = {g: float(i % 4) for i, g in enumerate(big_index.symbols)}
    p = _user(values, big_index)
    assert p.expression.max() == 3.0


def test_too_few_expressed_genes_raises(big_index: GeneIndex) -> None:
    with pytest.raises(ProfileSparseError) as info:
        CellProfile.from_mapping(
            dict.fromkeys(big_index.symbols[:5], 1.0), big_index, min_coverage=0.0
        )
    assert (info.value.expressed, info.value.required) == (5, MIN_EXPRESSED_GENES)
    assert "200" in str(info.value)


def test_expressed_floor_is_met_exactly_at_the_minimum(big_index: GeneIndex) -> None:
    syms = big_index.symbols
    values = dict.fromkeys(syms[:MIN_EXPRESSED_GENES], 1.0)
    assert _user(values, big_index, min_coverage=0.0).expression.sum() == MIN_EXPRESSED_GENES
    with pytest.raises(ProfileSparseError):
        CellProfile.from_mapping(
            dict.fromkeys(syms[: MIN_EXPRESSED_GENES - 1], 1.0), big_index, min_coverage=0.0
        )


def test_all_zero_profile_is_rejected_even_on_a_small_panel(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileSparseError) as info:
        CellProfile.from_mapping({"MYC": 0.0}, small_index, min_coverage=0.0)
    assert (info.value.expressed, info.value.required) == (0, 1)


def test_direct_construction_is_validated_too(small_index: GeneIndex) -> None:
    with pytest.raises(ProfileShapeError):
        CellProfile(small_index, np.ones(3, np.float32), "bundled_control", 1.0)
    with pytest.raises(ProfileValueError):
        CellProfile(small_index, np.array([1, -1, 1, 1], np.float32), "bundled_control", 1.0)
    with pytest.raises(ProfileScaleError):
        CellProfile(small_index, np.full(4, 99, np.float32), "bundled_control", 1.0)


def test_bundled_origin_skips_the_user_warning(small_index: GeneIndex) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = CellProfile(small_index, np.ones(len(small_index), np.float32), "bundled_control", 1.0)
    assert p.origin == "bundled_control"


def test_user_origin_warns_about_normalisation(small_index: GeneIndex) -> None:
    with pytest.warns(CellGemmaKitWarning, match=USER_WARNING):
        CellProfile(small_index, np.ones(4, np.float32), "user", 1.0)


def test_failed_validation_does_not_also_warn(small_index: GeneIndex) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning here would surface as the wrong exception
        with pytest.raises(ProfileValueError):
            CellProfile.from_mapping({"MYC": -1.0}, small_index, min_coverage=0.0)


def test_unknown_origin_is_a_programming_error(small_index: GeneIndex) -> None:
    with pytest.raises(ValueError, match="origin"):
        CellProfile(small_index, np.ones(4, np.float32), "other", 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_min_coverage_outside_unit_interval_is_a_programming_error(
    small_index: GeneIndex, bad: float
) -> None:
    with pytest.raises(ValueError, match="min_coverage"):
        CellProfile.from_mapping({"MYC": 1.0}, small_index, min_coverage=bad)


def test_profile_does_not_alias_or_expose_mutable_input(small_index: GeneIndex) -> None:
    source = np.array([1, 2, 3, 4], np.float64)  # float64, so the float32 narrowing must copy
    p = CellProfile(small_index, source, "bundled_control", 1.0)
    source[0] = 9.0
    assert p.expression[0] == 1.0
    assert p.expression.dtype == np.float32
    with pytest.raises(ValueError, match="read-only"):
        p.expression[0] = 5.0


def test_profile_is_frozen(small_index: GeneIndex) -> None:
    p = CellProfile(small_index, np.ones(4, np.float32), "bundled_control", 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.label = "x"  # type: ignore[misc]
