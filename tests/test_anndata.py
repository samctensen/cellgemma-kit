"""The AnnData adapter, against the real ``anndata``; nothing here is a stub."""

import importlib
import inspect
import subprocess
import sys
import textwrap
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cellgemma_kit.anndata import predictions_to_anndata, profile_from_anndata
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    ContextMismatchError,
    MissingExtraError,
    ProfileCoverageError,
    ProfileDuplicateGeneError,
    ProfileScaleError,
    ProfileSparseError,
    ProfileTargetUnknownError,
    ProfileValueError,
)
from cellgemma_kit.prediction import Prediction
from cellgemma_kit.profile import CellProfile
from conftest import AData, make_adata

# anndata 0.13 on pandas 3 warns about a pandas option whenever it is handed a DataFrame, which
# the fixtures and some tests do. Muting that one message here leaves every other warning fatal.
# predictions_to_anndata avoids it and has a test that unmutes it.
pytestmark = pytest.mark.filterwarnings(
    "ignore:The 'future.infer_string' option is deprecated:Warning"
)

USER_DATA = pytest.warns(CellGemmaKitWarning, match="user data")


def _frame(data: Any = None, **kwargs: Any) -> AData:  # noqa: ANN401
    return importlib.import_module("pandas").DataFrame(data, **kwargs)


def _out(predictions: list[Prediction]) -> AData:
    """``predictions_to_anndata`` seen as ``Any``: pyright cannot see through anndata's unions."""
    return predictions_to_anndata(predictions)


@pytest.fixture
def bare_ctx(mini_source: LocalDirSource) -> DecoderContext:
    """A decoder with no bundled controls: no measured target, so tests choose their own."""
    return load_context("sciplex", source=mini_source)


def _adata(
    matrix: AData,
    names: list[str],
    **extra: Any,  # noqa: ANN401
) -> AData:
    n = matrix.shape[0]
    return make_adata(
        X=matrix,
        obs=_frame(index=[f"c{i}" for i in range(n)]),
        var=_frame(index=names),
        **extra,
    )


def _profile(adata: AData, ctx: DecoderContext, **kwargs: Any) -> CellProfile:  # noqa: ANN401
    """The adapter with the by-design 'user data' warning asserted rather than ignored."""
    with USER_DATA:
        return profile_from_anndata(adata, ctx, **kwargs)


# --- the signature -------------------------------------------------------------------------


def test_counts_has_no_default(tiny_adata: AData, mini_ctx: DecoderContext) -> None:
    with pytest.raises(TypeError, match="counts"):
        profile_from_anndata(tiny_adata, mini_ctx)  # pyright: ignore[reportCallIssue]
    parameter = inspect.signature(profile_from_anndata).parameters["counts"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


# --- counts=True: sum, normalise, log1p ----------------------------------------------------


def test_counts_true_is_the_hand_computed_pseudobulk(bare_ctx: DecoderContext) -> None:
    # Two cells. GAPDH 1+2=3, ACTB 0+1=1, and a gene outside the panel 6: library 10, which
    # includes the stranger. target 100 -> GAPDH log1p(30), ACTB log1p(10), the rest 0.
    names = [*bare_ctx.genes.symbols[:2], "STRANGER"]
    adata = _adata(np.array([[1, 0, 2], [2, 1, 4]], dtype=np.float32), names)
    p = _profile(adata, bare_ctx, counts=True, min_coverage=0.0, target_sum=100.0)
    expected = np.zeros(len(bare_ctx.genes), dtype=np.float32)
    expected[0], expected[1] = np.log1p(30.0), np.log1p(10.0)
    np.testing.assert_allclose(p.expression, expected, rtol=1e-6)
    assert p.origin == "user"


def test_counts_true_sums_normalises_and_log1ps(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    p = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    assert 0 < p.expression.max() < 20
    assert p.origin == "user"
    assert p.coverage == 1.0


def test_the_target_size_is_the_decoders_own_measured_one(mini_ctx: DecoderContext) -> None:
    # Every variable is a panel gene, so the profile holds the whole library and
    # sum(expm1(profile)) is the target it was normalised to: the size a bundled control sums
    # to, not a convention of the kit's (CP10k would give 10000).
    counts = np.random.default_rng(1).integers(1, 9, size=(2, len(mini_ctx.genes)))
    adata = _adata(counts.astype(np.float32), list(mini_ctx.genes.symbols))
    p = _profile(adata, mini_ctx, counts=True)
    got = float(np.expm1(p.expression.astype(np.float64)).sum())
    control = float(np.expm1(mini_ctx.control(0).expression.astype(np.float64)).sum())
    assert got == pytest.approx(control, rel=1e-4)
    assert abs(got - 10_000.0) > 1_000.0


def test_a_decoder_without_controls_has_no_knowable_target(bare_ctx: DecoderContext) -> None:
    ctx = bare_ctx
    adata = _adata(np.ones((2, len(ctx.genes)), dtype=np.float32), list(ctx.genes.symbols))
    with pytest.raises(ProfileTargetUnknownError, match="sciplex") as info:
        profile_from_anndata(adata, ctx, counts=True)
    assert info.value.decoder == "sciplex"
    # The scale of what a guess would get wrong is in the message: both measured sizes.
    assert "12142" in str(info.value)
    assert "1543" in str(info.value)
    p = _profile(adata, ctx, counts=True, target_sum=1000.0)  # the caller supplied it
    assert float(np.expm1(p.expression.astype(np.float64)).sum()) == pytest.approx(1000.0)


@pytest.mark.parametrize(
    ("ratio", "warns"),
    [
        (1.005, False),  # just inside the 1% tolerance, either side
        (0.995, False),
        (1.02, True),  # just outside it
        (0.98, True),
        (10_000.0 / 12_142.0, True),  # scanpy's usual 1e4 against k562's real 12142: 17.6% off
    ],
)
def test_a_target_sum_is_warned_about_only_beyond_one_percent_of_the_measured_one(
    tiny_adata: AData, mini_ctx: DecoderContext, ratio: float, *, warns: bool
) -> None:
    measured = float(np.expm1(mini_ctx.control(0).expression.astype(np.float64)).sum())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        profile_from_anndata(
            tiny_adata, mini_ctx, counts=True, min_coverage=0.0, target_sum=measured * ratio
        )
    differs = [w for w in caught if "differs from" in str(w.message)]
    assert bool(differs) is warns


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_a_bad_target_sum_is_refused(
    tiny_adata: AData, mini_ctx: DecoderContext, bad: float
) -> None:
    with pytest.raises(ValueError, match="target_sum"):
        profile_from_anndata(tiny_adata, mini_ctx, counts=True, target_sum=bad)


def test_target_sum_means_nothing_for_normalised_data(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    with pytest.raises(ValueError, match="counts=True"):
        profile_from_anndata(tiny_adata, mini_ctx, counts=False, target_sum=100.0)


def test_counts_that_are_not_integers_warn_that_they_may_be_normalised_twice(
    mini_ctx: DecoderContext,
) -> None:
    adata = _adata(np.full((2, 3), 0.5, dtype=np.float32), list(mini_ctx.genes.symbols[:3]))
    with USER_DATA, pytest.warns(CellGemmaKitWarning, match="non-integer"):
        profile_from_anndata(adata, mini_ctx, counts=True, min_coverage=0.0)


def test_negative_counts_are_refused_and_named(mini_ctx: DecoderContext) -> None:
    names = list(mini_ctx.genes.symbols[:3])
    adata = _adata(np.array([[1, -1, 2], [1, 0, 2]], dtype=np.float32), names)
    with pytest.raises(ProfileValueError) as info:
        profile_from_anndata(adata, mini_ctx, counts=True, min_coverage=0.0)
    assert info.value.symbols == (names[1],)


def test_a_population_with_no_counts_at_all_is_refused(mini_ctx: DecoderContext) -> None:
    adata = _adata(np.zeros((2, 3), dtype=np.float32), list(mini_ctx.genes.symbols[:3]))
    with pytest.raises(ProfileSparseError):
        profile_from_anndata(adata, mini_ctx, counts=True, min_coverage=0.0)


# --- counts=False: mean, then the profile's own range checks -------------------------------


def test_counts_false_takes_the_mean_of_the_selected_cells(mini_ctx: DecoderContext) -> None:
    names = list(mini_ctx.genes.symbols[:2])
    adata = _adata(np.array([[1.0, 0.0], [3.0, 2.0], [9.0, 9.0]], dtype=np.float32), names)
    p = _profile(
        adata, mini_ctx, counts=False, min_coverage=0.0, mask=np.array([True, True, False])
    )
    np.testing.assert_allclose(p.expression[:2], [2.0, 1.0])
    assert not p.expression[2:].any()


def test_counts_false_does_not_normalise_but_still_range_checks(mini_ctx: DecoderContext) -> None:
    # Raw counts declared as already-normalised: the profile's ceiling catches it.
    adata = _adata(np.array([[100.0, 3.0]], dtype=np.float32), list(mini_ctx.genes.symbols[:2]))
    with pytest.raises(ProfileScaleError):
        profile_from_anndata(adata, mini_ctx, counts=False, min_coverage=0.0)


# --- mask ----------------------------------------------------------------------------------


def test_mask_selects_the_pseudobulk_population(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    a = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    mask = np.array([True, False, False])
    b = _profile(tiny_adata, mini_ctx, mask=mask, counts=True, min_coverage=0.0)
    assert (a.expression != b.expression).any()
    # Independent oracle: anndata's own subsetting to that one cell, no mask at all.
    only = _profile(tiny_adata[["c0"]].copy(), mini_ctx, counts=True, min_coverage=0.0)
    np.testing.assert_array_equal(b.expression, only.expression)
    # A selection that is not a prefix of the rows, so positions and slices cannot coincide.
    middle = np.array([False, True, False])
    c = _profile(tiny_adata, mini_ctx, mask=middle, counts=True, min_coverage=0.0)
    oracle = _profile(tiny_adata[["c1"]].copy(), mini_ctx, counts=True, min_coverage=0.0)
    np.testing.assert_array_equal(c.expression, oracle.expression)


def test_a_series_mask_aligned_to_obs_names_works(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    mask = tiny_adata.obs_names.isin(["c1", "c2"])
    series = _frame({"m": mask}, index=tiny_adata.obs_names)["m"]
    a = _profile(tiny_adata, mini_ctx, mask=series, counts=True, min_coverage=0.0)
    b = _profile(tiny_adata, mini_ctx, mask=np.asarray(mask), counts=True, min_coverage=0.0)
    np.testing.assert_array_equal(a.expression, b.expression)


def test_a_series_mask_with_another_index_is_refused(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    series = _frame({"m": [True, False, True]}, index=["c2", "c1", "c0"])["m"]
    with pytest.raises(ValueError, match="index"):
        profile_from_anndata(tiny_adata, mini_ctx, mask=series, counts=True)


@pytest.mark.parametrize(
    ("mask", "match"),
    [
        (np.array([1, 0, 0]), "boolean"),
        (np.array([0, 2]), "boolean"),
        (np.array([True, False]), "shape"),
        (np.array([False, False, False]), "no cells"),
    ],
)
def test_a_mask_that_would_mislead_is_refused(
    tiny_adata: AData, mini_ctx: DecoderContext, mask: AData, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        profile_from_anndata(tiny_adata, mini_ctx, mask=mask, counts=True)


# --- layer, sparse input, gene symbols -----------------------------------------------------


def test_layer_is_read_instead_of_x(tiny_adata: AData, mini_ctx: DecoderContext) -> None:
    reference = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    other = _adata(
        np.full(tiny_adata.shape, 1e9, dtype=np.float32),
        list(tiny_adata.var_names),
        layers={"counts": tiny_adata.X.copy()},
    )
    p = _profile(other, mini_ctx, layer="counts", counts=True, min_coverage=0.0)
    np.testing.assert_array_equal(p.expression, reference.expression)


def test_a_missing_layer_names_what_exists(tiny_adata: AData, mini_ctx: DecoderContext) -> None:
    tiny_adata.layers["raw"] = tiny_adata.X.copy()
    with pytest.raises(ValueError, match=r"'nope'.*raw"):
        profile_from_anndata(tiny_adata, mini_ctx, layer="nope", counts=True)


@pytest.mark.parametrize("counts", [True, False])
def test_sparse_and_dense_matrices_give_the_same_profile(
    tiny_adata: AData, mini_ctx: DecoderContext, *, counts: bool
) -> None:
    sparse = importlib.import_module("scipy.sparse")

    dense = tiny_adata.X / (1.0 if counts else 10.0)  # keep counts=False inside the range check
    kwargs: dict[str, Any] = {"counts": counts, "min_coverage": 0.0}
    a = _profile(_adata(dense, list(tiny_adata.var_names)), mini_ctx, **kwargs)
    csr = _adata(sparse.csr_matrix(dense), list(tiny_adata.var_names))
    b = _profile(csr, mini_ctx, **kwargs)
    c = _profile(csr, mini_ctx, mask=np.array([True, False, True]), **kwargs)
    np.testing.assert_allclose(a.expression, b.expression, rtol=1e-6)
    assert (a.expression != c.expression).any()


def test_gene_symbols_column_is_honoured(
    tiny_adata_with_ids: AData, mini_ctx: DecoderContext, tiny_adata: AData
) -> None:
    by_column = _profile(
        tiny_adata_with_ids, mini_ctx, gene_symbols="symbol", counts=True, min_coverage=0.0
    )
    assert by_column.coverage == 1.0
    reference = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    np.testing.assert_array_equal(by_column.expression, reference.expression)


def test_without_gene_symbols_ensembl_style_names_match_nothing(
    tiny_adata_with_ids: AData, mini_ctx: DecoderContext
) -> None:
    with pytest.raises(ProfileCoverageError):
        profile_from_anndata(tiny_adata_with_ids, mini_ctx, counts=True)


def test_a_missing_symbols_column_names_the_columns(
    tiny_adata_with_ids: AData, mini_ctx: DecoderContext
) -> None:
    with pytest.raises(ValueError, match=r"'gene'.*symbol"):
        profile_from_anndata(tiny_adata_with_ids, mini_ctx, gene_symbols="gene", counts=True)


def test_variables_with_no_symbol_are_skipped_but_still_count_in_the_library(
    bare_ctx: DecoderContext,
) -> None:
    # Unsymboled variables (two missing, two blank, which must not collide with each other)
    # sit before, between and after the two panel genes, so the kept ones are not a prefix.
    # Counts: gapdh 2, actb 1, the four others 7 in all; library 10, target 10, so the
    # profile values are log1p of the raw 2 and 1 and each lands on its own gene.
    adata = _adata(
        np.array([[4.0, 2.0, 2.0, 1.0, 1.0, 0.0]], dtype=np.float32), list("abcdef")
    )
    gapdh, actb = bare_ctx.genes.symbols[:2]
    adata.var["symbol"] = [None, gapdh, "", actb, None, "  "]
    p = _profile(
        adata, bare_ctx, gene_symbols="symbol", counts=True, min_coverage=0.0, target_sum=10.0
    )
    np.testing.assert_allclose(p.expression[:2], [np.log1p(2.0), np.log1p(1.0)], rtol=1e-6)
    assert not p.expression[2:].any()


def test_an_unsymboled_variable_first_does_not_shift_every_gene_by_one(
    bare_ctx: DecoderContext,
) -> None:
    gapdh, actb = bare_ctx.genes.symbols[:2]
    adata = _adata(np.array([[5.0, 2.0, 1.0]], dtype=np.float32), ["x", gapdh, actb])
    adata.var["symbol"] = [None, gapdh, actb]
    p = _profile(
        adata, bare_ctx, gene_symbols="symbol", counts=True, min_coverage=0.0, target_sum=8.0
    )
    np.testing.assert_allclose(p.expression[:2], [np.log1p(2.0), np.log1p(1.0)], rtol=1e-6)


def test_variable_order_does_not_matter(tiny_adata: AData, mini_ctx: DecoderContext) -> None:
    n: int = tiny_adata.n_vars
    order = [(i * 7) % n for i in range(n)]  # a permutation: 7 is coprime to 32
    assert sorted(order) == list(range(n))
    assert order != list(range(n))
    shuffled = _adata(tiny_adata.X[:, order], [tiny_adata.var_names[i] for i in order])
    a = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    b = _profile(shuffled, mini_ctx, counts=True, min_coverage=0.0)
    np.testing.assert_allclose(a.expression, b.expression, rtol=1e-6)


def test_symbols_that_collide_after_normalisation_are_refused(mini_ctx: DecoderContext) -> None:
    gapdh = mini_ctx.genes.symbols[0]
    adata = _adata(np.ones((1, 2), dtype=np.float32), [gapdh, gapdh.lower()])
    with pytest.raises(ProfileDuplicateGeneError):
        profile_from_anndata(adata, mini_ctx, counts=True, min_coverage=0.0)


def test_default_coverage_rejects_a_panel_the_data_barely_overlaps(
    mini_ctx: DecoderContext,
) -> None:
    adata = _adata(np.ones((1, 3), dtype=np.float32), list(mini_ctx.genes.symbols[:3]))
    with pytest.raises(ProfileCoverageError) as info:
        profile_from_anndata(adata, mini_ctx, counts=True)
    assert info.value.min_coverage == 0.8


def test_label_is_carried_onto_the_profile(tiny_adata: AData, mini_ctx: DecoderContext) -> None:
    p = _profile(tiny_adata, mini_ctx, counts=True, min_coverage=0.0, label="donor 3")
    assert p.label == "donor 3"


def test_the_user_data_warning_points_at_the_callers_line(
    tiny_adata: AData, mini_ctx: DecoderContext
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = inspect.currentframe()
        assert frame is not None
        line = frame.f_lineno + 1
        profile_from_anndata(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    assert [(w.filename, w.lineno) for w in caught if "user data" in str(w.message)] == [
        (__file__, line)
    ]


# --- the extra is optional -----------------------------------------------------------------


@pytest.mark.usefixtures("no_anndata")
def test_the_fixture_really_blocks_the_import() -> None:
    with pytest.raises(ImportError):
        __import__("anndata")


@pytest.mark.usefixtures("no_anndata")
def test_missing_anndata_raises_a_named_extra_error() -> None:
    with pytest.raises(MissingExtraError, match=r"pip install -e '\.\[anndata\]'"):
        profile_from_anndata(None, None, counts=True)  # pyright: ignore[reportArgumentType]


@pytest.mark.usefixtures("no_anndata")
def test_missing_anndata_is_named_for_the_other_direction_too() -> None:
    with pytest.raises(MissingExtraError, match=r"pip install -e '\.\[anndata\]'"):
        predictions_to_anndata([])


def test_importing_the_adapter_does_not_import_anndata() -> None:
    code = textwrap.dedent(
        """
        import sys
        import cellgemma_kit.anndata
        print('anndata' in sys.modules)
        from cellgemma_kit.errors import MissingExtraError
        try:
            cellgemma_kit.anndata.predictions_to_anndata([])
        except ValueError:
            pass
        print('anndata' in sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    # The second line is the positive control: calling a function does import it.
    assert result.stdout.split() == ["False", "True"]


# --- predictions_to_anndata ----------------------------------------------------------------


def test_predictions_to_anndata_returns_a_new_object_with_the_expected_layers(
    two_predictions: list[Prediction],
) -> None:
    out = _out(two_predictions)
    assert out.n_obs == 2
    # anndata 0.13 also lists None (X itself) among a layers mapping's keys.
    assert {k for k in out.layers if k is not None} == {"lfc", "baseline", "control"}
    assert out.uns["cellgemma_kit"]["decoder"] == "k562"


def test_every_prediction_lands_in_its_own_row_with_its_own_arrays(
    two_predictions: list[Prediction],
) -> None:
    out = _out(two_predictions)
    assert list(out.var_names) == list(two_predictions[0].genes.symbols)
    for row, p in enumerate(two_predictions):
        np.testing.assert_array_equal(out.X[row], p.expression)
        np.testing.assert_array_equal(out.layers["lfc"][row], p.lfc)
        np.testing.assert_array_equal(out.layers["baseline"][row], p.baseline)
        np.testing.assert_array_equal(out.layers["control"][row], p.control)
    assert (out.X[0] != out.X[1]).any()  # rows are not interchangeable
    assert out.X.dtype == np.float32


def test_the_output_owns_its_data(two_predictions: list[Prediction]) -> None:
    out = _out(two_predictions)
    for p in two_predictions:
        assert not np.shares_memory(out.X, p.expression)
        assert not np.shares_memory(out.layers["lfc"], p.lfc)


def test_obs_carries_the_per_prediction_audit_columns(two_predictions: list[Prediction]) -> None:
    out = _out(two_predictions)
    obs = out.obs
    assert list(obs["decoder"]) == ["k562", "k562"]
    assert list(obs["perturbation"]) == [p.prompt.perturbation_text for p in two_predictions]
    assert obs["perturbation"].iloc[0] != obs["perturbation"].iloc[1]
    assert obs["tag"].iloc[0] == "first"
    assert obs["tag"].isna().tolist() == [False, True]  # no tag stays missing, not ""
    assert list(obs["truncated"]) == [False, False]
    assert list(obs["control_origin"]) == ["bundled_control", "bundled_control"]
    assert list(obs["prompt_validated"]) == [p.provenance.prompt_validated for p in two_predictions]
    assert obs["kept_fraction"].tolist() == [
        p.response.report.kept_fraction for p in two_predictions
    ]


def test_truncated_and_kept_fraction_come_from_the_parse_report(
    two_predictions: list[Prediction],
) -> None:
    first = two_predictions[0]
    before = first.response.report
    report = replace(before, truncated=True, n_tokens=before.n_calls + 2)
    odd = replace(first, response=replace(first.response, report=report))
    out = _out([odd, two_predictions[1]])
    assert list(out.obs["truncated"]) == [True, False]
    assert out.obs["kept_fraction"].iloc[0] == pytest.approx(report.n_calls / report.n_tokens)
    assert out.obs["kept_fraction"].iloc[0] < 1.0


def test_provenance_in_uns_is_a_string_when_uniform(two_predictions: list[Prediction]) -> None:
    uns = _out(two_predictions).uns["cellgemma_kit"]
    p = two_predictions[0].provenance
    assert uns["decoder"] == p.decoder
    assert uns["repo"] == p.repo
    assert uns["revision"] == p.revision
    assert uns["kit_version"] == p.kit_version
    assert uns["runner"] == p.runner
    assert uns["genes_fingerprint"] == two_predictions[0].genes.fingerprint
    assert '"temperature"' in uns["generation"]


def test_provenance_that_differs_is_listed_not_collapsed(
    two_predictions: list[Prediction],
) -> None:
    a, b = two_predictions
    other = replace(b, provenance=replace(b.provenance, decoder="tahoe", revision="elsewhere"))
    uns = _out([a, other]).uns["cellgemma_kit"]
    assert list(uns["decoder"]) == ["k562", "tahoe"]
    assert list(uns["revision"]) == [a.provenance.revision, "elsewhere"]
    assert uns["repo"] == a.provenance.repo  # still uniform


def test_predictions_spanning_two_gene_fingerprints_raise(
    mixed_predictions: list[Prediction],
) -> None:
    assert mixed_predictions[0].genes.fingerprint != mixed_predictions[1].genes.fingerprint
    with pytest.raises(ContextMismatchError) as info:
        predictions_to_anndata(mixed_predictions)
    assert info.value.expected == mixed_predictions[0].genes.fingerprint
    assert info.value.actual == mixed_predictions[1].genes.fingerprint


def test_building_the_result_emits_no_warning_of_its_own(
    two_predictions: list[Prediction],
) -> None:
    # The module mutes anndata's pandas deprecation notice for the test fixtures; this test
    # unmutes everything, because that notice must not reach a caller of the library.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _out(two_predictions)


def test_no_predictions_is_an_error_not_an_empty_object() -> None:
    with pytest.raises(ValueError, match="empty"):
        predictions_to_anndata([])


def test_the_result_survives_a_round_trip_through_h5ad(
    two_predictions: list[Prediction], tmp_path: Path
) -> None:
    anndata = importlib.import_module("anndata")
    out = _out(two_predictions)
    path = tmp_path / "predictions.h5ad"
    out.write_h5ad(path)
    back = anndata.read_h5ad(path)
    np.testing.assert_array_equal(back.X, out.X)
    np.testing.assert_array_equal(back.layers["control"], out.layers["control"])
    assert back.uns["cellgemma_kit"]["decoder"] == "k562"
    assert back.obs["tag"].iloc[0] == "first"
    assert back.obs["tag"].isna().tolist() == [False, True]
