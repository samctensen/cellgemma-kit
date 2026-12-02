import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cellgemma_kit.assets.controls import ControlStore
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.context import DecoderContext, MeanDelta, load_context
from cellgemma_kit.decoder import ExpressionDecoder
from cellgemma_kit.errors import (
    AssetNotFoundError,
    AssetSchemaError,
    ContextMismatchError,
    ContextPartsMismatchError,
    GeneOrderMismatchError,
    NoBundledControlsError,
    UnknownDecoderError,
)
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.profile import CellProfile
from mini_repo import (
    CELLS_PER_DATASET,
    MINI_DATASETS,
    MINI_DECODER_GENES,
    MINI_DECODERS_WITHOUT_CONTROLS,
    MINI_MIXED_CASE_DECODERS,
    MINI_REPO_DIR,
    corrupt_mini_repo,
)


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "cache"))


def _raw_mean_delta(source: LocalDirSource, decoder: str) -> dict[str, float]:
    return json.loads(source.path(f"decoders/{decoder}/mean_delta_global.json").read_text())


def _profile(ctx: DecoderContext, values: list[float]) -> CellProfile:
    return CellProfile(ctx.genes, values, "bundled_control", 1.0)


# --- assembly ------------------------------------------------------------------------


def test_load_context_assembles_genes_mean_delta_and_decoder(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    assert ctx.spec.name == "k562"
    assert len(ctx.genes) == len(ctx.mean_delta) == len(MINI_DECODER_GENES["k562"])
    assert ctx.decoder.config.input_dim == 12
    assert ctx.repo == mini_source.repo
    assert ctx.revision == "mini"


@pytest.mark.parametrize("decoder", sorted(MINI_DECODER_GENES))
def test_genes_are_the_mean_delta_key_order_uppercased(
    mini_source: LocalDirSource, decoder: str
) -> None:
    ctx = load_context(decoder, source=mini_source)
    keys = list(_raw_mean_delta(mini_source, decoder))
    assert ctx.genes.symbols == tuple(k.upper() for k in keys)
    assert ctx.genes.symbols == MINI_DECODER_GENES[decoder]


def test_genes_follow_the_mean_delta_file_not_a_sorted_or_shared_panel(
    mini_source: LocalDirSource,
) -> None:
    sciplex = load_context("sciplex", source=mini_source)
    assert sciplex.genes.symbols != load_context("k562", source=mini_source).genes.symbols
    assert sciplex.genes.symbols != tuple(sorted(sciplex.genes.symbols))


@pytest.mark.parametrize("decoder", MINI_MIXED_CASE_DECODERS)
def test_mixed_case_keys_are_uppercased(mini_source: LocalDirSource, decoder: str) -> None:
    raw = _raw_mean_delta(mini_source, decoder)
    assert any(k != k.upper() for k in raw), "fixture must be mixed-case for this to mean anything"
    ctx = load_context(decoder, source=mini_source)
    assert all(g == g.upper() for g in ctx.genes.symbols)
    assert ctx.genes.symbols == tuple(k.upper() for k in raw)
    # values stay attached to their own gene
    assert ctx.mean_delta.values.tolist() == pytest.approx(list(raw.values()), abs=1e-7)


def test_mean_delta_is_a_read_only_float32_vector(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    assert ctx.mean_delta.values.dtype == np.float32
    assert not ctx.mean_delta.values.flags.writeable


# --- baseline ------------------------------------------------------------------------


def test_baseline_is_clipped_at_zero(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    assert (ctx.baseline(ctx.control(0)) >= 0).all()


def test_baseline_is_cell_plus_mean_delta_clipped_exactly(mini_source: LocalDirSource) -> None:
    ctx = load_context("sciplex", source=mini_source)
    n = len(ctx.genes)
    cell = np.linspace(0.0, 3.0, n, dtype=np.float32)
    cell[0] = 0.0
    shifts = ctx.mean_delta.values.copy()
    result = ctx.baseline(_profile(ctx, cell.tolist()))
    expected = np.maximum(cell + shifts, np.float32(0.0))
    assert result.dtype == np.float32
    assert result.shape == (n,)
    np.testing.assert_array_equal(result, expected)
    # the clip is genuinely exercised, in both directions, in this very fixture
    assert (cell + shifts < 0).any()
    assert (cell + shifts > 0).any()
    assert (result[(cell + shifts) < 0] == 0).all()


def test_baseline_adds_the_shift_of_the_same_gene(mini_source: LocalDirSource) -> None:
    ctx = load_context("tahoe", source=mini_source)  # mixed-case keys: alignment is not free
    raw = _raw_mean_delta(mini_source, "tahoe")
    cell = np.full(len(ctx.genes), 5.0, dtype=np.float32)
    result = ctx.baseline(_profile(ctx, cell.tolist()))
    for symbol, delta in raw.items():
        position = ctx.genes.position(symbol)
        assert result[position] == pytest.approx(5.0 + delta, abs=1e-6)


def test_baseline_result_is_not_aliased_to_the_context(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    before = ctx.mean_delta.values.copy()
    result = ctx.baseline(ctx.control(0))
    result[:] = 99.0
    np.testing.assert_array_equal(ctx.mean_delta.values, before)


def test_baseline_rejects_a_profile_from_another_dataset(mini_source: LocalDirSource) -> None:
    a, b = load_context("k562", source=mini_source), load_context("sciplex", source=mini_source)
    other = _profile(b, [1.0] * len(b.genes))
    with pytest.raises(ContextMismatchError) as exc:
        a.baseline(other)
    assert exc.value.decoder == "k562"
    assert exc.value.expected == a.genes.fingerprint
    assert exc.value.actual == b.genes.fingerprint


def test_baseline_rejects_same_genes_in_another_order(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    reordered = GeneIndex.from_symbols(reversed(ctx.genes.symbols))
    profile = CellProfile(reordered, [1.0] * len(reordered), "bundled_control", 1.0)
    with pytest.raises(ContextMismatchError):
        ctx.baseline(profile)


def test_baseline_accepts_a_user_profile_on_the_same_genes(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    with pytest.warns(UserWarning, match="user data"):
        profile = CellProfile.from_mapping(dict.fromkeys(ctx.genes.symbols, 1.0), ctx.genes)
    assert ctx.baseline(profile).shape == (len(ctx.genes),)


# --- bundled controls ----------------------------------------------------------------


def test_control_returns_a_bundled_origin_profile(mini_source: LocalDirSource) -> None:
    profile = load_context("k562", source=mini_source).control(0)
    assert profile.origin == "bundled_control"
    assert profile.coverage == 1.0


@pytest.mark.parametrize("decoder", MINI_DATASETS)
def test_control_label_is_the_cell_id_and_values_are_the_stored_cell(
    mini_source: LocalDirSource, decoder: str
) -> None:
    ctx = load_context(decoder, source=mini_source)
    store = ControlStore.open(mini_source)
    for i in range(CELLS_PER_DATASET):
        profile = ctx.control(i)
        assert profile.label == store.cell_id(decoder, i) == f"{decoder}_ctrl_{i}"
        np.testing.assert_array_equal(profile.expression, store.cell(decoder, i))
        assert profile.genes.fingerprint == ctx.genes.fingerprint


def test_control_defaults_to_the_first_cell(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    assert ctx.control().label == ctx.control(0).label == "k562_ctrl_0"


def test_control_out_of_range_raises_index_error(mini_source: LocalDirSource) -> None:
    ctx = load_context("k562", source=mini_source)
    with pytest.raises(IndexError):
        ctx.control(CELLS_PER_DATASET)


def test_n_controls(mini_source: LocalDirSource) -> None:
    assert load_context("k562", source=mini_source).n_controls == CELLS_PER_DATASET
    assert load_context("tahoe", source=mini_source).n_controls == CELLS_PER_DATASET


@pytest.mark.parametrize("decoder", MINI_DECODERS_WITHOUT_CONTROLS)
def test_control_raises_on_a_decoder_without_bundled_controls(
    mini_source: LocalDirSource, decoder: str
) -> None:
    ctx = load_context(decoder, source=mini_source)
    assert ctx.n_controls == 0
    with pytest.raises(NoBundledControlsError) as exc:
        ctx.control(0)
    assert exc.value.dataset == decoder
    assert exc.value.available == ("k562", "tahoe")
    message = str(exc.value)
    assert decoder in message
    assert "CellProfile.from_mapping" in message


# --- cross-validation ----------------------------------------------------------------


def test_swapped_mean_delta_order_is_refused_on_every_route_to_controls(tmp_path: Path) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, "mean_delta_gene_order_mismatch"))
    ctx = load_context("k562", source=source)  # loading never opens the 65 MB file
    with pytest.raises(GeneOrderMismatchError) as exc:
        ctx.control(0)
    assert exc.value.decoder == "k562"
    assert exc.value.position == 0
    assert isinstance(exc.value, AssetSchemaError)
    with pytest.raises(GeneOrderMismatchError):
        ctx.n_controls  # noqa: B018
    with pytest.raises(GeneOrderMismatchError):  # and the refusal is not cached as success
        ctx.control(1)


def test_a_corrupted_decoder_still_serves_a_user_profile(tmp_path: Path) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, "mean_delta_gene_order_mismatch"))
    ctx = load_context("k562", source=source)
    assert ctx.baseline(_profile(ctx, [1.0] * len(ctx.genes))).shape == (len(ctx.genes),)


def test_cross_validation_compares_order_not_just_membership(tmp_path: Path) -> None:
    """Same gene set, two names swapped: a set comparison would pass this."""
    source = LocalDirSource(corrupt_mini_repo(tmp_path, "mean_delta_gene_order_mismatch"))
    ctx = load_context("k562", source=source)
    assert set(ctx.genes.symbols) == set(ControlStore.open(source).genes("k562").symbols)
    with pytest.raises(GeneOrderMismatchError):
        ctx.control(0)


def test_cross_validation_runs_on_a_mixed_case_decoder(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    shutil.copytree(MINI_REPO_DIR, root)
    path = root / "decoders" / "tahoe" / "mean_delta_global.json"
    items = list(json.loads(path.read_text()).items())
    items[0], items[1] = items[1], items[0]
    path.write_text(json.dumps(dict(items)))
    ctx = load_context("tahoe", source=LocalDirSource(root, revision="t"))
    with pytest.raises(GeneOrderMismatchError):
        ctx.control(0)


def test_a_case_only_difference_is_accepted_by_design(tmp_path: Path) -> None:
    """The controls store uppercases at transcode, so case is not comparable and is not checked."""
    root = tmp_path / "repo"
    shutil.copytree(MINI_REPO_DIR, root)
    path = root / "decoders" / "k562" / "mean_delta_global.json"
    path.write_text(json.dumps({k.lower(): v for k, v in json.loads(path.read_text()).items()}))
    ctx = load_context("k562", source=LocalDirSource(root, revision="t"))
    assert ctx.control(0).genes.symbols == ctx.genes.symbols


def test_a_shorter_mean_delta_is_a_valid_context_for_its_own_decoder(tmp_path: Path) -> None:
    """Length is not provenance: a 29-gene k562 loads, and its controls then disagree."""
    root = tmp_path / "repo"
    shutil.copytree(MINI_REPO_DIR, root)
    path = root / "decoders" / "k562" / "mean_delta_global.json"
    path.write_text(json.dumps(dict(list(json.loads(path.read_text()).items())[:-1])))
    ctx = load_context("k562", source=LocalDirSource(root, revision="t"))
    with pytest.raises(GeneOrderMismatchError) as exc:
        ctx.control(0)
    assert exc.value.position is None


def test_a_context_cannot_pair_one_datasets_genes_with_anothers_decoder(
    mini_source: LocalDirSource,
) -> None:
    k562 = load_context("k562", source=mini_source)
    tahoe = load_context("tahoe", source=mini_source)
    assert k562.genes.symbols == tahoe.genes.symbols  # only provenance differs
    with pytest.raises(ContextPartsMismatchError, match="tahoe"):
        DecoderContext(k562.spec, mini_source, k562.genes, k562.mean_delta, tahoe.decoder)


def test_a_context_cannot_pair_one_datasets_decoder_with_anothers_mean_delta(
    mini_source: LocalDirSource,
) -> None:
    k562 = load_context("k562", source=mini_source)
    tahoe = load_context("tahoe", source=mini_source)
    assert k562.genes.symbols == tahoe.genes.symbols
    assert len(k562.mean_delta) == len(tahoe.mean_delta)  # length cannot tell them apart
    with pytest.raises(ContextPartsMismatchError, match="mean-delta"):
        DecoderContext(k562.spec, mini_source, k562.genes, tahoe.mean_delta, k562.decoder)
    with pytest.raises(ContextPartsMismatchError, match="mean-delta"):
        replace(k562, mean_delta=tahoe.mean_delta)


def test_a_decoder_with_no_provenance_is_refused(mini_source: LocalDirSource) -> None:
    k562 = load_context("k562", source=mini_source)
    anonymous = ExpressionDecoder.from_files(
        mini_source.path("decoders/k562/config.json"),
        mini_source.path("decoders/k562/model.safetensors"),
    )
    with pytest.raises(ContextPartsMismatchError):
        DecoderContext(k562.spec, mini_source, k562.genes, k562.mean_delta, anonymous)


def test_genes_and_mean_delta_of_different_lengths_are_refused(mini_source: LocalDirSource) -> None:
    k562 = load_context("k562", source=mini_source)
    short = MeanDelta(k562.mean_delta.values[:-1], k562.mean_delta.origin)
    with pytest.raises(ContextPartsMismatchError):
        DecoderContext(k562.spec, mini_source, k562.genes, short, k562.decoder)


def test_a_matching_hand_assembled_context_is_accepted(mini_source: LocalDirSource) -> None:
    k562 = load_context("k562", source=mini_source)
    again = DecoderContext(k562.spec, mini_source, k562.genes, k562.mean_delta, k562.decoder)
    assert again.genes.fingerprint == k562.genes.fingerprint


# --- the controls file is optional and never opened eagerly ---------------------------


def _without_controls(tmp_path: Path) -> LocalDirSource:
    root = corrupt_mini_repo(tmp_path, "missing_controls")
    return LocalDirSource(root, revision="t")


@pytest.mark.parametrize("decoder", sorted(MINI_DECODER_GENES))
def test_loading_never_needs_the_controls_file(tmp_path: Path, decoder: str) -> None:
    ctx = load_context(decoder, source=_without_controls(tmp_path))
    assert ctx.baseline(_profile(ctx, [1.0] * len(ctx.genes))).shape == (len(ctx.genes),)


def test_loading_never_calls_the_control_store(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_source: object) -> None:
        message = "ControlStore.open was called"
        raise AssertionError(message)

    monkeypatch.setattr(ControlStore, "open", boom)
    for decoder in sorted(MINI_DECODER_GENES):
        ctx = load_context(decoder, source=mini_source)
        ctx.baseline(_profile(ctx, [1.0] * len(ctx.genes)))
        _ = ctx.genes, ctx.mean_delta, ctx.spec
    assert load_context("sciplex", source=mini_source).n_controls == 0  # no open either


def test_a_no_controls_decoder_never_opens_the_store_even_to_refuse(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_source: object) -> None:
        pytest.fail("opened")

    monkeypatch.setattr(ControlStore, "open", refuse)
    with pytest.raises(NoBundledControlsError):
        load_context("sciplex", source=mini_source).control(0)


def test_asking_for_a_control_without_the_file_is_not_found(tmp_path: Path) -> None:
    ctx = load_context("k562", source=_without_controls(tmp_path))
    with pytest.raises(AssetNotFoundError, match=r"controls_sample\.json"):
        ctx.control(0)


def test_the_store_is_opened_once_across_calls(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = ControlStore.open.__func__  # type: ignore[attr-defined]

    def counting(cls: type[ControlStore], source: object) -> ControlStore:
        calls.append(1)
        return real(cls, source)

    monkeypatch.setattr(ControlStore, "open", classmethod(counting))
    ctx = load_context("k562", source=mini_source)
    ctx.control(0)
    ctx.control(1)
    _ = ctx.n_controls
    assert len(calls) == 1


# --- failure modes ---------------------------------------------------------------------


def test_unknown_decoder_is_refused_before_any_file_is_read(mini_source: LocalDirSource) -> None:
    with pytest.raises(UnknownDecoderError):
        load_context("k5622", source=mini_source)


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("mean_delta_nonnumeric", AssetSchemaError),
        ("missing_mean_delta", AssetNotFoundError),
        ("missing_weights", AssetNotFoundError),
        ("garbage_weights", AssetSchemaError),
        ("config_missing_input_dim", AssetSchemaError),
    ],
)
def test_corrupt_decoder_assets_raise_typed_errors(
    tmp_path: Path, kind: str, error: type[Exception]
) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, kind), revision="c")
    with pytest.raises(error):
        load_context("k562", source=source)


def _rewrite_mean_delta(tmp_path: Path, text: str) -> LocalDirSource:
    root = tmp_path / "repo"
    shutil.copytree(MINI_REPO_DIR, root)
    (root / "decoders" / "k562" / "mean_delta_global.json").write_text(text)
    return LocalDirSource(root, revision="t")


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        "{}",
        '{"A": 1.0, "a": 2.0}',
        '{"A": NaN}',
        '{"A": Infinity}',
        '{"A": true}',
        '{"A": null}',
        '{"A": 1e999}',
        '{"A": 1e39}',
        '{"A": 1' + "0" * 400 + "}",
        '{"": 1.0}',
        '{"A B": 1.0}',
    ],
)
def test_malformed_mean_delta_is_an_asset_schema_error_naming_the_decoder(
    tmp_path: Path, text: str
) -> None:
    with pytest.raises(AssetSchemaError, match="k562"):
        load_context("k562", source=_rewrite_mean_delta(tmp_path, text))
