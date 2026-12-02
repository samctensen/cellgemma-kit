import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from cellgemma_kit.assets.cache import SCHEMA, cache_dir
from cellgemma_kit.assets.controls import ControlStore
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.errors import (
    AssetNotFoundError,
    AssetSchemaError,
    NoBundledControlsError,
    StaleCacheError,
)
from mini_repo import (
    CELLS_PER_DATASET,
    MINI_DATASETS,
    MINI_DECODERS_WITHOUT_CONTROLS,
    MINI_GENES,
    corrupt_mini_repo,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "cache"))


def _source_with(tmp_path: Path, content: object) -> LocalDirSource:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "controls_sample.json").write_text(
        content if isinstance(content, str) else json.dumps(content)
    )
    return LocalDirSource(root, revision="t")


def _one(cell: str) -> str:
    """A k562 dataset with one gene, ``A``, and the single cell given as JSON."""
    return '{"k562": {"genes": ["A"], "cells": [' + cell + "]}}"


def _with_genes(genes: str, cell: str) -> str:
    return '{"k562": {"genes": ' + genes + ', "cells": [' + cell + "]}}"


def _dataset(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "genes": ["A", "B", "C"],
        "cells": [{"cell_id": "c0", "expression": [1.0, 0.0, 2.0], "prompt_sentence": "C A"}],
    }
    return {**base, **overrides}


def test_datasets_are_only_those_the_file_contains(mini_source: LocalDirSource) -> None:
    datasets = ControlStore.open(mini_source).datasets()
    assert set(datasets) == set(MINI_DATASETS)
    for absent in MINI_DECODERS_WITHOUT_CONTROLS:
        assert absent not in datasets


def test_genes_are_the_dataset_gene_index_in_order(mini_source: LocalDirSource) -> None:
    cs = ControlStore.open(mini_source)
    assert cs.genes("k562").symbols == MINI_GENES
    assert len(cs.genes("tahoe")) == len(MINI_GENES)


def test_genes_agree_with_mean_delta_key_order(mini_source: LocalDirSource) -> None:
    keys = json.loads(mini_source.path("decoders/k562/mean_delta_global.json").read_text())
    assert ControlStore.open(mini_source).genes("k562").symbols == tuple(k.upper() for k in keys)


def test_n_cells(mini_source: LocalDirSource) -> None:
    cs = ControlStore.open(mini_source)
    assert [cs.n_cells(d) for d in MINI_DATASETS] == [CELLS_PER_DATASET] * len(MINI_DATASETS)


def test_cell_vector_is_aligned_and_float32(mini_source: LocalDirSource) -> None:
    cs = ControlStore.open(mini_source)
    cell = cs.cell("k562", 0)
    assert cell.shape == (len(cs.genes("k562")),)
    assert cell.dtype == np.float32


def test_cells_match_the_source_values(mini_source: LocalDirSource) -> None:
    raw = json.loads(mini_source.path("controls_sample.json").read_text())
    cs = ControlStore.open(mini_source)
    for dataset in MINI_DATASETS:
        for i, record in enumerate(raw[dataset]["cells"]):
            expected = np.asarray(record["expression"], dtype=np.float32)
            np.testing.assert_array_equal(cs.cell(dataset, i), expected)


@pytest.mark.parametrize("index", [999, CELLS_PER_DATASET, -1])
def test_out_of_range_cell_index_raises(mini_source: LocalDirSource, index: int) -> None:
    with pytest.raises(IndexError):
        ControlStore.open(mini_source).cell("k562", index)


def test_cells_are_memory_mapped_not_loaded(mini_source: LocalDirSource) -> None:
    assert isinstance(ControlStore.open(mini_source).cell("k562", 0).base, np.memmap)


def test_cells_are_read_only(mini_source: LocalDirSource) -> None:
    cell = ControlStore.open(mini_source).cell("k562", 0)
    assert not cell.flags.writeable


def test_a_dataset_is_mapped_without_touching_the_others(mini_source: LocalDirSource) -> None:
    cs = ControlStore.open(mini_source)
    cs.cell("k562", 0)
    assert set(cs._matrices) == {"k562"}  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


def test_prompt_sentence_round_trips_as_space_separated_symbols(
    mini_source: LocalDirSource,
) -> None:
    raw = json.loads(mini_source.path("controls_sample.json").read_text())
    cs = ControlStore.open(mini_source)
    for dataset in MINI_DATASETS:
        genes = set(cs.genes(dataset).symbols)
        for i, record in enumerate(raw[dataset]["cells"]):
            sentence = cs.prompt_sentence(dataset, i)
            assert sentence == record["prompt_sentence"]
            assert sentence
            assert set(sentence.split(" ")) <= genes


def test_cell_ids_match_the_source(mini_source: LocalDirSource) -> None:
    raw = json.loads(mini_source.path("controls_sample.json").read_text())
    cs = ControlStore.open(mini_source)
    for dataset in MINI_DATASETS:
        ids = [cs.cell_id(dataset, i) for i in range(cs.n_cells(dataset))]
        assert ids == [c["cell_id"] for c in raw[dataset]["cells"]]
        assert len(set(ids)) == len(ids)


def test_cell_id_index_out_of_range_raises(mini_source: LocalDirSource) -> None:
    with pytest.raises(IndexError):
        ControlStore.open(mini_source).cell_id("k562", CELLS_PER_DATASET)


def test_prompt_sentence_index_out_of_range_raises(mini_source: LocalDirSource) -> None:
    with pytest.raises(IndexError):
        ControlStore.open(mini_source).prompt_sentence("k562", CELLS_PER_DATASET)


@pytest.mark.parametrize("dataset", ["sciplex", "nope"])
def test_unknown_dataset_raises_naming_what_is_available(
    mini_source: LocalDirSource, dataset: str
) -> None:
    cs = ControlStore.open(mini_source)
    calls: tuple[Callable[[str], object], ...] = (
        cs.genes,
        cs.n_cells,
        lambda d: cs.cell(d, 0),
        lambda d: cs.prompt_sentence(d, 0),
        lambda d: cs.cell_id(d, 0),
    )
    for call in calls:
        with pytest.raises(NoBundledControlsError, match=dataset) as exc:
            call(dataset)
        assert exc.value.available == cs.datasets()


# --- transcode validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "corruption",
    [
        "controls_missing_genes_key",
        "controls_missing_cells_key",
        "controls_ragged_expression",
        "controls_duplicate_symbol",
        "controls_negative_value",
        "controls_missing_cell_id",
    ],
)
def test_corrupt_controls_raise_asset_schema_error_naming_the_dataset(
    tmp_path: Path, corruption: str
) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, corruption), revision="c")
    with pytest.raises(AssetSchemaError, match="k562"):
        ControlStore.open(source)
    assert not (cache_dir(source) / "controls").exists()
    assert not list(cache_dir(source).glob("controls*.tmp*"))


def test_malformed_controls_json_is_an_asset_schema_error(tmp_path: Path) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, "malformed_controls_json"))
    with pytest.raises(AssetSchemaError, match=r"controls_sample\.json"):
        ControlStore.open(source)


def test_missing_controls_file_is_not_found(tmp_path: Path) -> None:
    source = LocalDirSource(corrupt_mini_repo(tmp_path, "missing_controls"))
    with pytest.raises(AssetNotFoundError, match=r"controls_sample\.json"):
        ControlStore.open(source)


@pytest.mark.parametrize(
    "content",
    [
        "[1]",
        _one('{"cell_id": "c", "expression": [1], "prompt_sentence": "A"}').replace("k562", "../x"),
        '{"k562": []}',
        '{"k562": {"genes": "ABC", "cells": []}}',
        _with_genes("[]", '{"cell_id": "c", "expression": [], "prompt_sentence": "x"}'),
        _with_genes('["A", ""]', '{"cell_id": "c", "expression": [1, 1], "prompt_sentence": "A"}'),
        _with_genes('["A B"]', '{"cell_id": "c", "expression": [1], "prompt_sentence": "A"}'),
        _with_genes("[1]", '{"cell_id": "c", "expression": [1], "prompt_sentence": "A"}'),
        '{"k562": {"genes": ["A"], "cells": []}}',
        '{"k562": {"genes": ["A"], "cells": [5]}}',
        _one('{"cell_id": "c", "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": 1, "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": ["1"], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [true], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [1]}'),
        _one('{"cell_id": "c", "expression": [1], "prompt_sentence": 5}'),
        _one('{"expression": [1], "prompt_sentence": "A"}'),
        _one('{"cell_id": 7, "expression": [1], "prompt_sentence": "A"}'),
        _one('{"cell_id": "", "expression": [1], "prompt_sentence": "A"}'),
        _one('{"cell_id": "a\\nb", "expression": [1], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [1], "prompt_sentence": "A\\nB"}'),
        _one('{"cell_id": "c", "expression": [NaN], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [Infinity], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [1e300], "prompt_sentence": "A"}'),
        _one('{"cell_id": "c", "expression": [-0.5], "prompt_sentence": "A"}'),
    ],
)
def test_malformed_controls_are_refused_and_leave_no_cache(tmp_path: Path, content: str) -> None:
    source = _source_with(tmp_path, content)
    with pytest.raises(AssetSchemaError):
        ControlStore.open(source)
    assert not (cache_dir(source) / "controls").exists()


def test_a_second_bad_dataset_poisons_the_whole_build(tmp_path: Path) -> None:
    good = _dataset()
    bad = _dataset(cells=[{"cell_id": "c", "expression": [1.0], "prompt_sentence": "A"}])
    source = _source_with(tmp_path, {"good": good, "tahoe": bad})
    with pytest.raises(AssetSchemaError, match="tahoe"):
        ControlStore.open(source)
    assert not (cache_dir(source) / "controls").exists()


def test_symbols_are_uppercased_at_transcode(tmp_path: Path) -> None:
    source = _source_with(tmp_path, {"d": _dataset(genes=["a", "b", "c"])})
    assert ControlStore.open(source).genes("d").symbols == ("A", "B", "C")


def test_zero_expression_is_allowed(tmp_path: Path) -> None:
    source = _source_with(tmp_path, {"d": _dataset()})
    np.testing.assert_array_equal(ControlStore.open(source).cell("d", 0), [1.0, 0.0, 2.0])


# --- the optional asset ----------------------------------------------------------------


def test_transcode_happens_once(mini_source: LocalDirSource) -> None:
    ControlStore.open(mini_source)
    npy = cache_dir(mini_source) / "controls" / "k562" / "cells.npy"
    before = npy.stat().st_mtime_ns
    ControlStore.open(mini_source)
    assert npy.stat().st_mtime_ns == before


def test_second_open_does_not_read_the_source_json(tmp_path: Path) -> None:
    source = _source_with(tmp_path, {"d": _dataset()})
    ControlStore.open(source)
    source.path("controls_sample.json").unlink()
    assert ControlStore.open(source).datasets() == ("d",)


def test_open_writes_a_manifest(mini_source: LocalDirSource) -> None:
    ControlStore.open(mini_source)
    manifest = json.loads((cache_dir(mini_source) / "manifest.json").read_text())
    assert "controls_sample.json" in manifest["sources"]


# --- a cache that predates the layout this code expects ---------------------------------


@pytest.mark.parametrize("missing", ["genes.txt", "cells.npy", "prompts.txt", "cell_ids.txt"])
def test_cached_dataset_missing_a_file_raises_a_typed_stale_cache_error(
    mini_source: LocalDirSource, missing: str
) -> None:
    ControlStore.open(mini_source)
    (cache_dir(mini_source) / "controls" / "k562" / missing).unlink()
    cs = ControlStore.open(mini_source)  # a stale directory still opens
    with pytest.raises(StaleCacheError, match=missing) as exc:
        cs.cell_id("k562", 0)
    assert exc.value.path == cache_dir(mini_source) / "controls"
    assert exc.value.missing == (f"k562/{missing}",)
    assert "predates" in str(exc.value)
    assert str(cache_dir(mini_source)) in str(exc.value)


def test_stale_dataset_is_refused_by_every_accessor(mini_source: LocalDirSource) -> None:
    ControlStore.open(mini_source)
    (cache_dir(mini_source) / "controls" / "k562" / "cell_ids.txt").unlink()
    cs = ControlStore.open(mini_source)
    calls: tuple[Callable[[str], object], ...] = (
        cs.genes,
        cs.n_cells,
        lambda d: cs.cell(d, 0),
        lambda d: cs.prompt_sentence(d, 0),
        lambda d: cs.cell_id(d, 0),
    )
    for call in calls:
        with pytest.raises(StaleCacheError):
            call("k562")


def test_a_stale_dataset_does_not_taint_an_intact_one(mini_source: LocalDirSource) -> None:
    ControlStore.open(mini_source)
    (cache_dir(mini_source) / "controls" / "k562" / "cell_ids.txt").unlink()
    cs = ControlStore.open(mini_source)
    assert cs.cell_id("tahoe", 0)


def test_the_schema_was_bumped_for_the_cell_ids_layout() -> None:
    assert SCHEMA >= 2


def test_following_the_stale_cache_remedy_actually_repairs_it(mini_source: LocalDirSource) -> None:
    ControlStore.open(mini_source)
    (cache_dir(mini_source) / "controls" / "k562" / "cell_ids.txt").unlink()
    with pytest.raises(StaleCacheError) as exc:
        ControlStore.open(mini_source).cell_id("k562", 0)

    shutil.rmtree(exc.value.path)  # exactly what the error says to delete

    repaired = ControlStore.open(mini_source)
    assert set(repaired.datasets()) == set(MINI_DATASETS)
    assert repaired.cell_id("k562", 0) == "k562_ctrl_0"
