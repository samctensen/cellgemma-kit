"""Bundled control cells: example baselines a caller can predict against without their own.

``controls_sample.json`` is large (tens of MB) and covers only some datasets, so it is an
optional asset: it is read, once, when a store is opened, and a caller who supplies their own
profile never opens one. It is **not** where a decoder's gene list comes from; that is
``mean_delta_global.json`` key order. ``genes`` here exists so that order can be
cross-checked against the one dataset-level source that independently lists it.

The JSON is transcoded into one directory per dataset holding ``genes.txt`` (one uppercase
symbol per line), ``cells.npy`` (float32, ``(n_cells, n_genes)``), ``prompts.txt`` (one
precomputed prompt sentence per line) and ``cell_ids.txt`` (one source cell id per line).
Matrices are memory-mapped, so one dataset's cells are read without touching another's.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Self, cast

import numpy as np
from numpy.typing import NDArray

from cellgemma_kit.assets import AssetSource
from cellgemma_kit.assets.cache import build_once, cache_dir, record_manifest
from cellgemma_kit.errors import AssetError, AssetSchemaError, NoBundledControlsError
from cellgemma_kit.genes import GeneIndex

_SOURCE_FILE = "controls_sample.json"
_DIR_NAME = "controls"
_DATASET_FILES = ("genes.txt", "cells.npy", "prompts.txt", "cell_ids.txt")
_DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # becomes a directory name


def _fail(dataset: str, problem: str) -> AssetSchemaError:
    return AssetSchemaError(f"{_SOURCE_FILE}: dataset {dataset!r} {problem}")


def _validated_genes(dataset: str, raw: object) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise _fail(dataset, "has no 'genes' list")
    genes: list[str] = []
    seen: set[str] = set()
    for item in raw:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(item, str):
            raise _fail(dataset, f"has a gene symbol that is not a string: {item!r}")
        symbol = item.strip().upper()
        if not symbol or any(c.isspace() for c in symbol):
            raise _fail(dataset, f"has an unusable gene symbol {item!r} (empty or contains spaces)")
        if symbol in seen:
            raise _fail(dataset, f"lists gene {symbol!r} more than once after uppercasing")
        seen.add(symbol)
        genes.append(symbol)
    return genes


def _single_line(dataset: str, n: int, cell: dict[str, object], key: str) -> str:
    value = cell.get(key)
    if not isinstance(value, str) or "\n" in value or "\r" in value:
        raise _fail(dataset, f"cell {n} has no single-line {key!r} string")
    return value


def _expression_row(
    dataset: str, n: int, cell: dict[str, object], n_genes: int
) -> NDArray[np.float32]:
    found = cell.get("expression")
    if not isinstance(found, list):
        raise _fail(dataset, f"cell {n} has no 'expression' list")
    expression = cast("list[object]", found)
    if len(expression) != n_genes:
        raise _fail(
            dataset, f"cell {n} has {len(expression)} expression values for {n_genes} genes"
        )
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in expression):
        raise _fail(dataset, f"cell {n} has a non-numeric expression value")
    with np.errstate(over="ignore"):  # too large for float32 becomes inf, refused below
        row = np.asarray(expression, dtype=np.float64).astype(np.float32)
    if not np.isfinite(row).all():
        raise _fail(dataset, f"cell {n} has a non-finite expression value")
    if (row < 0).any():
        raise _fail(dataset, f"cell {n} has a negative expression value")
    return row


def _validated_cells(
    dataset: str, raw: object, n_genes: int
) -> tuple[NDArray[np.float32], list[str], list[str]]:
    """The expression matrix, the prompt sentences and the cell ids, all in cell order."""
    if not isinstance(raw, list) or not raw:
        raise _fail(dataset, "has no 'cells' list")
    cells = cast("list[object]", raw)
    matrix = np.empty((len(cells), n_genes), dtype=np.float32)
    sentences: list[str] = []
    ids: list[str] = []
    for n, item in enumerate(cells):
        if not isinstance(item, dict):
            raise _fail(dataset, f"cell {n} is not an object")
        cell = cast("dict[str, object]", item)
        matrix[n] = _expression_row(dataset, n, cell, n_genes)
        sentences.append(_single_line(dataset, n, cell, "prompt_sentence"))
        cell_id = _single_line(dataset, n, cell, "cell_id")
        if not cell_id:
            raise _fail(dataset, f"cell {n} has an empty 'cell_id'")
        ids.append(cell_id)
    return matrix, sentences, ids


def _transcode(source: AssetSource) -> Callable[[Path], None]:
    def build(target: Path) -> None:
        try:
            raw = json.loads(source.path(_SOURCE_FILE).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            message = f"{_SOURCE_FILE} in {source.repo}@{source.revision} is not valid JSON: {exc}"
            raise AssetSchemaError(message) from exc
        if not isinstance(raw, dict):
            message = f"{_SOURCE_FILE} must be a JSON object of dataset to controls"
            raise AssetSchemaError(message)
        for name, entry in raw.items():  # pyright: ignore[reportUnknownVariableType]
            dataset = str(name)  # pyright: ignore[reportUnknownArgumentType]
            if not _DATASET_NAME.fullmatch(dataset) or ".." in dataset:
                raise _fail(dataset, "has a name that cannot be used as a directory")
            if not isinstance(entry, dict):
                raise _fail(dataset, "is not an object with 'genes' and 'cells'")
            genes = _validated_genes(dataset, entry.get("genes"))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            matrix, sentences, ids = _validated_cells(dataset, entry.get("cells"), len(genes))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            out = target / dataset
            out.mkdir()
            (out / "genes.txt").write_text("".join(f"{g}\n" for g in genes), encoding="utf-8")
            (out / "prompts.txt").write_text("".join(f"{s}\n" for s in sentences), encoding="utf-8")
            (out / "cell_ids.txt").write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
            np.save(out / "cells.npy", matrix)  # pyright: ignore[reportUnknownMemberType]
        record_manifest(source, _SOURCE_FILE)

    return build


class ControlStore:
    """Read-only access to the bundled control cells, one memory-mapped matrix per dataset."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._datasets = tuple(sorted(p.name for p in root.iterdir() if p.is_dir()))
        self._genes: dict[str, GeneIndex] = {}
        self._matrices: dict[str, NDArray[np.float32]] = {}
        self._verified: set[str] = set()
        self._lines: dict[tuple[str, str], tuple[str, ...]] = {}

    @classmethod
    def open(cls, source: AssetSource) -> Self:
        """Open the store for ``source``, transcoding ``controls_sample.json`` on first use."""
        return cls(build_once(cache_dir(source) / _DIR_NAME, _transcode(source), directory=True))

    def datasets(self) -> tuple[str, ...]:
        """The datasets that ship control cells; not every decoder has one."""
        return self._datasets

    def _check(self, dataset: str) -> None:
        if dataset not in self._datasets:
            raise NoBundledControlsError(dataset, available=self._datasets)
        if dataset in self._verified:
            return
        missing = tuple(
            f"{dataset}/{f}" for f in _DATASET_FILES if not (self._root / dataset / f).is_file()
        )
        if missing:  # built by an older layout whose SCHEMA was not bumped
            # The rebuild unit is the whole controls directory, not one dataset's subdirectory.
            message = (
                f"The cache at {self._root} is missing {', '.join(missing)}: it predates this "
                f"version of cellgemma-kit. Delete {self._root} and it will be rebuilt."
            )
            raise AssetError(message)
        self._verified.add(dataset)

    def genes(self, dataset: str) -> GeneIndex:
        """The dataset's gene order, which every cell of it is aligned to."""
        self._check(dataset)
        if dataset not in self._genes:
            text = (self._root / dataset / "genes.txt").read_text(encoding="utf-8")
            self._genes[dataset] = GeneIndex.from_symbols(text.split("\n")[:-1])
        return self._genes[dataset]

    def _matrix(self, dataset: str) -> NDArray[np.float32]:
        self._check(dataset)
        if dataset not in self._matrices:
            self._matrices[dataset] = np.load(self._root / dataset / "cells.npy", mmap_mode="r")
        return self._matrices[dataset]

    def n_cells(self, dataset: str) -> int:
        """How many control cells ``dataset`` ships."""
        return int(self._matrix(dataset).shape[0])

    def _check_index(self, dataset: str, index: int) -> None:
        n = self.n_cells(dataset)
        if not 0 <= index < n:
            message = f"control cell {index} is out of range for {dataset!r}, which has {n} cells"
            raise IndexError(message)

    def cell(self, dataset: str, index: int) -> NDArray[np.float32]:
        """One control cell as a read-only float32 vector aligned to ``genes(dataset)``."""
        self._check_index(dataset, index)
        return self._matrix(dataset)[index]

    def _line(self, dataset: str, filename: str, index: int) -> str:
        self._check_index(dataset, index)
        if (dataset, filename) not in self._lines:
            text = (self._root / dataset / filename).read_text(encoding="utf-8")
            self._lines[dataset, filename] = tuple(text.split("\n")[:-1])
        return self._lines[dataset, filename][index]

    def prompt_sentence(self, dataset: str, index: int) -> str:
        """The precomputed ranked-genes sentence the repo ships for this cell."""
        return self._line(dataset, "prompts.txt", index)

    def cell_id(self, dataset: str, index: int) -> str:
        """The source's identifier for this control cell, for tracing provenance."""
        return self._line(dataset, "cell_ids.txt", index)
