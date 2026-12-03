"""Bundled gene-to-part maps for the CellBench 3D cell visualizer.

Each map groups a decoder's gene list into functional cell parts using the model's own
knowledge-graph clusters (generated once by ``scripts/build_cell_parts.py``). Loading
uses only the standard library so ``import cellgemma_kit`` stays light.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Final, Literal, cast

from cellgemma_kit.errors import AssetSchemaError
from cellgemma_kit.registry import get_decoder

PartGroup = Literal["nucleus", "machinery", "identity"]

_VALID_GROUPS: Final[frozenset[str]] = frozenset({"nucleus", "machinery", "identity"})
_EXPECTED_SCHEMA: Final = 1
_ASSET_SUBPATH: Final = "data/cell_parts.json"


@dataclass(frozen=True, slots=True)
class CellPart:
    """Metadata and resting control activity for one functional cell part."""

    id: str
    name: str
    description: str
    group: PartGroup
    n_genes: int
    resting_activity: float


@dataclass(frozen=True, slots=True)
class CellParts:
    """One decoder's functional cell-part manifest and gene-to-part index."""

    decoder: str
    gene_fingerprint: str
    n_genes: int
    parts: tuple[CellPart, ...]
    _by_symbol: MappingProxyType[str, str] = field(repr=False, compare=False)

    def part_of(self, symbol: str) -> str | None:
        """Return the part id for ``symbol`` (case and surrounding whitespace folded), or None."""
        return self._by_symbol.get(symbol.strip().upper())


def _read_asset_text() -> str:
    try:
        return resources.files("cellgemma_kit").joinpath(_ASSET_SUBPATH).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError, UnicodeDecodeError) as exc:
        message = f"Bundled cell parts asset {_ASSET_SUBPATH!r} could not be read: {exc}"
        raise AssetSchemaError(message) from exc


def _as_dict(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        message = f"cell_parts.json: expected object for {context}"
        raise AssetSchemaError(message)
    return cast("dict[str, object]", value)


@lru_cache(maxsize=1)
def _load_raw() -> dict[str, object]:
    raw_text = _read_asset_text()
    try:
        parsed: object = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        message = f"cell_parts.json is not valid JSON: {exc}"
        raise AssetSchemaError(message) from exc
    data = _as_dict(parsed, "root")
    schema = data.get("schema")
    if schema != _EXPECTED_SCHEMA or isinstance(schema, bool):
        message = f"cell_parts.json: unsupported schema {schema!r} (expected {_EXPECTED_SCHEMA})"
        raise AssetSchemaError(message)
    return data


def _parse_part_defs(raw_parts: object) -> list[tuple[str, str, str, PartGroup]]:
    if not isinstance(raw_parts, list):
        message = "cell_parts.json: 'parts' must be a list"
        raise AssetSchemaError(message)
    defs: list[tuple[str, str, str, PartGroup]] = []
    for entry in cast("list[object]", raw_parts):
        obj = _as_dict(entry, "parts[]")
        pid = obj.get("id")
        name = obj.get("name")
        desc = obj.get("description")
        group = obj.get("group")
        if (
            not isinstance(pid, str)
            or not isinstance(name, str)
            or not isinstance(desc, str)
            or not isinstance(group, str)
            or group not in _VALID_GROUPS
        ):
            message = f"cell_parts.json: invalid part metadata entry {entry!r}"
            raise AssetSchemaError(message)
        defs.append((pid, name, desc, cast("PartGroup", group)))
    return defs


@lru_cache(maxsize=32)
def _load_cached(decoder: str) -> CellParts | None:
    data = _load_raw()
    part_defs = _parse_part_defs(data.get("parts"))
    decoders = _as_dict(data.get("decoders"), "decoders")
    if decoder not in decoders:
        return None
    dec = _as_dict(decoders[decoder], f"decoders.{decoder}")

    fingerprint = dec.get("gene_fingerprint")
    n_genes = dec.get("n_genes")
    if (
        not isinstance(fingerprint, str)
        or not isinstance(n_genes, int)
        or isinstance(n_genes, bool)
    ):
        message = f"cell_parts.json: invalid header for decoder {decoder!r}"
        raise AssetSchemaError(message)

    genes_map = _as_dict(dec.get("genes"), f"decoders.{decoder}.genes")
    rest_map = _as_dict(dec.get("rest"), f"decoders.{decoder}.rest")

    parts: list[CellPart] = []
    by_symbol: dict[str, str] = {}
    for pid, name, desc, group in part_defs:
        if pid not in genes_map:
            continue
        raw_symbols = genes_map[pid]
        if not isinstance(raw_symbols, list):
            message = f"cell_parts.json: genes for {decoder!r}.{pid!r} must be a list"
            raise AssetSchemaError(message)
        symbols = cast("list[object]", raw_symbols)
        for item in symbols:
            if not isinstance(item, str):
                message = f"cell_parts.json: non-string gene symbol in {decoder!r}.{pid!r}"
                raise AssetSchemaError(message)
            by_symbol[item.strip().upper()] = pid

        raw_rest = rest_map.get(pid)
        if isinstance(raw_rest, bool) or not isinstance(raw_rest, int | float):
            message = (
                f"cell_parts.json: missing or invalid resting activity for {decoder!r}.{pid!r}"
            )
            raise AssetSchemaError(message)

        parts.append(
            CellPart(
                id=pid,
                name=name,
                description=desc,
                group=group,
                n_genes=len(symbols),
                resting_activity=float(raw_rest),
            )
        )

    return CellParts(
        decoder=decoder,
        gene_fingerprint=fingerprint,
        n_genes=n_genes,
        parts=tuple(parts),
        _by_symbol=MappingProxyType(by_symbol),
    )


def load_cell_parts(decoder: str) -> CellParts | None:
    """Load the bundled gene-to-part map for ``decoder``, or ``None`` if it has none.

    Raises ``UnknownDecoderError`` if ``decoder`` is not in the registry, and
    ``AssetSchemaError`` if the bundled asset is corrupt or uses an unsupported schema.
    """
    spec = get_decoder(decoder)
    return _load_cached(spec.name)
