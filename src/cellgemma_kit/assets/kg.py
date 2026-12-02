"""Knowledge-graph sentences, transcoded once from JSON into sqlite for point lookups."""

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Self

from cellgemma_kit.assets import AssetSource
from cellgemma_kit.assets.cache import build_once, cache_dir, record_manifest
from cellgemma_kit.errors import AssetSchemaError, MissingKGSentenceError

_SOURCE_FILE = "kg_sentences.json"
_DB_NAME = "kg.sqlite"


def _fold(symbol: str) -> str:
    # Same folding as genes.normalize_symbol, minus its raising: a lookup answers, it does
    # not reject. Blank or internally spaced queries simply match nothing.
    return symbol.strip().upper()


def _transcode(source: AssetSource) -> Callable[[Path], None]:
    def build(db_path: Path) -> None:
        raw_path = source.path(_SOURCE_FILE)
        try:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            message = f"{_SOURCE_FILE} in {source.repo}@{source.revision} is not valid JSON: {exc}"
            raise AssetSchemaError(message) from exc
        rows = _validated_rows(raw)
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE kg (symbol TEXT PRIMARY KEY, sentence TEXT NOT NULL) WITHOUT ROWID"
            )
            conn.executemany("INSERT INTO kg VALUES (?, ?)", rows)
        record_manifest(source, _SOURCE_FILE)

    return build


def _validated_rows(raw: object) -> list[tuple[str, str]]:
    if not isinstance(raw, dict):
        message = f"{_SOURCE_FILE} must be a JSON object of symbol to sentence"
        raise AssetSchemaError(message)
    rows: dict[str, str] = {}
    for key, sentence in raw.items():  # pyright: ignore[reportUnknownVariableType]
        symbol = _fold(str(key))  # pyright: ignore[reportUnknownArgumentType]
        if not symbol or any(c.isspace() for c in symbol):
            message = f"{_SOURCE_FILE} has an unusable symbol {key!r} (empty or contains spaces)"
            raise AssetSchemaError(message)
        if not isinstance(sentence, str) or not sentence.strip():
            message = f"{_SOURCE_FILE}: sentence for {key!r} is not a non-empty string"
            raise AssetSchemaError(message)
        if symbol in rows:
            message = f"{_SOURCE_FILE} has two keys that are {symbol!r} after uppercasing"
            raise AssetSchemaError(message)
        rows[symbol] = sentence
    return list(rows.items())


class KGStore:
    """Read-only sentence lookup over the transcoded sqlite file.

    Connections are opened per call (a read-only immutable open is cheap), so the store holds
    no handle that could leak or be shared unsafely across threads.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._cache: dict[str, str] = {}

    @classmethod
    def open(cls, source: AssetSource) -> Self:
        """Open the store for ``source``, transcoding ``kg_sentences.json`` on first use."""
        db = build_once(cache_dir(source) / _DB_NAME, _transcode(source), directory=False)
        return cls(db)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro&immutable=1", uri=True)

    def sentence(self, gene: str) -> str:
        """The knowledge-graph sentence for ``gene`` (case and surrounding space ignored).

        Raises ``MissingKGSentenceError`` if there is none, including for a blank query. It
        never returns the bare symbol: the prompt would then be one the model never saw.
        """
        symbol = _fold(gene)
        cached = self._cache.get(symbol)
        if cached is not None:
            return cached
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT sentence FROM kg WHERE symbol = ?", (symbol,)).fetchone()
        if row is None:
            raise MissingKGSentenceError(symbol)
        result = str(row[0])
        self._cache[symbol] = result
        return result

    def __contains__(self, gene: object) -> bool:
        if not isinstance(gene, str):
            return False
        with closing(self._connect()) as conn:
            found = conn.execute("SELECT 1 FROM kg WHERE symbol = ?", (_fold(gene),)).fetchone()
        return found is not None

    def symbols(self) -> Iterator[str]:
        """Every symbol with a sentence, in sorted order."""
        with closing(self._connect()) as conn:
            for (symbol,) in conn.execute("SELECT symbol FROM kg ORDER BY symbol"):
                yield str(symbol)
