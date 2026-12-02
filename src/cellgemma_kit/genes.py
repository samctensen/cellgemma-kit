"""Ordered gene-symbol index; the identity every expression vector and prompt is aligned to."""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field

from cellgemma_kit.errors import UnknownGeneError, ValidationError

_FINGERPRINT_HEX_CHARS = 16


def normalize_symbol(symbol: str) -> str:
    """Strip whitespace and uppercase; no alias, Ensembl or ortholog resolution.

    Raises ValidationError if nothing is left after stripping or if whitespace remains
    inside the symbol (it would split into several tokens in prompts and alias the
    fingerprint's separator).
    """
    folded = _fold(symbol)
    if not folded:
        message = f"Gene symbol {symbol!r} is empty after stripping whitespace"
        raise ValidationError(message)
    if any(c.isspace() for c in folded):
        message = f"Gene symbol {symbol!r} contains internal whitespace"
        raise ValidationError(message)
    return folded


def _reject_bare_str(symbols: object) -> None:
    """Single choke point: a str iterates into characters, which would pass as a valid index."""
    if isinstance(symbols, str):
        message = "symbols must be an iterable of gene symbols, not a single str"
        raise TypeError(message)


def _fold(symbol: str) -> str:
    return symbol.strip().upper()


@dataclass(frozen=True)
class GeneIndex:
    """Ordered, duplicate-free gene symbols with O(1) lookup and a content fingerprint.

    Symbols are normalised on construction. ``fingerprint`` is a deterministic
    function of the ordered symbols, so two indexes can be compared in O(1).
    """

    symbols: tuple[str, ...]
    fingerprint: str = field(init=False, repr=False, compare=False)
    _positions: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _reject_bare_str(self.symbols)
        normalized = tuple(normalize_symbol(s) for s in self.symbols)
        positions: dict[str, int] = {}
        for i, symbol in enumerate(normalized):
            if symbol in positions:
                message = f"Gene symbol {symbol!r} appears more than once after normalisation"
                raise ValidationError(message)
            positions[symbol] = i
        digest = hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()
        object.__setattr__(self, "symbols", normalized)
        object.__setattr__(self, "_positions", positions)
        object.__setattr__(self, "fingerprint", digest[:_FINGERPRINT_HEX_CHARS])

    @classmethod
    def from_symbols(cls, symbols: Iterable[str]) -> "GeneIndex":
        """Build an index from any iterable of symbols, preserving order."""
        _reject_bare_str(symbols)
        return cls(tuple(symbols))

    def __len__(self) -> int:
        return len(self.symbols)

    def __contains__(self, symbol: object) -> bool:
        return isinstance(symbol, str) and _fold(symbol) in self._positions

    def get(self, symbol: str) -> int | None:
        """Position of ``symbol``, or None if absent (blank queries are simply absent)."""
        return self._positions.get(_fold(symbol))

    def position(self, symbol: str) -> int:
        """Position of ``symbol``; raises UnknownGeneError if absent."""
        found = self.get(symbol)
        if found is None:
            raise UnknownGeneError(_fold(symbol))
        return found
