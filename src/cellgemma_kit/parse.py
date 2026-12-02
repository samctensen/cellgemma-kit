"""Response parsing: model text to a ranked gene list, reporting everything it does not keep.

The decoder does not only read which genes were called. For every called gene it is fed the
gene's rank in its direction and the *lengths* of the whole up and down lists
(``[is_up, rank, len(up), len(down)]``), so those three numbers are inputs, not bookkeeping.
The model card's own parser drops unknown genes first and enumerates after, never
deduplicates, and counts every repeat. This module reproduces those numbers exactly and
differs from the card in one place only: when a gene appears more than once, the card's
``residual_vec[idxs] = deltas`` lets the last row win by accident of fancy indexing, and the
kit keeps the first occurrence.
"""

import warnings
from dataclasses import dataclass
from typing import Final, Literal, get_args

from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    InvalidFinishReasonError,
    OutputError,
    SuspiciousOutputError,
    TruncatedOutputError,
)
from cellgemma_kit.genes import GeneIndex

FinishReason = Literal["stop", "length"]
Direction = Literal[1, -1]

SUSPICIOUS_KEPT_FRACTION: Final = 0.5

_FINISH_REASONS: Final = get_args(FinishReason)
_SIGNS: Final[dict[str, Direction]] = {"+": 1, "-": -1}


@dataclass(frozen=True, slots=True)
class GeneCall:
    """One gene the model called, at its first occurrence.

    ``rank`` is the card's position in its direction's *filtered* list: unknown genes are
    removed before ranks are assigned, but a repeated or sign-conflicting token still occupies
    a position, because the card counts it. Ranks of kept calls can therefore skip numbers.
    """

    symbol: str
    index: int
    direction: Direction
    rank: int


@dataclass(frozen=True, slots=True)
class ParseReport:
    """Where every token went. ``n_calls`` plus the four lists' lengths equals ``n_tokens``.

    ``decoder_n_up`` and ``decoder_n_down`` are the card's ``len(up)`` and ``len(down)``: the
    known-gene tokens of each sign, repeats and sign conflicts included. They are decoder
    features, so they are not ``len(response.up)``.
    """

    n_tokens: int
    n_calls: int
    unknown: tuple[str, ...]
    malformed: tuple[str, ...]
    duplicates: tuple[str, ...]
    sign_conflicts: tuple[str, ...]
    truncated: bool
    decoder_n_up: int
    decoder_n_down: int

    @property
    def kept_fraction(self) -> float:
        return self.n_calls / self.n_tokens if self.n_tokens else 0.0


@dataclass(frozen=True, slots=True)
class RankedResponse:
    raw_text: str
    calls: tuple[GeneCall, ...]
    report: ParseReport

    @property
    def up(self) -> tuple[GeneCall, ...]:
        return tuple(c for c in self.calls if c.direction == 1)

    @property
    def down(self) -> tuple[GeneCall, ...]:
        return tuple(c for c in self.calls if c.direction == -1)


def parse_response(
    text: str,
    genes: GeneIndex,
    *,
    finish_reason: FinishReason = "stop",
    strict: bool = True,
) -> RankedResponse:
    """Parse ``+GENE`` / ``-GENE`` tokens; raise on truncation or a mostly-unusable output.

    With ``strict=False`` each raise becomes a ``CellGemmaKitWarning`` and the response is
    returned with its full report.
    """
    if finish_reason not in _FINISH_REASONS:
        raise InvalidFinishReasonError(finish_reason, accepted=_FINISH_REASONS)

    tokens = text.split()
    calls: list[GeneCall] = []
    unknown: list[str] = []
    malformed: list[str] = []
    duplicates: list[str] = []
    conflicts: list[str] = []
    first_direction: dict[int, Direction] = {}
    ranked: dict[Direction, int] = {1: 0, -1: 0}

    for token in tokens:
        direction = _SIGNS.get(token[0])
        name = token[1:]
        if direction is None or not name:
            malformed.append(token)
            continue
        index = genes.get(name)
        if index is None:
            unknown.append(name.upper())
            continue
        rank = ranked[direction]
        ranked[direction] = rank + 1
        symbol = genes.symbols[index]
        seen = first_direction.get(index)
        if seen is None:
            first_direction[index] = direction
            calls.append(GeneCall(symbol, index, direction, rank))
        elif seen == direction:
            duplicates.append(symbol)
        else:
            conflicts.append(symbol)

    report = ParseReport(
        n_tokens=len(tokens),
        n_calls=len(calls),
        unknown=tuple(unknown),
        malformed=tuple(malformed),
        duplicates=tuple(duplicates),
        sign_conflicts=tuple(conflicts),
        truncated=finish_reason == "length",
        decoder_n_up=ranked[1],
        decoder_n_down=ranked[-1],
    )
    _enforce(report, strict=strict)
    return RankedResponse(raw_text=text, calls=tuple(calls), report=report)


def _enforce(report: ParseReport, *, strict: bool) -> None:
    problems: list[OutputError] = []
    if report.truncated:
        problems.append(TruncatedOutputError(n_tokens=report.n_tokens, n_calls=report.n_calls))
    if report.kept_fraction < SUSPICIOUS_KEPT_FRACTION:
        problems.append(
            SuspiciousOutputError(
                n_tokens=report.n_tokens,
                n_calls=report.n_calls,
                threshold=SUSPICIOUS_KEPT_FRACTION,
            )
        )
    if strict and problems:
        raise problems[0]
    for problem in problems:
        warnings.warn(str(problem), CellGemmaKitWarning, stacklevel=3)
