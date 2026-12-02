"""Response parsing: model text to a ranked gene list, reporting everything it does not keep.

The decoder does not only read which genes were called. For every called gene it is fed the
gene's rank in its direction and the *lengths* of the whole up and down lists
(``[is_up, rank, len(up), len(down)]``), so those three numbers are inputs, not bookkeeping.
The model card's own parser drops unknown genes first and enumerates after, never
deduplicates, and counts every repeat. This module reproduces those numbers exactly
(``RankedResponse.decoder_features`` hands them out so no caller picks a count itself), and
differs from the card in what it *keeps*, not in what it counts:

- A gene that appears more than once keeps its first occurrence, with its first rank. The
  card's ``residual_vec[idxs] = deltas`` lets the last row win by accident of fancy indexing.
- A gene emitted with both signs keeps the first emission. The card builds its rows up then
  down, so the down call wins whichever came first.
- Repeats and conflicting tokens still take a rank and still count toward ``len(up)`` and
  ``len(down)``, exactly as in the card; they are reported, not removed from the features.
"""

import warnings
from dataclasses import dataclass
from itertools import pairwise
from typing import Final, Literal, get_args

from cellgemma_kit.errors import (
    CellGemmaKitWarning,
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
    genes_fingerprint: str  # of the GeneIndex the calls' indices refer to; no default on purpose

    def __post_init__(self) -> None:
        """Refuse accidentally inconsistent values; ``parse_response`` never builds one."""
        report = self.report
        if report.n_calls != len(self.calls):
            message = f"report.n_calls is {report.n_calls} but there are {len(self.calls)} calls"
            raise ValueError(message)
        for direction, total in ((1, report.decoder_n_up), (-1, report.decoder_n_down)):
            ranks = [c.rank for c in self.calls if c.direction == direction]
            if any(b <= a for a, b in pairwise(ranks)):
                message = f"ranks must be unique and increasing within a direction: {ranks}"
                raise ValueError(message)
            if ranks and (ranks[0] < 0 or ranks[-1] >= total):
                message = f"ranks {ranks} do not fit a list of {total} for direction {direction}"
                raise ValueError(message)

    @property
    def up(self) -> tuple[GeneCall, ...]:
        """Up calls, for inspection. Its length is NOT the decoder's ``n_up``: repeats and
        sign-conflicted tokens are dropped here but still counted by the decoder. For features
        use ``decoder_features()`` or ``report.decoder_n_up``."""
        return tuple(c for c in self.calls if c.direction == 1)

    @property
    def down(self) -> tuple[GeneCall, ...]:
        """Down calls, for inspection. Its length is NOT the decoder's ``n_down``: repeats and
        sign-conflicted tokens are dropped here but still counted by the decoder. For features
        use ``decoder_features()`` or ``report.decoder_n_down``."""
        return tuple(c for c in self.calls if c.direction == -1)

    def decoder_features(self) -> tuple[tuple[float, float, float, float], ...]:
        """``(is_up, rank, n_up, n_down)`` per kept call, up rows then down rows (the card's order).

        The counts are the card's ``len(up)`` and ``len(down)``, which include repeated tokens and
        sign-conflicted ones (``+MYC -MYC`` gives n_up=1, n_down=1);
        ``len(self.up)`` is not them. Append ``TASK_MEAN_GLOBAL_RESIDUAL`` for the 12-wide row.
        """
        n_up = float(self.report.decoder_n_up)
        n_down = float(self.report.decoder_n_down)
        return tuple(
            (1.0 if c.direction == 1 else 0.0, float(c.rank), n_up, n_down)
            for group in (self.up, self.down)
            for c in group
        )


def parse_response(
    text: str,
    genes: GeneIndex,
    *,
    finish_reason: FinishReason,
    strict: bool = True,
) -> RankedResponse:
    """Parse ``+GENE`` / ``-GENE`` tokens; raise on truncation or a mostly-unusable output.

    ``finish_reason`` has no default: a cut-off list decodes every value wrongly, and a caller
    that forgets to forward the runner's value would silently turn that guard off.

    With ``strict=False`` each raise becomes a ``CellGemmaKitWarning`` and the response is
    returned with its full report.
    """
    if finish_reason not in _FINISH_REASONS:
        message = (
            f"Unrecognised finish reason {finish_reason!r}; expected one of "
            f"{', '.join(_FINISH_REASONS)}. Map the runner's value onto one of these "
            f"rather than guessing which it meant"
        )
        raise OutputError(message)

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
    return RankedResponse(
        raw_text=text, calls=tuple(calls), report=report, genes_fingerprint=genes.fingerprint
    )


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
