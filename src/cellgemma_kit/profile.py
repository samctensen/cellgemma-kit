"""The baseline cell a prediction starts from: one expression value per gene of a dataset."""

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from cellgemma_kit.errors import CellGemmaKitWarning, ProfileError
from cellgemma_kit.genes import GeneIndex, normalize_symbol

_SHOWN_SYMBOLS = 5

ExpressionInput = Sequence[float] | npt.NDArray[np.floating]
"""What a profile accepts as input; the stored attribute is always float32."""

Origin = Literal["bundled_control", "user"]
_ORIGINS: tuple[str, ...] = ("bundled_control", "user")

MIN_EXPRESSED_GENES = 200
"""Fewest genes above zero in a profile; only enforced on indexes at least this large."""

# CellGemma was trained on log1p of library-size-normalised values. Even a gene holding the
# whole library (counts per million) is log1p(1e6) ~= 13.8, so nothing above this is log1p
# data, whether it is raw counts (integral) or normalised-but-unlogged (not).
MAX_LOG1P_EXPRESSION = 15.0

# Frames from warnings.warn up to the user's line: _setup, __init__, then the caller of
# CellProfile(...). The factories skip __init__ but add _from_pairs and themselves.
_DIRECT_STACKLEVEL = 3
_FACTORY_STACKLEVEL = 4

_NOT_NUMERIC = "not numeric"
_FLOAT32_MAX = float(np.finfo(np.float32).max)

_USER_WARNING = (
    "Profile built from user data: CellGemma expects pseudobulked, library-size-normalised, "
    "log1p values, and the normalisation must match the decoder's dataset. This cannot be "
    "checked here beyond a scale test; a mismatch gives confident wrong predictions."
)


def _profile_value_error(reason: str, symbols: tuple[str, ...]) -> ProfileError:
    shown = ", ".join(symbols[:_SHOWN_SYMBOLS]) + (
        ", ..." if len(symbols) > _SHOWN_SYMBOLS else ""
    )
    return ProfileError(f"Expression values are {reason} for {len(symbols)} gene(s): {shown}")


def _validate_values(values: npt.NDArray[np.float64], genes: GeneIndex) -> None:
    bad = ~np.isfinite(values)
    reason = "not finite"
    if not bad.any():
        bad = values < 0
        reason = "negative"
    if not bad.any():
        bad = values > _FLOAT32_MAX
        reason = "beyond float32 range"
    if bad.any():
        symbols = tuple(genes.symbols[i] for i, flag in enumerate(bad.tolist()) if flag)
        raise _profile_value_error(reason, symbols)
    maximum = float(values.max(initial=0.0))
    if maximum > MAX_LOG1P_EXPRESSION:
        message = (
            f"Maximum expression {maximum:g} exceeds {MAX_LOG1P_EXPRESSION:g}: this looks like "
            f"raw counts or unlogged normalised values. CellGemma expects pseudobulked, "
            f"library-size-normalised log1p values; apply the same transform as the decoder's "
            f"dataset first"
        )
        raise ProfileError(message)
    required = MIN_EXPRESSED_GENES if len(genes) >= MIN_EXPRESSED_GENES else 1
    expressed = int((values != 0).sum())
    if expressed < required:
        message = (
            f"Only {expressed} genes have expression above zero; at least {required} are required"
        )
        raise ProfileError(message)


@dataclass(frozen=True, eq=False, init=False)
class CellProfile:
    """One expression value per gene, aligned to ``genes``; immutable once built.

    ``coverage`` is the fraction of the dataset's genes the source actually supplied (1.0 for
    bundled controls), not the fraction non-zero after padding. ``label`` is free-form
    provenance, e.g. the control cell id a bundled profile came from.
    """

    genes: GeneIndex
    expression: npt.NDArray[np.float32]
    origin: Origin
    coverage: float
    label: str | None

    def __init__(
        self,
        genes: GeneIndex,
        expression: ExpressionInput,
        origin: Origin,
        coverage: float,
        label: str | None = None,
    ) -> None:
        self._setup(genes, expression, origin, coverage, label, _DIRECT_STACKLEVEL)

    def _setup(  # noqa: PLR0913, PLR0917
        self,
        genes: GeneIndex,
        expression: ExpressionInput,
        origin: Origin,
        coverage: float,
        label: str | None,
        stacklevel: int,
    ) -> None:
        """Validate and store; ``stacklevel`` is relative to this frame's caller chain."""
        if origin not in _ORIGINS:
            message = f"origin must be one of {_ORIGINS}, got {origin!r}"
            raise ValueError(message)
        if not 0.0 <= coverage <= 1.0:
            message = f"coverage must be within [0, 1], got {coverage!r}"
            raise ValueError(message)
        values = np.asarray(expression, dtype=np.float64)
        if values.ndim != 1:
            message = f"expression must be a 1-D vector, got {values.ndim} dimensions"
            raise ValueError(message)
        if values.shape[0] != len(genes):
            message = (
                f"Expression has {values.shape[0]} values but the gene index has {len(genes)}; "
                f"they must align"
            )
            raise ProfileError(message)
        _validate_values(values, genes)
        frozen = values.astype(np.float32)  # always a copy, so the caller's array is not aliased
        frozen.setflags(write=False)
        for name, value in (
            ("genes", genes),
            ("expression", frozen),
            ("origin", origin),
            ("coverage", float(coverage)),
            ("label", label),
        ):
            object.__setattr__(self, name, value)
        if origin == "user":
            warnings.warn(_USER_WARNING, CellGemmaKitWarning, stacklevel=stacklevel)

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, float],
        genes: GeneIndex,
        *,
        min_coverage: float = 0.8,
        label: str | None = None,
    ) -> "CellProfile":
        """Align a symbol-to-value mapping to ``genes``, zero-filling genes it omits.

        Values are coerced with ``float()``, so numeric strings such as ``"1.5"`` are accepted.
        """
        return cls._from_pairs(values.items(), genes, min_coverage, label)

    @classmethod
    def from_vector(
        cls,
        expression: ExpressionInput,
        symbols: Sequence[str],
        genes: GeneIndex,
        *,
        min_coverage: float = 0.8,
        label: str | None = None,
    ) -> "CellProfile":
        """Align ``expression`` (one value per entry of ``symbols``) to ``genes``."""
        if isinstance(symbols, str):
            message = "symbols must be a sequence of gene symbols, not a single str"
            raise TypeError(message)
        if len(expression) != len(symbols):
            message = (
                f"Expression has {len(expression)} values but symbols has {len(symbols)}; "
                f"they must align"
            )
            raise ProfileError(message)
        return cls._from_pairs(zip(symbols, expression, strict=True), genes, min_coverage, label)

    @classmethod
    def _from_pairs(
        cls,
        pairs: Iterable[tuple[str, float]],
        genes: GeneIndex,
        min_coverage: float,
        label: str | None,
    ) -> "CellProfile":
        if not 0.0 <= min_coverage <= 1.0:
            message = f"min_coverage must be within [0, 1], got {min_coverage!r}"
            raise ValueError(message)
        seen: dict[str, str] = {}
        expression = np.zeros(len(genes), dtype=np.float64)
        supplied = 0
        for raw, value in pairs:
            symbol = normalize_symbol(raw)
            if symbol in seen:
                message = (
                    f"Profile entries {seen[symbol]!r} and {raw!r} both normalise to {symbol!r}; "
                    f"refusing to pick one value silently"
                )
                raise ProfileError(message)
            seen[symbol] = raw
            position = genes.get(symbol)
            if position is None:
                continue  # outside this dataset's panel: contributes nothing, counts for nothing
            try:
                expression[position] = float(value)
            except (TypeError, ValueError, OverflowError):
                raise _profile_value_error(_NOT_NUMERIC, (symbol,)) from None
            supplied += 1
        if len(genes) == 0 or supplied / len(genes) < min_coverage:
            coverage = supplied / len(genes) if len(genes) else 0.0
            message = (
                f"Profile supplies {supplied} of the dataset's {len(genes)} genes "
                f"(coverage {coverage:.3g}); the minimum is {min_coverage:g}"
            )
            raise ProfileError(message)
        # float64 on purpose: the constructor validates before narrowing, so overflow is caught
        profile = cls.__new__(cls)
        profile._setup(  # noqa: SLF001
            genes, expression, "user", supplied / len(genes), label, _FACTORY_STACKLEVEL
        )
        return profile
