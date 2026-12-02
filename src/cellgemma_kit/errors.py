"""Exception hierarchy; everything the library raises on purpose derives from CellGemmaKitError."""

from pathlib import Path

_SHOWN_SYMBOLS = 5


class CellGemmaKitError(Exception):
    """Root of every exception this library raises on purpose."""


class CellGemmaKitWarning(UserWarning):
    """Warning category for every relaxation or oddity the library reports instead of raising."""


class MissingExtraError(CellGemmaKitError):
    """An optional dependency group is not installed."""

    def __init__(self, extra: str, *, detail: str = "") -> None:
        self.extra = extra
        suffix = f" ({detail})" if detail else ""
        super().__init__(
            f"This feature needs the '{extra}' extra. "
            f"Install it from a cellgemma-kit source checkout with: "
            f"pip install -e '.[{extra}]'{suffix}"
        )


class AssetError(CellGemmaKitError):
    """A model-repo asset could not be obtained or read."""


class AssetNotFoundError(AssetError):
    """File missing from repo or directory, or offline and not cached."""


class AssetRepoError(AssetError):
    """The configured repo or revision is unknown to the Hub, or gated (caller-caused)."""


class AssetSchemaError(AssetError):
    """JSON or safetensors content is not shaped as expected."""


class StaleCacheError(AssetError):
    """A derived cache directory lacks files this version of the kit expects.

    It was built by an older layout whose ``SCHEMA`` was not bumped. ``path`` is the whole
    artifact the cache builds and replaces as one unit, so deleting it, and only it, makes the
    next open rebuild; ``missing`` names the absent files relative to it.
    """

    def __init__(self, path: Path, *, missing: tuple[str, ...]) -> None:
        self.path = path
        self.missing = missing
        super().__init__(
            f"The cache at {path} is missing {', '.join(missing)}: it predates this version "
            f"of cellgemma-kit. Delete {path} and it will be rebuilt."
        )


class NoBundledControlsError(AssetError):
    """A bundled control cell was requested from a dataset that ships none."""

    def __init__(self, dataset: str, *, available: tuple[str, ...], instead: str = "") -> None:
        self.dataset = dataset
        self.available = available
        self.instead = instead
        super().__init__(
            f"No bundled control cells for {dataset!r}; "
            f"datasets that ship controls: {', '.join(available) or 'none'}."
            + (f" {instead}" if instead else "")
        )


class GeneOrderMismatchError(AssetSchemaError):
    """A decoder's two independent gene lists disagree, so its control cells would be misaligned.

    ``position`` is the first index at which they differ, or ``None`` when one list is a
    prefix of the other (the lengths then differ).
    """

    def __init__(
        self,
        decoder: str,
        *,
        mean_delta: tuple[str, ...],
        controls: tuple[str, ...],
        position: int | None,
    ) -> None:
        self.decoder = decoder
        self.mean_delta = mean_delta
        self.controls = controls
        self.position = position
        where = (
            f"first differing at position {position}: {mean_delta[position]!r} in "
            f"mean_delta_global.json against {controls[position]!r} in controls_sample.json"
            if position is not None
            else "one is a prefix of the other"
        )
        super().__init__(
            f"Decoder {decoder!r}: mean_delta_global.json lists {len(mean_delta)} genes and "
            f"controls_sample.json lists {len(controls)}, in a different order ({where}). "
            f"Control cells are aligned to the second, so using them would shift every value."
        )


class UnknownDecoderError(CellGemmaKitError):
    """The decoder name is not in the registry."""

    def __init__(self, name: str, *, suggestions: tuple[str, ...] = ()) -> None:
        self.name = name
        self.suggestions = suggestions
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        super().__init__(f"Unknown decoder {name!r}.{hint}")


class UnknownGeneError(CellGemmaKitError):
    """A gene symbol is not in the gene index."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(f"Gene symbol {symbol!r} is not in the gene index")


class ValidationError(CellGemmaKitError):
    """A request or profile failed input validation."""


class DuplicateGeneError(ValidationError):
    """Two entries of a gene list normalise to the same symbol."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(f"Gene symbol {symbol!r} appears more than once after normalisation")


class EmptyGeneSymbolError(ValidationError):
    """A gene symbol is empty or whitespace-only."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        super().__init__(f"Gene symbol {raw!r} is empty after stripping whitespace")


class InternalWhitespaceError(ValidationError):
    """A gene symbol contains whitespace inside it (space, tab, newline)."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        super().__init__(f"Gene symbol {raw!r} contains internal whitespace")


class DecoderShapeError(ValidationError):
    """An array handed to the decoder does not have the shape its checkpoint expects."""

    def __init__(self, what: str, *, actual: tuple[int, ...], expected: str) -> None:
        self.what = what
        self.actual = actual
        self.expected = expected
        super().__init__(f"Decoder {what} has shape {actual}; expected {expected}")


class DecoderInputValueError(ValidationError):
    """Decoder inputs hold values no weights can turn into a meaningful result."""

    def __init__(self, what: str, *, count: int, reason: str = "not finite") -> None:
        self.what = what
        self.count = count
        self.reason = reason
        super().__init__(f"Decoder {what} holds {count} value(s) that are {reason}")


class DecoderNumericError(ValidationError):
    """The decoder's arithmetic went non-finite on finite inputs (float32 overflow).

    The card's transform would propagate NaN or infinity; this refuses instead, because a
    non-finite row that is silently masked becomes a plausible-looking number.
    """

    def __init__(self, stage: str, *, count: int) -> None:
        self.stage = stage
        self.count = count
        super().__init__(f"Decoder {stage} has {count} non-finite value(s) from finite inputs")


class DecoderWeightValueError(AssetSchemaError):
    """A decoder checkpoint tensor holds NaN, infinity, or an impossible value."""

    def __init__(self, tensor: str, *, source: str, reason: str) -> None:
        self.tensor = tensor
        self.source = source
        self.reason = reason
        super().__init__(f"{source}: tensor {tensor!r} is {reason}; the file may be corrupt")


class DecoderModalityError(ValidationError):
    """The decoder cannot take this perturbation: wrong modality, or the wrong genetic direction.

    ``suggestions`` are the decoders that can (empty when none can, as for a combination that
    mixes modalities). ``directions`` is set only for the second case: the typed gene
    perturbations ask for CRISPR knockdown or activation, and the decoder is trained on the
    other, so the prompt label would name something it never saw.
    """

    def __init__(  # noqa: PLR0913
        self,
        decoder: str,
        *,
        needed: tuple[str, ...],
        accepted: tuple[str, ...],
        suggestions: tuple[str, ...],
        combination: bool = False,
        directions: tuple[str, ...] = (),
        decoder_direction: str | None = None,
    ) -> None:
        self.decoder = decoder
        self.needed = needed
        self.accepted = accepted
        self.suggestions = suggestions
        self.combination = combination
        self.directions = directions
        self.decoder_direction = decoder_direction
        if len(directions) > 1:
            head = (
                f"This perturbation asks for both CRISPR {' and '.join(directions)}; "
                f"no decoder is trained on both"
            )
        elif directions:
            head = (
                f"Decoder {decoder!r} is a CRISPR {decoder_direction} decoder but this "
                f"perturbation is a {directions[0]}, which labels the prompt differently from "
                f"the data the decoder was trained on"
            )
        else:
            head = (
                f"Decoder {decoder!r} accepts {', '.join(accepted)} perturbations; this one uses "
                f"{', '.join(needed)}"
            )
        if suggestions:
            tail = f". Decoders that can take it: {', '.join(suggestions)}."
        elif combination:
            tail = "; no decoder accepts this combination."
        else:
            tail = "; no decoder accepts it."
        super().__init__(head + tail)


class MissingKGSentenceError(ValidationError):
    """No knowledge-graph sentence exists for the perturbation.

    Callers must surface this, never substitute the bare symbol: the model was trained on
    knowledge-graph sentences, and a bare symbol is a prompt format it has never seen.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(
            f"No knowledge-graph sentence for gene {symbol!r}; refusing to fall back to the "
            f"bare symbol, which the model was not trained to read"
        )


class PerturbationFormatError(ValidationError):
    """A perturbation field is malformed (empty, newline, bad characters, unknown unit)."""

    def __init__(self, value: object, *, field: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"Perturbation field {field!r} = {value!r}: {reason}")


class ProfileError(ValidationError):
    """A cell profile is invalid (NaN, negative, raw counts, too sparse)."""


class ProfileShapeError(ProfileError):
    """Expression and symbols (or the gene index) do not have matching lengths."""

    def __init__(self, *, expression: int, expected: int, what: str) -> None:
        self.expression = expression
        self.expected = expected
        self.what = what
        super().__init__(
            f"Expression has {expression} values but {what} has {expected}; they must align"
        )


class ProfileDuplicateGeneError(ProfileError):
    """Two profile entries normalise to the same gene, so which value wins would be arbitrary."""

    def __init__(self, symbol: str, *, raw: tuple[str, str]) -> None:
        self.symbol = symbol
        self.raw = raw
        super().__init__(
            f"Profile entries {raw[0]!r} and {raw[1]!r} both normalise to {symbol!r}; "
            f"refusing to pick one value silently"
        )


class ProfileValueError(ProfileError):
    """Expression values that are not finite non-negative numbers."""

    def __init__(self, reason: str, *, symbols: tuple[str, ...]) -> None:
        self.reason = reason
        self.symbols = symbols
        shown = ", ".join(symbols[:_SHOWN_SYMBOLS]) + (
            ", ..." if len(symbols) > _SHOWN_SYMBOLS else ""
        )
        super().__init__(f"Expression values are {reason} for {len(symbols)} gene(s): {shown}")


class ProfileCoverageError(ProfileError):
    """Too few of the dataset's genes were supplied."""

    def __init__(self, *, supplied: int, total: int, min_coverage: float) -> None:
        self.supplied = supplied
        self.total = total
        self.coverage = supplied / total if total else 0.0
        self.min_coverage = min_coverage
        super().__init__(
            f"Profile supplies {supplied} of the dataset's {total} genes "
            f"(coverage {self.coverage:.3g}); the minimum is {min_coverage:g}"
        )


class ProfileScaleError(ProfileError):
    """Values are too large to be log1p of library-size-normalised expression."""

    def __init__(self, *, maximum: float, ceiling: float) -> None:
        self.maximum = maximum
        self.ceiling = ceiling
        super().__init__(
            f"Maximum expression {maximum:g} exceeds {ceiling:g}: this looks like raw counts or "
            f"unlogged normalised values. CellGemma expects pseudobulked, library-size-normalised "
            f"log1p values; apply the same transform as the decoder's dataset first"
        )


class ProfileSparseError(ProfileError):
    """Too few genes have non-zero expression for the profile to describe a cell."""

    def __init__(self, *, expressed: int, required: int) -> None:
        self.expressed = expressed
        self.required = required
        super().__init__(
            f"Only {expressed} genes have expression above zero; at least {required} are required"
        )


class ProfileTargetUnknownError(ProfileError):
    """Library-size normalisation was requested but the decoder's target size is not knowable."""

    def __init__(self, decoder: str) -> None:
        self.decoder = decoder
        super().__init__(
            f"Decoder {decoder!r} ships no bundled control cells, so the library size its "
            f"dataset was normalised to cannot be measured, and guessing one would give "
            f"confident wrong predictions (the two measurable decoders were normalised to 12142 "
            f"for k562 and 1543 for tahoe, so the usual 10000 would be 1.2x and 6.5x off). "
            f"Pass target_sum= if you know it, or normalise and log1p the data yourself and "
            f"pass counts=False"
        )


class ControlIndexError(ValidationError):
    """A bundled control cell was asked for by an index the dataset does not have."""

    def __init__(self, dataset: str, *, index: int, n_controls: int) -> None:
        self.dataset = dataset
        self.index = index
        self.n_controls = n_controls
        super().__init__(
            f"control_index {index} is out of range for {dataset!r}, which bundles "
            f"{n_controls} control cell(s) (valid: 0 to {n_controls - 1})"
        )


class PromptStructureError(ValidationError):
    """A prompt failed re-parsing after assembly: the kit built something it should not have.

    ``invariant`` names the structural rule and ``observed`` what the body actually had. This
    is the last check before a prompt leaves the kit, so reaching it means a rendered field
    (or a bug) broke the template the model was trained on.
    """

    def __init__(self, *, invariant: str, observed: object) -> None:
        self.invariant = invariant
        self.observed = observed
        super().__init__(f"Assembled prompt violates {invariant}: {observed!r}")


class ContextOverflowError(ValidationError):
    """The prompt does not fit in the context window."""


class ContextMismatchError(CellGemmaKitError):
    """A profile and decoder context do not describe the same gene set."""

    DEFAULT_WHAT = "profile gene fingerprint"

    def __init__(
        self, decoder: str, *, expected: str, actual: str, what: str = DEFAULT_WHAT
    ) -> None:
        """``what`` names the quantity compared; ``expected`` and ``actual`` are its two values."""
        self.decoder = decoder
        self.expected = expected
        self.actual = actual
        self.what = what
        if what == self.DEFAULT_WHAT:
            message = (
                f"Profile gene fingerprint {actual} does not match decoder {decoder!r} "
                f"({expected}): it was built for a different gene list"
            )
        else:
            message = (
                f"Mismatch in {what} for decoder {decoder!r}: expected {expected}, got {actual}. "
                f"The pieces were built from different sources."
            )
        super().__init__(message)


class ContextPartsMismatchError(CellGemmaKitError):
    """A decoder context was assembled from pieces that do not belong to one dataset."""

    def __init__(self, decoder: str, *, problem: str) -> None:
        self.decoder = decoder
        self.problem = problem
        super().__init__(f"Decoder context for {decoder!r} is inconsistent: {problem}")


class RunnerError(CellGemmaKitError):
    """A runner failed."""


class RunnerPreflightError(RunnerError):
    """The tokenizer or served-model check failed."""


class GenerationError(RunnerError):
    """Transport or server failure during generation."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class OutputError(CellGemmaKitError):
    """Model output could not be accepted."""


class TruncatedOutputError(OutputError):
    """Generation stopped before the model finished.

    The decoder reads ``len(up)`` and ``len(down)`` as inputs for every gene it decodes, so a
    cut-off list gets a wrong value for every gene, not only the missing tail.
    """

    def __init__(self, *, n_tokens: int, n_calls: int) -> None:
        self.n_tokens = n_tokens
        self.n_calls = n_calls
        super().__init__(
            f"Generation hit the length limit after {n_tokens} token(s), {n_calls} of them usable "
            f"gene calls. The ranked list was cut off, and the decoder takes the list's length as "
            f"an input, so every decoded value would be wrong, not only the missing ones. "
            f"Raise the token limit and generate again."
        )


class SuspiciousOutputError(OutputError):
    """Output is empty, or the kept fraction is below ``threshold``."""

    def __init__(self, *, n_tokens: int, n_calls: int, threshold: float) -> None:
        self.n_tokens = n_tokens
        self.n_calls = n_calls
        self.kept_fraction = n_calls / n_tokens if n_tokens else 0.0
        self.threshold = threshold
        if not n_tokens:
            message = "The model output is empty, so there is no ranked gene list to decode"
        else:
            message = (
                f"Only {n_calls} of {n_tokens} output token(s) were kept as gene calls "
                f"({self.kept_fraction:.0%}; the minimum is {threshold:.0%}). The model is "
                f"emitting genes outside this dataset or no genes at all, which usually means "
                f"the wrong decoder or a broken prompt"
            )
        super().__init__(message)


class InvalidFinishReasonError(CellGemmaKitError):
    """A finish reason other than the two the kit understands.

    Anything unrecognised read as a clean stop would let a truncated list through unchecked.
    """

    def __init__(self, value: object, *, accepted: tuple[str, ...]) -> None:
        self.value = value
        self.accepted = accepted
        super().__init__(
            f"Unrecognised finish reason {value!r}; expected one of {', '.join(accepted)}. "
            f"Map the runner's value onto one of these rather than guessing which it meant"
        )
