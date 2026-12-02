"""Exception hierarchy; everything the library raises on purpose derives from CellGemmaKitError."""

from pathlib import Path


class CellGemmaKitError(Exception):
    """Root of every exception this library raises on purpose."""


class CellGemmaKitWarning(UserWarning):
    """Warning category for every relaxation or oddity the library reports instead of raising."""


class MissingExtraError(CellGemmaKitError):
    """An optional dependency group is not installed."""

    def __init__(self, extra: str) -> None:
        self.extra = extra
        super().__init__(
            f"This feature needs the '{extra}' extra. "
            f"Install it with: pip install 'cellgemma-kit[{extra}]'"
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

    def __init__(self, dataset: str, *, available: tuple[str, ...]) -> None:
        self.dataset = dataset
        self.available = available
        super().__init__(
            f"No bundled control cells for {dataset!r}; "
            f"datasets that ship controls: {', '.join(available) or 'none'}"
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


class DecoderModalityError(ValidationError):
    """The decoder does not accept the perturbation's modality."""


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


class ContextOverflowError(ValidationError):
    """The prompt does not fit in the context window."""


class ContextMismatchError(CellGemmaKitError):
    """A profile and decoder context do not describe the same gene set."""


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
    """Generation stopped before the model finished."""


class SuspiciousOutputError(OutputError):
    """Output is empty, or the kept fraction is below threshold."""
