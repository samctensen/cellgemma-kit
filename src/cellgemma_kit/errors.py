"""Exception hierarchy; everything the library raises on purpose derives from CellGemmaKitError."""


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
    """A model-repo asset or derived cache could not be obtained or read."""


class AssetNotFoundError(AssetError):
    """File missing from repo or directory, or offline and not cached."""


class AssetRepoError(AssetError):
    """The configured repo or revision is unknown to the Hub, or gated (caller-caused)."""


class AssetSchemaError(AssetError):
    """JSON, safetensors, or dataset asset content is not shaped or ordered as expected."""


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
    """A request, gene symbol, decoder input, or profile failed input validation."""


class DecoderModalityError(ValidationError):
    """The decoder cannot take this perturbation: wrong modality, or the wrong genetic direction."""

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
    """No knowledge-graph sentence exists for the perturbation."""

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
    """A cell profile is invalid (shape, duplicate gene, NaN/negative, raw counts, too sparse)."""


class ContextOverflowError(ValidationError):
    """The prompt does not fit in the context window."""


class ContextMismatchError(CellGemmaKitError):
    """Pieces from different decoders, gene lists, or asset revisions were combined."""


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
