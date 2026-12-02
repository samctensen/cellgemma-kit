"""``CellGemma``: the one class a user touches. Everything else in the kit is a part of it."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from cellgemma_kit.assets import AssetSource, default_source
from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.decoder import decode
from cellgemma_kit.errors import CellGemmaKitError, GenerationError, ValidationError
from cellgemma_kit.parse import parse_response
from cellgemma_kit.perturbations import Perturbation
from cellgemma_kit.prediction import Prediction
from cellgemma_kit.profile import CellProfile
from cellgemma_kit.prompt import Prompt, build_prompt
from cellgemma_kit.runners.base import GenerationConfig, Runner


@dataclass(frozen=True, slots=True)
class PredictionRequest:
    """One prediction to make. ``cell=None`` means the bundled control at ``control_index``."""

    perturbation: Perturbation
    decoder: str
    cell: CellProfile | None = None
    control_index: int = 0
    tag: str | None = None  # opaque; echoed back (on a failure) for the caller's bookkeeping


@dataclass(frozen=True, slots=True)
class PredictionFailure:
    """What ``predict_many(on_error="return")`` puts in the slot of a request that failed."""

    request: PredictionRequest
    error: CellGemmaKitError


class _SharedKG:
    """One knowledge-graph store for the whole instance, opened on the first gene."""

    def __init__(self, source: AssetSource) -> None:
        self._source = source
        self._store: KGStore | None = None

    def sentence(self, gene: str) -> str:
        if self._store is None:
            self._store = KGStore.open(self._source)
        return self._store.sentence(gene)


class CellGemma:
    """Prompt, generate, parse and decode, with every check the kit has in between.

    ``strict`` is forwarded to response parsing only (see ``parse_response`` for what it
    relaxes); prompt building has no relaxed mode. The runner must satisfy the ``Runner``
    protocol; one that also reports a ``validated`` attribute may narrow
    ``Provenance.prompt_validated`` to ``False``.
    """

    def __init__(
        self, runner: Runner, *, source: AssetSource | None = None, strict: bool = True
    ) -> None:
        if not isinstance(runner, Runner):  # pyright: ignore[reportUnnecessaryIsInstance]
            message = (
                f"runner must provide `name` and `generate` (see cellgemma_kit.runners.Runner), "
                f"got {type(runner).__name__}"
            )
            raise TypeError(message)
        self._runner = runner
        self._source = source if source is not None else default_source()
        self._strict = strict
        self._contexts: dict[str, DecoderContext] = {}
        self._kg = _SharedKG(self._source)

    def context(self, decoder: str) -> DecoderContext:
        """The decoder's context, loaded once per instance."""
        if decoder not in self._contexts:
            self._contexts[decoder] = load_context(decoder, source=self._source)
        return self._contexts[decoder]

    def predict(
        self,
        perturbation: Perturbation,
        *,
        decoder: str,
        cell: CellProfile | None = None,
        control_index: int = 0,
        generation: GenerationConfig | None = None,
    ) -> Prediction:
        """One prediction: ``predict_many`` with a single request, unwrapped."""
        request = PredictionRequest(perturbation, decoder, cell, control_index)
        (result,) = self.predict_many([request], generation=generation)
        # on_error="raise" never yields a failure, so this narrows without a branch.
        return cast("Prediction", result)

    def predict_many(
        self,
        requests: Sequence[PredictionRequest],
        *,
        generation: GenerationConfig | None = None,
        on_error: Literal["raise", "return"] = "raise",
    ) -> list[Prediction | PredictionFailure]:
        """Predict every request; the result has one entry per request, in request order.

        Every prompt is built and validated before the first ``generate`` call, so a bad
        request at position 900 fails before any generation time is spent. With
        ``on_error="return"`` a request that fails (at validation, or when its output is
        parsed or decoded) becomes a ``PredictionFailure`` in its own slot; the rest still
        run. A failure of the runner itself is never per-request and always raises.
        """
        config = generation if generation is not None else GenerationConfig()
        outcomes: list[Prediction | PredictionFailure | None] = [None] * len(requests)
        # Survivors of validation: (slot in `requests`, prompt). Generation results are
        # positional over this list, which is shorter than `requests` whenever anything failed
        # validation, so they are written back through the slot, never by their own position.
        pending: list[tuple[int, Prompt]] = []
        for slot, request in enumerate(requests):
            try:
                pending.append((slot, self._build(request)))
            except CellGemmaKitError as error:
                if on_error == "raise":
                    raise
                outcomes[slot] = PredictionFailure(request, error)
        if not pending:
            return cast("list[Prediction | PredictionFailure]", outcomes)

        generations = self._runner.generate([p.wrapped for _, p in pending], config)
        if len(generations) != len(pending):
            message = (
                f"runner {self._runner.name!r} returned {len(generations)} generation(s) for "
                f"{len(pending)} prompt(s); results cannot be matched to requests"
            )
            raise GenerationError(message, retryable=False)

        runner_validated = getattr(self._runner, "validated", True)
        for (slot, prompt), raw in zip(pending, generations, strict=True):
            try:
                response = parse_response(
                    raw.text,
                    self.context(prompt.decoder).genes,
                    finish_reason=raw.finish_reason,
                    strict=self._strict,
                )
                outcomes[slot] = decode(
                    response,
                    prompt,
                    self.context(prompt.decoder),
                    runner=self._runner.name,
                    generation=config,
                    runner_validated=runner_validated,
                    tag=requests[slot].tag,
                )
            except CellGemmaKitError as error:
                if on_error == "raise":
                    raise
                outcomes[slot] = PredictionFailure(requests[slot], error)
        return cast("list[Prediction | PredictionFailure]", outcomes)

    def _build(self, request: PredictionRequest) -> Prompt:
        ctx = self.context(request.decoder)
        if request.cell is not None:
            cell = request.cell
        else:
            # A decoder with no controls is left to ctx.control, whose NoBundledControlsError
            # says what to do instead; a range check against zero would only mask it.
            if ctx.spec.has_bundled_controls and not 0 <= request.control_index < ctx.n_controls:
                message = (
                    f"control_index {request.control_index} is out of range for "
                    f"{request.decoder!r}, which bundles {ctx.n_controls} control cell(s) "
                    f"(valid: 0 to {ctx.n_controls - 1})"
                )
                raise ValidationError(message)
            cell = ctx.control(request.control_index)
        return build_prompt(cell, request.perturbation, ctx, kg=self._kg)
