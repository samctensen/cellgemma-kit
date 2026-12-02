"""Stage two of CellGemma: a per-dataset MLP that turns a ranked gene list into expression values.

This is a NumPy port of the model card's ``ExpressionDecoder`` so the library needs no torch.
Because a wrong number here changes nothing upstream (the prompt and gene list are unaffected),
the port is pinned to the card's own output by the golden fixtures in ``tests/fixtures/golden``.
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import numpy as np
import numpy.typing as npt
from safetensors.numpy import load_file as _load_file  # pyright: ignore[reportUnknownVariableType]

from cellgemma_kit.constants import TASK_MEAN_GLOBAL_RESIDUAL
from cellgemma_kit.errors import (
    AssetNotFoundError,
    AssetSchemaError,
    ContextMismatchError,
    TruncatedOutputError,
    ValidationError,
)
from cellgemma_kit.parse import RankedResponse

if TYPE_CHECKING:  # these import this module at runtime, so only the checker may see them here
    from cellgemma_kit.context import DecoderContext
    from cellgemma_kit.prediction import Prediction
    from cellgemma_kit.prompt import Prompt
    from cellgemma_kit.runners.base import GenerationConfig

Float32Array = npt.NDArray[np.float32]


def load_file(path: Path) -> dict[str, Float32Array]:
    """Read a safetensors file as NumPy arrays; every tensor in a decoder is float32."""
    return cast("dict[str, Float32Array]", _load_file(path))


# nn.BatchNorm1d's default ``eps``. It is a constructor argument, not a tensor, so it is absent
# from the safetensors; the card builds ``BatchNorm1d(input_dim + 1)`` and so uses the default.
_BN_EPS = np.float32(1e-5)

# The card's output transform: ``eps`` offsets the control away from zero and is added at the end.
_OUT_EPS = np.float32(1e-6)
_MAX_EXP_ARG = np.float32(88.0)

# Checkpoint layout: mlp.0 is the BatchNorm, then (Linear, ReLU) pairs at 1,3,5,..., then the
# final Linear. ``bn0.*`` is the same module registered a second time under another name.
_BN_FIELDS = ("weight", "bias", "running_mean", "running_var")


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    """The shape of a decoder, as stored in ``config.json``."""

    input_dim: int
    hidden_dims: tuple[int, ...]

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        path = Path(path)
        if not path.is_file():
            message = f"decoder config {str(path)!r} does not exist"
            raise AssetNotFoundError(message)
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            message = f"{path}: not readable JSON ({exc})"
            raise AssetSchemaError(message) from exc
        fields = cast("dict[str, object]", raw) if isinstance(raw, dict) else {}
        input_dim = fields.get("input_dim")
        hidden = fields.get("hidden_dims")
        if (
            not isinstance(input_dim, int)
            or not _is_positive_int(input_dim)
            or not isinstance(hidden, list)
        ):
            message = f"{path}: expected positive integer 'input_dim' and a list 'hidden_dims'"
            raise AssetSchemaError(message)
        widths = cast("list[object]", hidden)
        if not all(isinstance(h, int) and _is_positive_int(h) for h in widths):
            message = f"{path}: 'hidden_dims' must hold positive integers"
            raise AssetSchemaError(message)
        return cls(input_dim=input_dim, hidden_dims=tuple(cast("list[int]", widths)))


def _count_non_finite(array: Float32Array) -> int:
    return int(array.size - int(np.isfinite(array).sum()))


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require(
    weights: dict[str, Float32Array], name: str, shape: tuple[int, ...], source: str
) -> Float32Array:
    tensor = weights.get(name)
    if tensor is None:
        message = f"{source}: tensor {name!r} is missing"
        raise AssetSchemaError(message)
    if tensor.shape != shape:
        message = f"{source}: tensor {name!r} has shape {tensor.shape}, expected {shape}"
        raise AssetSchemaError(message)
    if not bool(np.isfinite(tensor).all()):
        message = f"{source}: tensor {name!r} is not finite; the file may be corrupt"
        raise AssetSchemaError(message)
    return tensor.astype(np.float32, copy=False)


class ExpressionDecoder:
    """``BatchNorm -> (Linear, ReLU)* -> Linear`` followed by the card's control-scaled output."""

    def __init__(
        self,
        config: DecoderConfig,
        weights: dict[str, Float32Array],
        *,
        source: str = "decoder weights",
        dataset: str | None = None,
    ) -> None:
        self._config = config
        self._dataset = dataset
        width = config.input_dim + 1  # the control value is concatenated onto the features
        bn = {f: _require(weights, f"mlp.0.{f}", (width,), source) for f in _BN_FIELDS}
        if bool((bn["running_var"] < 0).any()):
            message = f"{source}: tensor 'mlp.0.running_var' is negative; the file may be corrupt"
            raise AssetSchemaError(message)
        for field in _BN_FIELDS:
            alias = weights.get(f"bn0.{field}")
            if alias is not None and (
                alias.shape != bn[field].shape or not bool((alias == bn[field]).all())
            ):
                message = f"{source}: 'bn0.{field}' and 'mlp.0.{field}' differ; which is meant?"
                raise AssetSchemaError(message)
        # Eval-mode BatchNorm is a per-feature affine map; fold it once.
        scale = bn["weight"] / np.sqrt(bn["running_var"] + _BN_EPS)
        self._bn_scale: Float32Array = scale.astype(np.float32)
        self._bn_shift: Float32Array = (bn["bias"] - bn["running_mean"] * scale).astype(np.float32)

        dims = (width, *config.hidden_dims, 1)
        self._layers: list[tuple[Float32Array, Float32Array]] = []
        for i, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
            index = 1 + 2 * i
            self._layers.append(
                (
                    _require(weights, f"mlp.{index}.weight", (d_out, d_in), source),
                    _require(weights, f"mlp.{index}.bias", (d_out,), source),
                )
            )

    @classmethod
    def from_files(
        cls, config_path: str | Path, weights_path: str | Path, *, dataset: str | None = None
    ) -> Self:
        config = DecoderConfig.from_file(config_path)
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            message = f"decoder weights {str(weights_path)!r} do not exist"
            raise AssetNotFoundError(message)
        try:
            weights = load_file(weights_path)
        except Exception as exc:
            message = f"{weights_path}: not a readable safetensors file ({exc})"
            raise AssetSchemaError(message) from exc
        return cls(config, weights, source=str(weights_path), dataset=dataset)

    @property
    def dataset(self) -> str | None:
        """Which dataset's checkpoint this was loaded from, if the loader said.

        Every decoder is 12 wide, so shapes cannot tell two apart; provenance can.
        """
        return self._dataset

    @property
    def config(self) -> DecoderConfig:
        return self._config

    def __call__(self, features: Float32Array, control: Float32Array) -> Float32Array:
        """Residual expression for each row: ``features`` is (n, input_dim), ``control`` is (n,)."""
        feats = self._checked(features, control)
        ctrl = np.asarray(control, dtype=np.float32)
        h = np.empty((feats.shape[0], feats.shape[1] + 1), dtype=np.float32)
        h[:, :-1] = feats
        h[:, -1] = ctrl
        # Overflow in float32 is reported by _output_transform's finite check, not by a warning.
        with np.errstate(over="ignore", invalid="ignore"):
            h = h * self._bn_scale + self._bn_shift
            *hidden, last = self._layers
            for weight, bias in hidden:
                h = np.maximum(h @ weight.T + bias, np.float32(0.0))
            x = (h @ last[0].T + last[1])[:, 0]
        return self._output_transform(x, ctrl)

    def _checked(self, features: Float32Array, control: Float32Array) -> Float32Array:
        shape = tuple(features.shape)
        width = self._config.input_dim
        if len(shape) != 2 or shape[1] != width:  # noqa: PLR2004
            message = f"Decoder features has shape {shape}; expected (n, {width})"
            raise ValidationError(message)
        if tuple(control.shape) != (shape[0],):
            message = (
                f"Decoder control has shape {tuple(control.shape)}; "
                f"expected ({shape[0]},), one per feature row"
            )
            raise ValidationError(message)
        with np.errstate(over="ignore"):  # a float64 beyond float32 range becomes inf, caught below
            feats = np.asarray(features, dtype=np.float32)
            ctrl = np.asarray(control, dtype=np.float32)
        for what, array in (("features", feats), ("control", ctrl)):
            bad = _count_non_finite(array)
            if bad:
                message = f"Decoder {what} holds {bad} value(s) that are not finite"
                raise ValidationError(message)
        negative = int((ctrl < 0).sum())
        if negative:
            # The card's transform is only meaningful for control >= 0 (log1p expression).
            message = f"Decoder control holds {negative} value(s) that are negative"
            raise ValidationError(message)
        return feats

    @staticmethod
    def _output_transform(x: Float32Array, control: Float32Array) -> Float32Array:
        """The card's ELU-like output: ``x`` where positive, else a control-scaled exponential."""
        # NaN fails every comparison below and would be skipped by the masks, coming out as a
        # plausible 1e-6; the card computes every row and returns NaN. We raise instead.
        bad_logits = _count_non_finite(x)
        if bad_logits:
            message = f"Decoder logits has {bad_logits} non-finite value(s) from finite inputs"
            raise ValidationError(message)
        ctrl_safe = control + _OUT_EPS
        nonneg = x >= 0
        ctrl_safe[nonneg] = control[nonneg] - _OUT_EPS
        # Only non-positive logits take the exponential branch. Evaluating it for large positive
        # logits would overflow float32 in a branch ``where`` then discards.
        neg = x <= 0
        neg_delta = np.zeros_like(x)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            exp_term = np.minimum(x[neg] / ctrl_safe[neg], _MAX_EXP_ARG)
            neg_delta[neg] = ctrl_safe[neg] * (np.exp(exp_term) - np.float32(1.0))
        pos = x > 0
        neg_delta[pos] = x[pos]
        out = neg_delta + _OUT_EPS
        bad = _count_non_finite(out)
        if bad:
            message = f"Decoder output has {bad} non-finite value(s) from finite inputs"
            raise ValidationError(message)
        return out


def featurize(response: RankedResponse) -> Float32Array:
    """The decoder's feature matrix: one 12-wide row per kept call, up rows then down rows.

    A thin adapter over ``response.decoder_features()``, which owns the counts: ``n_up`` and
    ``n_down`` include repeated and sign-conflicted tokens, so ``len(response.up)`` is not them.
    This only appends the task one-hot to each row; it must not recount anything.
    """
    rows = response.decoder_features()
    out = np.empty((len(rows), 4 + len(TASK_MEAN_GLOBAL_RESIDUAL)), dtype=np.float32)
    out[:, :4] = np.array(rows, dtype=np.float32).reshape(len(rows), 4)
    out[:, 4:] = np.array(TASK_MEAN_GLOBAL_RESIDUAL, dtype=np.float32)
    return out


def decode(  # noqa: PLR0913
    response: RankedResponse,
    prompt: "Prompt",
    ctx: "DecoderContext",
    *,
    runner: str = "unspecified",
    generation: "GenerationConfig | None" = None,
    runner_validated: bool = True,
    tag: str | None = None,
) -> "Prediction":
    """Turn a parsed response into expression values on ``prompt``'s baseline.

    Refuses a prompt or response built against another decoder, gene list or asset revision,
    and a truncated response (a non-strict parse lets one through, and a cut-off ranking
    decodes every value wrongly). Each decoded residual lands on the gene its own call named;
    genes the model did not name keep their baseline value.

    The result's ``Provenance`` is always built here, from what ``ctx`` and ``prompt`` say, so a
    caller cannot misreport it. The caller supplies only what ``decode`` cannot know: ``runner``
    (a label), ``generation`` (``None`` records the default ``GenerationConfig``) and
    ``runner_validated``, whether the runner has verified that the server sees the kit's prompt
    bytes. Its default ``True`` is the pipeline's policy for a runner that does not report one
    (``getattr(runner, "validated", True)``). ``prompt_validated`` is recorded as the prompt's
    own ``validated`` AND ``runner_validated``: either source being unverified is enough.

    ``tag`` is the caller's opaque label and is copied onto the result unchanged.
    """
    # Local imports: prediction and prompt import context, which imports this module.
    from cellgemma_kit.prediction import Prediction, Provenance, kit_version  # noqa: PLC0415
    from cellgemma_kit.runners.base import GenerationConfig  # noqa: PLC0415

    name = ctx.spec.name
    if prompt.genes_fingerprint != ctx.genes.fingerprint:
        message = (
            f"Mismatch in prompt gene fingerprint for decoder {name!r}: "
            f"expected {ctx.genes.fingerprint}, got {prompt.genes_fingerprint}. "
            f"The pieces were built from different sources."
        )
        raise ContextMismatchError(message)
    if prompt.decoder != name:
        # Decoders can share a gene list, so the fingerprint alone cannot tell them apart.
        message = (
            f"Mismatch in prompt decoder for decoder {name!r}: "
            f"expected {name}, got {prompt.decoder}. "
            f"The pieces were built from different sources."
        )
        raise ContextMismatchError(message)
    if response.genes_fingerprint != ctx.genes.fingerprint:
        # The calls' gene indices refer to another gene list: every value would land on the
        # wrong gene. Compared whole, not sampled, so lists that agree on the called genes fail.
        message = (
            f"Mismatch in response gene fingerprint for decoder {name!r}: "
            f"expected {ctx.genes.fingerprint}, got {response.genes_fingerprint}. "
            f"The pieces were built from different sources."
        )
        raise ContextMismatchError(message)
    if prompt.revision != ctx.revision:
        message = (
            f"Mismatch in prompt asset revision for decoder {name!r}: "
            f"expected {ctx.revision}, got {prompt.revision}. "
            f"The pieces were built from different sources."
        )
        raise ContextMismatchError(message)
    report = response.report
    if report.truncated:
        raise TruncatedOutputError(n_tokens=report.n_tokens, n_calls=report.n_calls)

    # Row i of featurize() is element i of (*up, *down): take each row's own gene index.
    indices = np.array([c.index for c in (*response.up, *response.down)], dtype=np.intp)
    residual = np.zeros(len(ctx.genes), dtype=np.float32)
    residual[indices] = ctx.decoder(featurize(response), prompt.baseline[indices])
    expression = prompt.baseline + residual
    control = prompt.cell.expression
    lfc = expression - control
    expression.setflags(write=False)
    lfc.setflags(write=False)
    provenance = Provenance(
        kit_version=kit_version(),
        repo=ctx.repo,
        revision=ctx.revision,
        decoder=name,
        genes_fingerprint=ctx.genes.fingerprint,
        runner=runner,
        generation=generation if generation is not None else GenerationConfig(),
        control_origin=prompt.cell.origin,
        prompt_validated=prompt.validated and runner_validated,
    )
    return Prediction(
        genes=ctx.genes,
        control=control,
        baseline=prompt.baseline,
        expression=expression,
        lfc=lfc,
        response=response,
        prompt=prompt,
        provenance=provenance,
        tag=tag,
    )
