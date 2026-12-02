"""The local reference runner: loads CellGemma in-process with ``transformers``.

Importing this module is cheap and needs nothing extra. ``torch`` and ``transformers`` are
imported when a ``TransformersRunner`` is constructed, and their absence raises
``MissingExtraError``. This is the implementation the served path is checked against.
"""

import importlib
import warnings
from collections.abc import Iterable, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, cast

from cellgemma_kit.constants import (
    CONTEXT_TOKENS,
    DEFAULT_REPO,
    DEFAULT_REVISION,
    TURN_PREFIX,
    TURN_SUFFIX,
)
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    ContextOverflowError,
    MissingExtraError,
    RunnerPreflightError,
)
from cellgemma_kit.runners.base import (
    BOS_TOKEN,
    CANARY,
    CANARY_TOKENS,
    STOP_TOKEN,
    GenerationConfig,
    RawGeneration,
)

if TYPE_CHECKING:
    from cellgemma_kit.parse import FinishReason

_EXTRA: Final = "torch"


def _import(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise MissingExtraError(_EXTRA) from exc


def _encode(tokenizer: Any, text: str) -> list[int]:  # noqa: ANN401 - a transformers tokenizer
    """Token ids of ``text`` exactly as written: ``add_special_tokens=False``, no template."""
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _prove_tokenizer(tokenizer: Any) -> tuple[tuple[int, int], int]:  # noqa: ANN401
    """Prove design section 5.1 against the tokenizer; return ``((eos, turn), pad)`` ids.

    Guarantee 4 (no chat template, system prompt or thinking token) needs no check here: the
    runner tokenises the wrapped string itself and never calls ``apply_chat_template``.
    """
    bos = _encode(tokenizer, BOS_TOKEN)
    if len(bos) != 1:
        msg = f"{BOS_TOKEN!r} is not a single token in this tokenizer: {bos}"
        raise RunnerPreflightError(msg)
    wrapper = _encode(tokenizer, f"{TURN_PREFIX}{CANARY}{TURN_SUFFIX}")
    if wrapper[:1] != bos:
        msg = f"BOS is not at position 0 of the wrapped prompt: {wrapper[:4]}"
        raise RunnerPreflightError(msg)
    if wrapper.count(bos[0]) != 1:
        msg = f"the wrapped prompt does not contain exactly one BOS: {wrapper[:4]}"
        raise RunnerPreflightError(msg)

    turn = _encode(tokenizer, STOP_TOKEN)
    if len(turn) != 1:
        msg = f"{STOP_TOKEN!r} is not a single token in this tokenizer: {turn}"
        raise RunnerPreflightError(msg)
    turn_id = tokenizer.convert_tokens_to_ids(STOP_TOKEN)
    if turn_id is None or turn_id == tokenizer.unk_token_id:
        msg = f"{STOP_TOKEN!r} is not a known token in this tokenizer"
        raise RunnerPreflightError(msg)
    if turn_id != turn[0]:
        msg = f"{STOP_TOKEN!r} is id {turn_id} by lookup but {turn[0]} when tokenised"
        raise RunnerPreflightError(msg)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        msg = "this tokenizer has no EOS token, so generation would have one stop condition"
        raise RunnerPreflightError(msg)

    canary = _encode(tokenizer, CANARY)
    if len(canary) != CANARY_TOKENS:
        msg = (
            f"canary {CANARY!r} took {len(canary)} tokens (expected exactly "
            f"{CANARY_TOKENS}): the gene-extended vocabulary is not the one loaded"
        )
        raise RunnerPreflightError(msg)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        msg = "this tokenizer has no pad token, which batched generation needs"
        raise RunnerPreflightError(msg)
    return (eos_id, turn_id), pad_id


def _offloaded_devices(model: Any) -> set[str]:  # noqa: ANN401 - a transformers model
    """Return any offload pseudo-devices ('disk', 'meta') holding parameters of ``model``."""
    found: set[str] = set()
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for target in cast("dict[object, object]", device_map).values():
            if target in {"disk", "meta"}:
                found.add(str(target))
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        for param in cast("Iterable[object]", params_fn()):
            device: object = getattr(param, "device", None)
            if (
                bool(getattr(param, "is_meta", False))
                or getattr(device, "type", None) == "meta"
                or str(device) == "meta"
            ):
                found.add("meta")
                break
    return found


class TransformersRunner:
    """Runs prompts in-process with ``AutoModelForCausalLM``.

    Construction loads the tokenizer, proves design section 5.1 against it, and only then
    loads the weights, so a wrong vocabulary is refused before a multi-gigabyte load:

    1. the wrapper tokenises with exactly one BOS, at position 0;
    2. ``<turn|>`` is a single known token, passed to ``generate`` next to EOS as a stop id;
    3. the canary ``+TP53 -MYC`` tokenises to exactly 4 tokens;
    4. no chat template is applied, because the wrapped string is tokenised directly with
       ``add_special_tokens=False``.

    Batches are left-padded. ``completion_tokens`` counts what the model generated up to and
    including the stop token, never the padding after it. On Apple Silicon Macs, pass
    ``device_map="mps"`` rather than ``"auto"``: ``accelerate`` can silently offload part of
    the 15.5 GB weights to disk/meta under ``"auto"``, stalling generation.
    """

    name = "transformers"

    def __init__(
        self,
        repo: str = DEFAULT_REPO,
        *,
        revision: str = DEFAULT_REVISION,
        device_map: str | dict[str, Any] = "auto",
        dtype: str = "bfloat16",
        batch_size: int = 1,
    ) -> None:
        if batch_size < 1:
            msg = f"batch_size must be at least 1, got {batch_size}"
            raise ValueError(msg)
        torch = _import("torch")
        transformers = _import("transformers")
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype):
            msg = f"dtype {dtype!r} is not a torch dtype name such as 'bfloat16'"
            raise ValueError(msg)  # noqa: TRY004 - a bad argument value, not a bad type
        tokenizer = transformers.AutoTokenizer.from_pretrained(repo, revision=revision)
        tokenizer.padding_side = "left"
        self._stop_ids, self._pad_id = _prove_tokenizer(tokenizer)
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                repo, revision=revision, device_map=device_map, dtype=resolved
            )
        except ImportError as exc:
            # device_map="auto" needs accelerate, which transformers reports as a bare
            # ImportError from its own internals.
            detail = f"loading the model raised ImportError: {exc}; the extra includes accelerate"
            raise MissingExtraError(_EXTRA, detail=detail) from exc
        self._model: Any = model.eval()
        offloaded = _offloaded_devices(self._model)
        if offloaded:
            where = ", ".join(sorted(offloaded))
            warnings.warn(
                f"Model parameters were offloaded to {where} under device_map={device_map!r}; "
                "generation may stall or produce no output. On Apple Silicon Macs, pass "
                "device_map='mps' explicitly if the weights fit in unified memory.",
                CellGemmaKitWarning,
                stacklevel=2,
            )
        self._tokenizer: Any = tokenizer
        self._torch = torch
        self._transformers = transformers
        self._batch_size = batch_size
        self.validated = True

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]:
        prompts = list(wrapped_prompts)
        if not prompts:
            return []
        counts = [
            len(ids) for ids in self._tokenizer(prompts, add_special_tokens=False)["input_ids"]
        ]
        # Every prompt is checked before any batch runs: a late overflow must not follow
        # minutes of generation that the caller then loses.
        for index, count in enumerate(counts):
            if count + config.max_new_tokens > CONTEXT_TOKENS:
                msg = (
                    f"prompt {index} is {count} tokens; with max_new_tokens="
                    f"{config.max_new_tokens} it exceeds the {CONTEXT_TOKENS} window"
                )
                raise ContextOverflowError(msg)
        if config.seed is not None:
            # transformers.set_seed seeds python, numpy and torch for the whole process, not
            # for this runner or this call. That is why ``seed`` lives on GenerationConfig,
            # one value per generate() call, and not on each request.
            self._transformers.set_seed(config.seed)
        out: list[RawGeneration] = []
        for start in range(0, len(prompts), self._batch_size):
            stop = start + self._batch_size
            out.extend(self._generate_batch(prompts[start:stop], counts[start:stop], config))
        return out

    def _generate_batch(
        self, prompts: list[str], counts: list[int], config: GenerationConfig
    ) -> list[RawGeneration]:
        inputs = self._tokenizer(
            prompts, add_special_tokens=False, padding=True, return_tensors="pt"
        ).to(self._model.device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": config.max_new_tokens,
            "do_sample": config.do_sample,
            "eos_token_id": list(self._stop_ids),
            "pad_token_id": self._pad_id,
        }
        if config.do_sample:
            # Sampling knobs only when sampling: transformers warns about ones it ignores.
            kwargs["temperature"] = config.temperature
            # Explicit, so the checkpoint's generation_config.json is not what decides.
            kwargs["top_k"] = config.top_k
            kwargs["top_p"] = config.top_p
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, **kwargs)
        width = inputs["input_ids"].shape[1]
        return [
            self._finish(row[width:], prompt_tokens)
            for row, prompt_tokens in zip(output.tolist(), counts, strict=True)
        ]

    def _finish(self, generated: list[int], prompt_tokens: int) -> RawGeneration:
        stopped_at = next((i for i, t in enumerate(generated) if t in self._stop_ids), None)
        reason: FinishReason = "length" if stopped_at is None else "stop"
        # The stop token is excluded from the text but counted as generated; whatever follows
        # it is padding.
        body = generated if stopped_at is None else generated[:stopped_at]
        kept = len(generated) if stopped_at is None else stopped_at + 1
        return RawGeneration(
            text=self._tokenizer.decode(body, skip_special_tokens=True),
            finish_reason=reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=kept,
        )
