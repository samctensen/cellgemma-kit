"""A runner for a stock OpenAI-compatible completion server (vLLM, SGLang, llama.cpp).

Importing this module needs the ``http`` extra; ``import cellgemma_kit`` does not.
"""

import asyncio
import json
from collections.abc import Coroutine, Sequence
from typing import TYPE_CHECKING, Any, Final, TypeVar, cast

from cellgemma_kit.constants import CONTEXT_TOKENS, TURN_PREFIX, TURN_SUFFIX
from cellgemma_kit.errors import (
    ContextOverflowError,
    GenerationError,
    MissingExtraError,
    RunnerError,
    RunnerPreflightError,
)
from cellgemma_kit.runners.base import GenerationConfig, RawGeneration

if TYPE_CHECKING:
    from cellgemma_kit.parse import FinishReason

try:
    import httpx2
except ImportError as exc:  # pragma: no cover - exercised in a subprocess
    _EXTRA = "http"
    raise MissingExtraError(_EXTRA) from exc

STOP_TOKEN: Final = "<turn|>"  # noqa: S105 - a model token, not a credential
BOS_TOKEN: Final = "<bos>"  # noqa: S105
CANARY: Final = "+TP53 -MYC"
# Measured against the real tokenizer.json at DEFAULT_REVISION (6212145e...): the canary is
# ['+', 'TP53', '▁-', 'MYC'], four tokens. Gene symbols live in the extended range (TP53 is id
# 278352, MYC 277135; vocab 282240 against stock Gemma's 262144) while '+' and '▁-' are stock
# tokens, so a stock vocabulary splits each symbol into two or more pieces and lands at six or
# more. Exact equality, not a ceiling. Re-measure whenever DEFAULT_REVISION moves.
CANARY_TOKENS: Final = 4

_CONNECTION_ERRORS: Final = (
    httpx2.ConnectError,
    httpx2.ConnectTimeout,
    httpx2.RemoteProtocolError,
    httpx2.ReadError,
    httpx2.WriteError,
)
_T = TypeVar("_T")
_OK: Final = 200
_SERVER_ERROR: Final = 500


def _api_root(base_url: str) -> str:
    """The server root: tokenize lives beside ``/v1``, not under it."""
    base = base_url.rstrip("/")
    return base.removesuffix("/v1")


def _obj(value: object) -> dict[str, Any]:
    """A decoded JSON object, or an empty one: callers then see missing keys, not TypeErrors."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _tokens_of(payload: object) -> list[int] | None:
    tokens = _obj(payload).get("tokens")
    if isinstance(tokens, list) and all(isinstance(t, int) for t in cast("list[object]", tokens)):
        return cast("list[int]", tokens)
    return None


async def _gather(work: list[Coroutine[Any, Any, _T]]) -> list[_T]:
    """Run all of ``work``, then raise the first failure: nothing is left running unawaited."""
    results = await asyncio.gather(*work, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return [r for r in results if not isinstance(r, BaseException)]


class OpenAICompatRunner:
    """Runs prompts through ``/v1/completions`` on a stock OpenAI-compatible server.

    The chat endpoint is never used: it would apply a template on top of the wrapper the
    kit already built. With ``preflight=True`` (the default) construction proves design
    section 5.1 against the server and raises ``RunnerPreflightError`` otherwise:

    1. the wrapper tokenises with exactly one BOS, at position 0;
    2. ``<turn|>`` is a single token;
    3. the canary ``+TP53 -MYC`` tokenises to exactly 4 tokens (the gene-extended
       vocabulary is the one loaded);
    4. a one-token completion reports the same prompt length the tokenize endpoint does, so
       neither a chat template nor an extra BOS is added on the generation path.

    ``preflight=False`` skips all of that and sets ``validated = False``. It is the way to
    knowingly use a server that has not been verified. Without a verified tokenizer the
    per-request context check can only refuse ``max_new_tokens`` that alone exceeds the
    window, not the prompt plus ``max_new_tokens``.

    ``generate`` is synchronous and must not be called from inside a running event loop;
    use ``agenerate`` there. ``transport`` exists for tests only (an ``httpx2.MockTransport``
    keeps them off the network) and is not part of the supported API.
    """

    name = "openai-compat"
    _BACKOFF_S = 0.5

    def __init__(  # noqa: PLR0913 - the signature is the contract
        self,
        base_url: str,
        *,
        model: str,
        api_key: str | None = None,
        max_concurrency: int = 8,
        timeout_s: float = 600.0,
        max_retries: int = 2,
        preflight: bool = True,
        transport: Any = None,  # noqa: ANN401 - httpx2 transport; tests only
    ) -> None:
        if max_concurrency < 1:
            msg = f"max_concurrency must be at least 1, got {max_concurrency}"
            raise ValueError(msg)
        if api_key == "":
            msg = "api_key must not be empty; pass None for an unauthenticated server"
            raise ValueError(msg)
        if max_retries < 0:
            msg = f"max_retries must not be negative, got {max_retries}"
            raise ValueError(msg)
        self._v1 = base_url.rstrip("/")
        self._root = _api_root(base_url)
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key is not None else {}
        self._max_concurrency = max_concurrency
        self._timeout = httpx2.Timeout(timeout_s)
        self._max_retries = max_retries
        self._transport = transport
        self.validated = preflight
        if preflight:
            self._preflight()

    # -- preflight -----------------------------------------------------------------------

    def _preflight(self) -> None:
        with httpx2.Client(
            headers=self._headers, timeout=self._timeout, transport=self._transport
        ) as client:
            self._check_model(client)
            wrapper = f"{TURN_PREFIX}{CANARY}{TURN_SUFFIX}"
            wrapper_ids = self._probe_tokenize(client, wrapper)
            self._check_bos(client, wrapper_ids)
            self._check_stop_token(client)
            self._check_canary(client)
            self._check_generation_path(client, wrapper, len(wrapper_ids))

    def _probe(
        self, client: "httpx2.Client", method: str, url: str, body: dict[str, Any] | None
    ) -> Any:  # noqa: ANN401 - decoded JSON
        try:
            response = client.request(method, url, json=body)
        except httpx2.HTTPError as exc:
            msg = f"{url}: {exc!r}"
            raise RunnerPreflightError(msg) from exc
        if response.status_code != _OK:
            msg = (
                f"{url} answered {response.status_code}; the server must expose it so the "
                "prompt can be verified (pass preflight=False to skip, unvalidated)"
            )
            raise RunnerPreflightError(msg)
        try:
            return response.json()
        except ValueError as exc:
            msg = f"{url} did not return JSON"
            raise RunnerPreflightError(msg) from exc

    def _probe_tokenize(self, client: "httpx2.Client", prompt: str) -> list[int]:
        payload = self._probe(
            client,
            "POST",
            f"{self._root}/tokenize",
            {"model": self._model, "prompt": prompt, "add_special_tokens": False},
        )
        tokens = _tokens_of(payload)
        if tokens is None:
            msg = f"{self._root}/tokenize returned no token list for {prompt!r}"
            raise RunnerPreflightError(msg)
        return tokens

    def _check_model(self, client: "httpx2.Client") -> None:
        payload = self._probe(client, "GET", f"{self._v1}/models", None)
        data = _obj(payload).get("data")
        served = (
            [_obj(m).get("id") for m in cast("list[object]", data)]
            if isinstance(data, list)
            else []
        )
        if self._model not in served:
            msg = f"served model id {served!r} does not include the requested model {self._model!r}"
            raise RunnerPreflightError(msg)

    def _check_bos(self, client: "httpx2.Client", wrapper_ids: list[int]) -> None:
        bos = self._probe_tokenize(client, BOS_TOKEN)
        if len(bos) != 1:
            msg = f"{BOS_TOKEN!r} is not a single token on this server: {bos}"
            raise RunnerPreflightError(msg)
        if wrapper_ids[0] != bos[0]:
            msg = f"BOS is not at position 0 of the wrapped prompt: {wrapper_ids[:4]}"
            raise RunnerPreflightError(msg)
        if wrapper_ids.count(bos[0]) != 1:
            msg = f"the wrapped prompt does not contain exactly one BOS: {wrapper_ids[:4]}"
            raise RunnerPreflightError(msg)

    def _check_stop_token(self, client: "httpx2.Client") -> None:
        ids = self._probe_tokenize(client, STOP_TOKEN)
        if len(ids) != 1:
            msg = f"{STOP_TOKEN!r} is not a single token on this server: {ids}"
            raise RunnerPreflightError(msg)

    def _check_canary(self, client: "httpx2.Client") -> None:
        ids = self._probe_tokenize(client, CANARY)
        if len(ids) != CANARY_TOKENS:
            msg = (
                f"canary {CANARY!r} took {len(ids)} tokens (expected exactly "
                f"{CANARY_TOKENS}): the gene-extended vocabulary is not the one loaded"
            )
            raise RunnerPreflightError(msg)

    def _check_generation_path(
        self, client: "httpx2.Client", wrapper: str, expected_tokens: int
    ) -> None:
        payload = self._probe(
            client,
            "POST",
            f"{self._v1}/completions",
            self._completion_body(wrapper, GenerationConfig(max_new_tokens=1)),
        )
        seen = _obj(_obj(payload).get("usage")).get("prompt_tokens")
        if seen != expected_tokens:
            msg = (
                f"the completions path saw {seen!r} prompt tokens where the tokenize endpoint "
                f"counts {expected_tokens}: a chat template, system prompt or extra special "
                "token is being applied"
            )
            raise RunnerPreflightError(msg)

    # -- request shaping -----------------------------------------------------------------

    def _completion_body(self, prompt: str, config: GenerationConfig) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature if config.do_sample else 0,
            "stop": [STOP_TOKEN],
            "add_special_tokens": False,
        }
        if config.seed is not None:
            body["seed"] = config.seed
        return body

    # -- generation ----------------------------------------------------------------------

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.agenerate(wrapped_prompts, config))
        msg = "generate() cannot run inside a running event loop; await agenerate() instead"
        raise RunnerError(msg)

    async def agenerate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]:
        if config.max_new_tokens > CONTEXT_TOKENS:
            msg = (
                f"max_new_tokens={config.max_new_tokens} alone exceeds the "
                f"{CONTEXT_TOKENS}-token window"
            )
            raise ContextOverflowError(msg)
        async with httpx2.AsyncClient(
            headers=self._headers, timeout=self._timeout, transport=self._transport
        ) as client:
            gate = asyncio.Semaphore(self._max_concurrency)
            if self.validated:
                counts = await _gather([self._count(client, gate, p) for p in wrapped_prompts])
                for index, count in enumerate(counts):
                    if count + config.max_new_tokens > CONTEXT_TOKENS:
                        msg = (
                            f"prompt {index} is {count} tokens; with max_new_tokens="
                            f"{config.max_new_tokens} it exceeds the {CONTEXT_TOKENS} window"
                        )
                        raise ContextOverflowError(msg)
            return await _gather([self._complete(client, gate, p, config) for p in wrapped_prompts])

    async def _count(
        self, client: "httpx2.AsyncClient", gate: asyncio.Semaphore, prompt: str
    ) -> int:
        payload = await self._post(
            client,
            gate,
            f"{self._root}/tokenize",
            {"model": self._model, "prompt": prompt, "add_special_tokens": False},
        )
        tokens = _tokens_of(payload)
        if tokens is None:
            msg = f"{self._root}/tokenize returned no token list"
            raise GenerationError(msg, retryable=False)
        return len(tokens)

    async def _complete(
        self,
        client: "httpx2.AsyncClient",
        gate: asyncio.Semaphore,
        prompt: str,
        config: GenerationConfig,
    ) -> RawGeneration:
        payload = await self._post(
            client, gate, f"{self._v1}/completions", self._completion_body(prompt, config)
        )
        choices = _obj(payload).get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            msg = "completions response has no choices"
            raise GenerationError(msg, retryable=False)
        choice = _obj(cast("list[object]", choices)[0])
        text = choice.get("text")
        if not isinstance(text, str):
            msg = "completions response choice has no text"
            raise GenerationError(msg, retryable=False)
        usage = _obj(_obj(payload).get("usage"))
        return RawGeneration(
            text=text,
            # RawGeneration validates the value; the cast only satisfies the type checker.
            finish_reason=cast("FinishReason", choice.get("finish_reason")),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def _post(
        self,
        client: "httpx2.AsyncClient",
        gate: asyncio.Semaphore,
        url: str,
        body: dict[str, Any],
    ) -> Any:  # noqa: ANN401 - decoded JSON
        """POST with bounded concurrency; retry only on connection errors and 5xx."""
        last = "no attempt made"
        for attempt in range(self._max_retries + 1):
            if attempt:
                await asyncio.sleep(self._BACKOFF_S * 2 ** (attempt - 1))
            try:
                async with gate:
                    response = await client.post(url, json=body)
            except _CONNECTION_ERRORS as exc:
                last = repr(exc)
                continue
            if response.status_code >= _SERVER_ERROR:
                last = f"HTTP {response.status_code}"
                continue
            if response.status_code != _OK:
                msg = f"{url} answered {response.status_code}: {response.text[:200]}"
                raise GenerationError(msg, retryable=False)
            try:
                return response.json()
            except json.JSONDecodeError as exc:
                msg = f"{url} returned a 200 that is not JSON"
                raise GenerationError(msg, retryable=False) from exc
        msg = f"{url} failed after {self._max_retries + 1} attempts: {last}"
        raise GenerationError(msg, retryable=True)
