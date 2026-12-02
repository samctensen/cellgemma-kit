import asyncio
import json
import re
import subprocess
import sys

import httpx2
import pytest

from cellgemma_kit.errors import (
    ContextOverflowError,
    GenerationError,
    InvalidFinishReasonError,
    RunnerError,
    RunnerPreflightError,
)
from cellgemma_kit.runners import Runner, ValidatedRunner
from cellgemma_kit.runners.base import GenerationConfig
from cellgemma_kit.runners.http import OpenAICompatRunner

BASE = "http://x/v1"
_SPECIALS = re.compile(r"(<bos>|<turn\|>|<\|turn>)")
_CANARY = "+TP53 -MYC"
REFUSED = "refused"


class FakeServer:
    """A vLLM-shaped server. Each flag breaks exactly one thing, so a preflight test that
    deletes the matching guard sees the constructor succeed and the test fail."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        served_model: str = "m",
        canary_tokens: int = 4,
        tokenize_status: int = 200,
        bos_alone_pair: bool = False,
        bos_prefix_doubled: bool = False,
        bos_not_first: bool = False,
        turn_split: bool = False,
        completion_extra_tokens: int = 0,
        omit_usage: bool = False,
        finish_reason: str = "stop",
        fail_completions: int = 0,
        fail_status: int = 503,
        connection_failures: int = 0,
        completion_status: int = 200,
        completion_body: object = None,
        tokenize_body: object = None,
        models_text: str | None = None,
    ) -> None:
        self.served_model = served_model
        self.canary_tokens = canary_tokens
        self.tokenize_status = tokenize_status
        self.bos_alone_pair = bos_alone_pair
        self.bos_prefix_doubled = bos_prefix_doubled
        self.bos_not_first = bos_not_first
        self.turn_split = turn_split
        self.completion_extra_tokens = completion_extra_tokens
        self.omit_usage = omit_usage
        self.finish_reason = finish_reason
        self.fail_completions = fail_completions
        self.fail_status = fail_status
        self.connection_failures = connection_failures
        self.completion_status = completion_status
        self.completion_body = completion_body
        self.tokenize_body = tokenize_body
        self.models_text = models_text
        self.requests: list[httpx2.Request] = []
        self.attempts = 0
        self._base = 0

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self)

    def arm(self) -> None:
        """Start counting generation attempts from here (construction ran the preflight)."""
        self._base = self.attempts

    @property
    def generation_attempts(self) -> int:
        return self.attempts - self._base

    @property
    def last(self) -> httpx2.Request:
        return self.requests[-1]

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    def completion_bodies(self) -> list[dict[str, object]]:
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/completions")]

    def tokenise(self, prompt: str) -> list[int]:
        if self.bos_alone_pair and prompt == "<bos>":
            return [2, 2]
        ids: list[int] = []
        for part in _SPECIALS.split(prompt):
            if part == "<bos>":
                ids.append(2)
            elif part == "<turn|>":
                ids.extend([60, 61] if self.turn_split else [106])
            elif part == "<|turn>":
                ids.append(105)
            else:
                ids.extend(self._plain(part))
        if prompt.startswith("<bos>") and len(prompt) > len("<bos>"):
            if self.bos_prefix_doubled:
                ids.insert(0, 2)
            if self.bos_not_first:
                ids.insert(0, 9)
        return ids

    def _plain(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in re.split(f"({re.escape(_CANARY)})", text):
            if piece == _CANARY:
                out.extend(range(1000, 1000 + self.canary_tokens))
            else:
                out.extend(ord(c) for c in piece)
        return out

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/models"):
            return self._models()
        if path.endswith("/tokenize"):
            if self.tokenize_status != 200:
                return httpx2.Response(self.tokenize_status, json={"detail": "Not Found"})
            if self.tokenize_body is not None:
                return httpx2.Response(200, json=self.tokenize_body)
            tokens = self.tokenise(json.loads(request.content)["prompt"])
            return httpx2.Response(200, json={"count": len(tokens), "tokens": tokens})
        if path.endswith("/completions"):
            return self._completion(request)
        return httpx2.Response(404)

    def _models(self) -> httpx2.Response:
        if self.models_text is not None:
            return httpx2.Response(200, text=self.models_text)
        return httpx2.Response(200, json={"data": [{"id": self.served_model}]})

    def _completion(self, request: httpx2.Request) -> httpx2.Response:
        self.attempts += 1
        n = self.generation_attempts
        if n <= self.connection_failures:
            raise httpx2.ConnectError(REFUSED, request=request)
        if n <= self.connection_failures + self.fail_completions:
            return httpx2.Response(self.fail_status)
        if self.completion_status != 200:
            return httpx2.Response(self.completion_status, json={"error": "bad"})
        if self.completion_body is not None:
            return httpx2.Response(200, json=self.completion_body)
        prompt = json.loads(request.content)["prompt"]
        body: dict[str, object] = {
            "choices": [{"text": f"echo:{prompt}", "finish_reason": self.finish_reason}]
        }
        if not self.omit_usage:
            body["usage"] = {
                "prompt_tokens": len(self.tokenise(prompt)) + self.completion_extra_tokens,
                "completion_tokens": 3,
            }
        return httpx2.Response(200, json=body)


def make(server: FakeServer, **kwargs: object) -> OpenAICompatRunner:
    runner = OpenAICompatRunner(BASE, model="m", transport=server.transport, **kwargs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    server.arm()
    return runner


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OpenAICompatRunner, "_BACKOFF_S", 0.0)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def ready(server: FakeServer) -> OpenAICompatRunner:
    return make(server)


# --- request shaping ----------------------------------------------------------------------


def test_posts_to_completions_never_chat_completions(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["<bos>x"], GenerationConfig())
    assert server.last.url.path == "/v1/completions"
    assert not any("chat" in p for p in server.paths())


def test_request_body_carries_stop_and_add_special_tokens_false(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["<bos>x"], GenerationConfig(seed=3, max_new_tokens=77, temperature=0.3))
    body = json.loads(server.last.content)
    assert body["stop"] == ["<turn|>"]
    assert body["add_special_tokens"] is False
    assert body["seed"] == 3
    assert body["model"] == "m"
    assert body["prompt"] == "<bos>x"
    assert body["max_tokens"] == 77
    assert body["temperature"] == 0.3


def test_request_body_pins_top_k_and_top_p_explicitly(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["<bos>x"], GenerationConfig())
    body = json.loads(server.last.content)
    assert (body["top_k"], body["top_p"]) == (64, 0.95)
    ready.generate(["<bos>x"], GenerationConfig(top_k=5, top_p=0.5))
    body = json.loads(server.last.content)
    assert (body["top_k"], body["top_p"]) == (5, 0.5)


def test_greedy_requests_omit_top_k_and_top_p(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["<bos>x"], GenerationConfig(do_sample=False))
    body = json.loads(server.last.content)
    assert body["temperature"] == 0
    assert not {"top_k", "top_p"} & body.keys()


def test_do_sample_false_sends_temperature_zero(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["<bos>x"], GenerationConfig(do_sample=False, temperature=0.9))
    assert json.loads(server.last.content)["temperature"] == 0


def test_no_seed_means_no_seed_field(server: FakeServer, ready: OpenAICompatRunner) -> None:
    ready.generate(["<bos>x"], GenerationConfig())
    assert "seed" not in json.loads(server.last.content)


def test_results_follow_prompt_order_and_carry_usage(ready: OpenAICompatRunner) -> None:
    out = ready.generate(["<bos>a", "<bos>bb", "<bos>ccc"], GenerationConfig())
    assert [o.text for o in out] == ["echo:<bos>a", "echo:<bos>bb", "echo:<bos>ccc"]
    assert out[0].prompt_tokens == 2
    assert out[0].completion_tokens == 3


def test_finish_reason_length_is_surfaced_not_hidden() -> None:
    runner = make(FakeServer(finish_reason="length"))
    assert runner.generate(["<bos>x"], GenerationConfig())[0].finish_reason == "length"


def test_an_unknown_finish_reason_is_refused_not_coerced() -> None:
    runner = make(FakeServer(finish_reason="abort"))
    with pytest.raises(InvalidFinishReasonError):
        runner.generate(["<bos>x"], GenerationConfig())


def test_api_key_is_sent_as_a_bearer_token_and_only_when_given() -> None:
    keyed = FakeServer()
    make(keyed, api_key="sekret").generate(["<bos>x"], GenerationConfig())
    assert {r.headers.get("authorization") for r in keyed.requests} == {"Bearer sekret"}
    bare = FakeServer()
    make(bare).generate(["<bos>x"], GenerationConfig())
    assert all("authorization" not in r.headers for r in bare.requests)


@pytest.mark.parametrize("base", ["http://x/v1", "http://x/v1/"])
def test_tokenize_lives_beside_v1_not_under_it(base: str) -> None:
    server = FakeServer()
    OpenAICompatRunner(base, model="m", transport=server.transport)
    assert "/tokenize" in server.paths()
    assert "/v1/tokenize" not in server.paths()
    assert server.paths()[0] == "/v1/models"


def test_every_tokenize_request_names_the_model_and_adds_no_special_tokens() -> None:
    server = FakeServer()
    make(server).generate(["<bos>x"], GenerationConfig())
    bodies = [json.loads(r.content) for r in server.requests if r.url.path == "/tokenize"]
    assert len(bodies) == 4 + 1  # four preflight probes, then the prompt's own count
    assert all(b["add_special_tokens"] is False and b["model"] == "m" for b in bodies)


@pytest.mark.parametrize("body", [{}, {"tokens": "no"}, {"tokens": [1, "a"]}, [1, 2]])
def test_preflight_refuses_a_tokenize_answer_without_a_token_list(body: object) -> None:
    with pytest.raises(RunnerPreflightError, match="no token list"):
        make(FakeServer(tokenize_body=body))


def test_generation_refuses_a_tokenize_answer_without_a_token_list() -> None:
    server = FakeServer()
    runner = make(server)
    server.tokenize_body = {"count": 3}
    with pytest.raises(GenerationError, match="no token list"):
        runner.generate(["<bos>x"], GenerationConfig())


def test_a_runner_with_a_name_satisfies_the_protocols(ready: OpenAICompatRunner) -> None:
    assert isinstance(ready, Runner)
    assert isinstance(ready, ValidatedRunner)
    assert ready.name


# --- preflight: one violated guarantee per fixture ----------------------------------------


def test_a_healthy_server_passes_preflight_and_is_validated(ready: OpenAICompatRunner) -> None:
    assert ready.validated is True


def test_preflight_fails_when_the_served_model_id_differs() -> None:
    with pytest.raises(RunnerPreflightError, match="model"):
        make(FakeServer(served_model="other"))


def test_preflight_fails_closed_without_a_tokenize_endpoint() -> None:
    with pytest.raises(RunnerPreflightError, match="/tokenize answered 404"):
        make(FakeServer(tokenize_status=404))


def test_preflight_fails_when_bos_alone_is_not_one_token() -> None:
    with pytest.raises(RunnerPreflightError, match="single token"):
        make(FakeServer(bos_alone_pair=True))


def test_preflight_fails_when_the_wrapper_has_two_bos() -> None:
    with pytest.raises(RunnerPreflightError, match="exactly one BOS"):
        make(FakeServer(bos_prefix_doubled=True))


def test_preflight_fails_when_bos_is_not_at_position_zero() -> None:
    with pytest.raises(RunnerPreflightError, match="position 0"):
        make(FakeServer(bos_not_first=True))


def test_preflight_fails_when_the_stop_token_is_not_one_token() -> None:
    with pytest.raises(RunnerPreflightError, match="<turn\\|>"):
        make(FakeServer(turn_split=True))


@pytest.mark.parametrize("count", [3, 5, 6, 10])
def test_preflight_fails_when_the_canary_is_not_exactly_four_tokens(count: int) -> None:
    with pytest.raises(RunnerPreflightError, match="gene-extended vocabulary"):
        make(FakeServer(canary_tokens=count))


def test_preflight_fails_when_the_generation_path_adds_tokens() -> None:
    with pytest.raises(RunnerPreflightError, match="template"):
        make(FakeServer(completion_extra_tokens=1))


def test_preflight_fails_closed_when_the_server_reports_no_usage() -> None:
    with pytest.raises(RunnerPreflightError, match="template"):
        make(FakeServer(omit_usage=True))


def test_preflight_wraps_a_200_that_is_not_json() -> None:
    with pytest.raises(RunnerPreflightError, match="did not return JSON"):
        make(FakeServer(models_text="<html>proxy</html>"))


def test_the_preflight_probe_asks_for_exactly_one_token() -> None:
    server = FakeServer()
    make(server)
    (probe,) = server.completion_bodies()
    assert probe["max_tokens"] == 1
    assert probe["prompt"] == "<bos><|turn>user\n+TP53 -MYC<turn|>\n<|turn>model\n"
    assert probe["stop"] == ["<turn|>"]
    assert probe["add_special_tokens"] is False


def test_preflight_wraps_a_transport_failure() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(REFUSED, request=request)

    with pytest.raises(RunnerPreflightError):
        OpenAICompatRunner(BASE, model="m", transport=httpx2.MockTransport(refuse))


def test_preflight_disabled_is_allowed_but_marks_prompts_unvalidated() -> None:
    server = FakeServer(tokenize_status=404, canary_tokens=10, served_model="other")
    runner = make(server, preflight=False)
    assert runner.validated is False
    assert server.requests == []


# --- context budget -----------------------------------------------------------------------


def test_a_huge_max_new_tokens_is_refused_before_any_request(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    before = len(server.requests)
    with pytest.raises(ContextOverflowError):
        ready.generate(["x" * 10], GenerationConfig(max_new_tokens=16_385))
    assert len(server.requests) == before


def test_prompt_plus_max_new_tokens_over_the_window_is_refused_before_generation(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    before = len(server.completion_bodies())
    with pytest.raises(ContextOverflowError, match="prompt 1"):
        ready.generate(["x" * 10, "x" * 85], GenerationConfig(max_new_tokens=16_300))
    assert len(server.completion_bodies()) == before


def test_prompt_plus_max_new_tokens_exactly_at_the_window_is_allowed(
    server: FakeServer, ready: OpenAICompatRunner
) -> None:
    ready.generate(["x" * 84], GenerationConfig(max_new_tokens=16_300))
    assert len(server.completion_bodies()) == 2  # the preflight probe and this one


def test_unvalidated_runner_cannot_count_and_checks_only_max_new_tokens() -> None:
    server = FakeServer()
    runner = make(server, preflight=False)
    runner.generate(["x" * 500], GenerationConfig(max_new_tokens=16_300))
    runner.generate(["x"], GenerationConfig(max_new_tokens=16_384))  # the window itself is allowed
    assert "/tokenize" not in server.paths()
    with pytest.raises(ContextOverflowError):
        runner.generate(["x"], GenerationConfig(max_new_tokens=16_385))


# --- retries ------------------------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 503, 599])
def test_retries_on_every_5xx_but_not_on_a_200(status: int) -> None:
    flaky = FakeServer(fail_status=status)
    runner = make(flaky)
    flaky.fail_completions = 1
    runner.generate(["<bos>x"], GenerationConfig())
    assert flaky.generation_attempts == 2
    clean = FakeServer()
    make(clean).generate(["<bos>x"], GenerationConfig())
    assert clean.generation_attempts == 1


def test_a_200_with_a_length_finish_is_not_retried() -> None:
    server = FakeServer(finish_reason="length")
    make(server).generate(["<bos>x"], GenerationConfig())
    assert server.generation_attempts == 1


def test_retries_on_a_connection_error() -> None:
    server = FakeServer()
    runner = make(server)
    server.connection_failures = 1
    runner.generate(["<bos>x"], GenerationConfig())
    assert server.generation_attempts == 2


def test_retries_are_bounded_and_the_error_says_it_is_retryable() -> None:
    server = FakeServer()
    runner = make(server, max_retries=2)
    server.fail_completions = 100
    with pytest.raises(GenerationError) as caught:
        runner.generate(["<bos>x"], GenerationConfig())
    assert server.generation_attempts == 3
    assert caught.value.retryable is True


def test_zero_retries_means_one_attempt() -> None:
    server = FakeServer()
    runner = make(server, max_retries=0)
    server.fail_completions = 100
    with pytest.raises(GenerationError):
        runner.generate(["<bos>x"], GenerationConfig())
    assert server.generation_attempts == 1


@pytest.mark.parametrize("status", [400, 429, 499])
def test_a_4xx_is_not_retried_and_is_not_retryable(status: int) -> None:
    server = FakeServer()
    runner = make(server)
    server.completion_status = status
    with pytest.raises(GenerationError, match=f"answered {status}") as caught:
        runner.generate(["<bos>x"], GenerationConfig())
    assert server.generation_attempts == 1
    assert caught.value.retryable is False


def test_backoff_doubles_between_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OpenAICompatRunner, "_BACKOFF_S", 1.0)
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    server = FakeServer()
    runner = make(server, max_retries=3)
    server.fail_completions = 100
    monkeypatch.setattr("cellgemma_kit.runners.http.asyncio.sleep", record)
    with pytest.raises(GenerationError):
        runner.generate(["<bos>x"], GenerationConfig())
    assert delays == [1.0, 2.0, 4.0]


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"nothing": 1},
        {"choices": ["not a dict"]},
        {"choices": {"0": 1}},
        ["a list"],
    ],
)
def test_a_200_without_a_usable_choice_is_a_generation_error(body: object) -> None:
    server = FakeServer()
    runner = make(server)
    server.completion_body = body
    with pytest.raises(GenerationError, match="no choices"):
        runner.generate(["<bos>x"], GenerationConfig())


@pytest.mark.parametrize(
    "body",
    [
        {"choices": [{"finish_reason": "stop"}]},
        {"choices": [{"text": None, "finish_reason": "stop"}]},
    ],
)
def test_a_choice_without_text_is_a_generation_error_not_an_empty_generation(
    body: object,
) -> None:
    server = FakeServer()
    runner = make(server)
    server.completion_body = body
    with pytest.raises(GenerationError, match="no text"):
        runner.generate(["<bos>x"], GenerationConfig())


def test_a_200_that_is_not_json_is_a_generation_error() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text="<html>")

    runner = OpenAICompatRunner(
        BASE, model="m", preflight=False, transport=httpx2.MockTransport(handler)
    )
    with pytest.raises(GenerationError, match="not JSON"):
        runner.generate(["<bos>x"], GenerationConfig())


# --- concurrency and event loops ----------------------------------------------------------


class CountingServer:
    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    async def __call__(self, _request: httpx2.Request) -> httpx2.Response:
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0.01)
        self.live -= 1
        return httpx2.Response(
            200, json={"choices": [{"text": "t", "finish_reason": "stop"}], "usage": {}}
        )


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_concurrency_is_bounded_and_actually_reached(limit: int) -> None:
    counting = CountingServer()
    runner = OpenAICompatRunner(
        BASE,
        model="m",
        preflight=False,
        max_concurrency=limit,
        transport=httpx2.MockTransport(counting),
    )
    runner.generate(["<bos>x"] * 10, GenerationConfig())
    assert counting.peak == limit


def test_generate_inside_a_running_loop_names_agenerate(
    ready: OpenAICompatRunner,
) -> None:
    async def inside() -> None:
        ready.generate(["<bos>x"], GenerationConfig())

    with pytest.raises(RunnerError, match="agenerate"):
        asyncio.run(inside())


def test_agenerate_works_inside_a_running_loop(ready: OpenAICompatRunner) -> None:
    async def inside() -> list[str]:
        return [g.text for g in await ready.agenerate(["<bos>x"], GenerationConfig())]

    assert asyncio.run(inside()) == ["echo:<bos>x"]


# --- timeout ------------------------------------------------------------------------------


def test_timeout_s_reaches_both_the_preflight_and_the_generation_client() -> None:
    seen: list[tuple[str, dict[str, float]]] = []
    inner = FakeServer()

    def spy(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.url.path, request.extensions["timeout"]))
        return inner(request)

    runner = OpenAICompatRunner(
        BASE, model="m", timeout_s=12.5, transport=httpx2.MockTransport(spy)
    )
    runner.generate(["<bos>x"], GenerationConfig())
    assert {p for p, _ in seen} >= {"/v1/models", "/v1/completions", "/tokenize"}
    assert all(t == dict.fromkeys(("connect", "read", "write", "pool"), 12.5) for _, t in seen)


# --- construction -------------------------------------------------------------------------


def test_max_concurrency_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_concurrency"):
        OpenAICompatRunner(BASE, model="m", preflight=False, max_concurrency=0)


def test_an_empty_api_key_is_refused_not_sent_as_an_empty_bearer() -> None:
    with pytest.raises(ValueError, match="api_key"):
        OpenAICompatRunner(BASE, model="m", preflight=False, api_key="")


def test_max_retries_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        OpenAICompatRunner(BASE, model="m", preflight=False, max_retries=-1)


def test_without_httpx2_importing_the_module_names_the_extra() -> None:
    code = (
        "import sys; sys.modules['httpx2'] = None\n"
        "from cellgemma_kit.errors import MissingExtraError\n"
        "try:\n"
        "    import cellgemma_kit.runners.http\n"
        "except MissingExtraError as e:\n"
        "    print(e.extra)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "http"
