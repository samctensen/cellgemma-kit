"""TransformersRunner against hand-written stand-ins for torch and transformers.

Neither library is installed here, so every test runs against a stub this file defines. A
stub that swallowed ``**kwargs`` would accept any call and prove only that a call was made,
so these are strict: keyword-only signatures with no catch-all, type assertions on what they
receive, and refusals where the real API would refuse. What they cannot establish is spelled
out in the task report: they encode this file's belief about the real signatures.
"""

import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, cast

import pytest

from cellgemma_kit.constants import CONTEXT_TOKENS, DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    ContextOverflowError,
    MissingExtraError,
    RunnerPreflightError,
)
from cellgemma_kit.runners import Runner, ValidatedRunner
from cellgemma_kit.runners.base import GenerationConfig
from cellgemma_kit.runners.transformers import TransformersRunner

PAD, EOS, BOS, UNK, TURN_OPEN, TURN_CLOSE = 0, 1, 2, 3, 105, 106
CANARY_IDS = (20, 21, 22, 23)
CHAR_BASE = 1000
SPECIALS = {PAD: "<pad>", EOS: "<eos>", BOS: "<bos>", UNK: "<unk>", TURN_OPEN: "<|turn>"}


def ch(c: str) -> int:
    return CHAR_BASE + ord(c)


def chars(text: str) -> list[int]:
    return [ch(c) for c in text]


class FakeTensor:
    """The slice of a torch tensor the runner may touch: shape, tolist, to."""

    def __init__(self, rows: list[list[int]], device: str = "cpu") -> None:
        assert len({len(r) for r in rows}) <= 1, "ragged tensor"
        self.rows = rows
        self.device = device

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def tolist(self) -> list[list[int]]:
        return [list(r) for r in self.rows]


class FakeBatch(Mapping[str, FakeTensor]):
    """A BatchEncoding: a mapping that also has ``.to(device)`` returning a batch."""

    def __init__(self, tensors: dict[str, FakeTensor]) -> None:
        self._tensors = tensors

    def __getitem__(self, key: str) -> FakeTensor:
        return self._tensors[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def to(self, device: str) -> "FakeBatch":
        assert isinstance(device, str)
        return FakeBatch({k: FakeTensor(v.rows, device) for k, v in self._tensors.items()})


@dataclass
class Observation:
    """What reached ``model.generate``, recorded before the stub's own strict checks run, so a
    dedicated test still sees it if one of those checks is loosened."""

    names: frozenset[str]
    inference_depth: int
    input_device: str
    mask_device: str
    model_device: str


@dataclass
class GenerateCall:
    kwargs: dict[str, Any]
    prompts: list[list[int]]


@dataclass
class Knobs:
    """Each field breaks exactly one thing; a test names it, so deleting the matching guard
    makes that test fail."""

    canary_tokens: int = 4
    bos_split: bool = False
    bos_not_first: bool = False
    bos_after_turn: bool = False
    turn_split: bool = False
    turn_unknown: bool = False
    convert_none: bool = False
    turn_id_disagrees: bool = False
    no_eos: bool = False
    no_pad: bool = False
    turn_is_special: bool = True
    never_stops: bool = False
    stop_with_eos: bool = False
    inject_special: bool = False
    model_import_error: bool = False
    hf_device_map: dict[str, Any] | None = None
    has_meta_param: bool = False
    reply: Callable[[int], str] = lambda n: f"n{n}"


@dataclass
class World:
    knobs: Knobs
    tokenizer_loads: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    model_loads: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    tokenizer_calls: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    generate_calls: list[GenerateCall] = field(default_factory=list[GenerateCall])
    observations: list[Observation] = field(default_factory=list[Observation])
    set_seed_calls: list[object] = field(default_factory=list[object])
    events: list[str] = field(default_factory=list[str])
    inference_depth: int = 0
    tokenizer: "StubTokenizer | None" = None
    model: "StubModel | None" = None
    torch: "StubTorch | None" = None

    @property
    def stop_id(self) -> int:
        return EOS if self.knobs.stop_with_eos else TURN_CLOSE


class StubTokenizer:
    def __init__(self, world: World) -> None:
        self._w = world
        self.padding_side = "right"  # the hazardous default: the runner must change it
        self.eos_token_id: int | None = None if world.knobs.no_eos else EOS
        self.pad_token_id: int | None = None if world.knobs.no_pad else PAD
        self.unk_token_id: int | None = UNK
        self.chat_template = "{{ messages }}"
        self.chat_template_calls: list[object] = []

    def apply_chat_template(self, *args: object, **kwargs: object) -> object:
        self.chat_template_calls.append((args, kwargs))
        msg = "the runner must never apply a chat template"
        raise AssertionError(msg)

    def convert_tokens_to_ids(self, name: str) -> int | None:
        assert isinstance(name, str)
        k = self._w.knobs
        assert name == "<turn|>", f"unexpected lookup {name!r}"
        if k.convert_none:
            return None
        if k.turn_unknown:
            return UNK
        return 999 if k.turn_id_disagrees else TURN_CLOSE

    def _encode(self, text: str) -> list[int]:
        k = self._w.knobs
        ids: list[int] = []
        if k.bos_not_first and "<|turn>" in text:
            ids.append(7)
        for piece in _SPLIT.split(text):
            if piece == "<bos>":
                ids += [BOS, 4] if k.bos_split else [BOS]
            elif piece == "<|turn>":
                ids += [TURN_OPEN] + ([BOS] if k.bos_after_turn else [])
            elif piece == "<turn|>":
                if k.turn_unknown:
                    ids.append(UNK)
                else:
                    ids += [TURN_CLOSE, 108] if k.turn_split else [TURN_CLOSE]
            elif piece == "+TP53 -MYC":
                ids += list(range(CANARY_IDS[0], CANARY_IDS[0] + k.canary_tokens))
            else:
                ids += chars(piece)
        return ids

    def __call__(
        self,
        text: str | list[str],
        *,
        add_special_tokens: bool,
        padding: bool = False,
        return_tensors: str | None = None,
    ) -> "dict[str, Any] | FakeBatch":
        assert isinstance(add_special_tokens, bool)
        assert isinstance(padding, bool)
        assert return_tensors in (None, "pt")
        self._w.tokenizer_calls.append(
            {"text": text, "add_special_tokens": add_special_tokens, "padding": padding}
        )
        texts = [text] if isinstance(text, str) else text
        assert all(isinstance(t, str) for t in texts)
        encoded = [self._encode(t) for t in texts]
        if add_special_tokens:  # what a real Gemma tokenizer does by default: a second BOS
            encoded = [[BOS, *ids] for ids in encoded]
        if return_tensors is None:
            assert not padding, "padding without tensors is not used by the runner"
            ids = encoded[0] if isinstance(text, str) else encoded
            return {"input_ids": ids}
        width = max(len(e) for e in encoded)
        assert padding or all(len(e) == width for e in encoded), "ragged batch, no padding"
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for e in encoded:
            fill = width - len(e)
            if self.padding_side == "left":
                rows.append([PAD] * fill + e)
                masks.append([0] * fill + [1] * len(e))
            else:
                rows.append(e + [PAD] * fill)
                masks.append([1] * len(e) + [0] * fill)
        return FakeBatch({"input_ids": FakeTensor(rows), "attention_mask": FakeTensor(masks)})

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        assert isinstance(token_ids, list)
        assert all(isinstance(t, int) and not isinstance(t, bool) for t in token_ids)
        assert isinstance(skip_special_tokens, bool)
        out: list[str] = []
        for t in token_ids:
            if t >= CHAR_BASE:
                out.append(chr(t - CHAR_BASE))
            elif t == TURN_CLOSE:
                if not (skip_special_tokens and self._w.knobs.turn_is_special):
                    out.append("<turn|>")
            elif not skip_special_tokens:
                out.append(SPECIALS.get(t, f"<{t}>"))
        return "".join(out)


class StubModel:
    def __init__(self, world: World, *, device: str) -> None:
        self._w = world
        self.device = device
        self.training = True
        if world.knobs.hf_device_map is not None:
            self.hf_device_map = world.knobs.hf_device_map

    def parameters(self) -> Iterator[Any]:
        if self._w.knobs.has_meta_param:
            yield type("_Param", (), {"device": "meta", "is_meta": True})()
            return
        yield type("_Param", (), {"device": self.device, "is_meta": False})()

    def eval(self) -> "StubModel":
        self.training = False
        return self

    def generate(self, **kw: Any) -> FakeTensor:  # noqa: ANN401 - recorded, then checked strictly
        self._w.observations.append(
            Observation(
                names=frozenset(kw),
                inference_depth=self._w.inference_depth,
                input_device=kw["input_ids"].device,
                mask_device=kw["attention_mask"].device,
                model_device=self.device,
            )
        )
        return self._generate(**kw)

    def _generate(  # noqa: PLR0913
        self,
        *,
        input_ids: FakeTensor,
        attention_mask: FakeTensor,
        max_new_tokens: int,
        do_sample: bool,
        eos_token_id: list[int],
        pad_token_id: int,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> FakeTensor:
        w = self._w
        assert not self.training, "generate called on a model left in train mode"
        assert w.inference_depth > 0, "generate called outside torch.inference_mode()"
        assert isinstance(input_ids, FakeTensor)
        assert isinstance(attention_mask, FakeTensor)
        assert input_ids.device == self.device == attention_mask.device, "inputs not moved"
        assert type(max_new_tokens) is int
        assert type(do_sample) is bool
        assert isinstance(eos_token_id, list)
        assert all(type(t) is int for t in eos_token_id)
        assert type(pad_token_id) is int
        if do_sample:
            assert type(temperature) is float
            assert type(top_k) is int
            assert type(top_p) is float
        elif (temperature, top_k, top_p) != (None, None, None):
            msg = "sampling knobs passed with do_sample=False (transformers warns about them)"
            raise AssertionError(msg)
        prompts: list[list[int]] = []
        generated: list[list[int]] = []
        for ids, mask in zip(input_ids.rows, attention_mask.rows, strict=True):
            assert mask == sorted(mask), "right-padded batch given to a decoder-only model"
            prompt = [i for i, m in zip(ids, mask, strict=True) if m]
            prompts.append(prompt)
            generated.append(self._continue(len(prompt), max_new_tokens, eos_token_id))
        width = max(len(g) for g in generated)
        rows = [
            ids + g + [pad_token_id] * (width - len(g))
            for ids, g in zip(input_ids.rows, generated, strict=True)
        ]
        w.events.append("generate")
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
            kwargs["top_k"] = top_k
            kwargs["top_p"] = top_p
        w.generate_calls.append(GenerateCall(kwargs, prompts))
        return FakeTensor(rows, self.device)

    def _continue(self, prompt_tokens: int, cap: int, eos_ids: list[int]) -> list[int]:
        k = self._w.knobs
        if k.never_stops:
            return chars("x" * cap)
        text = chars(k.reply(prompt_tokens))
        if k.inject_special:  # a special token in the middle of the reply
            text = [*text[:1], UNK, *text[1:]]
        if self._w.stop_id not in eos_ids:  # a model told no stop id for this token runs on
            return (text + chars("x" * cap))[:cap]
        return [*text, self._w.stop_id][:cap]


class StubDtype:
    def __init__(self, name: str) -> None:
        self.name = name


class StubTorch(ModuleType):
    def __init__(self, world: World) -> None:
        super().__init__("torch")
        self.dtype = StubDtype
        self.bfloat16 = StubDtype("bfloat16")
        self.float16 = StubDtype("float16")
        self.float32 = StubDtype("float32")
        self._w = world

    @contextmanager
    def inference_mode(self) -> Generator[None]:
        self._w.inference_depth += 1
        try:
            yield
        finally:
            self._w.inference_depth -= 1


class StubTransformers(ModuleType):
    def __init__(self, world: World) -> None:
        super().__init__("transformers")
        w = world

        class AutoTokenizer:
            @classmethod
            def from_pretrained(cls, repo: str, *, revision: str) -> StubTokenizer:
                assert isinstance(repo, str)
                assert isinstance(revision, str)
                w.tokenizer_loads.append({"repo": repo, "revision": revision})
                w.tokenizer = StubTokenizer(w)
                return w.tokenizer

        class AutoModelForCausalLM:
            @classmethod
            def from_pretrained(
                cls, repo: str, *, revision: str, device_map: str | dict[str, Any], dtype: object
            ) -> StubModel:
                assert isinstance(repo, str)
                assert isinstance(revision, str)
                assert isinstance(device_map, (str, dict))
                assert isinstance(dtype, StubDtype), "dtype must be a torch dtype, not a string"
                if w.knobs.model_import_error:
                    msg = "Using a `device_map` requires `accelerate`"
                    raise ImportError(msg)
                w.model_loads.append(
                    {"repo": repo, "revision": revision, "device_map": device_map, "dtype": dtype}
                )
                w.model = StubModel(w, device="stub:0")
                return w.model

        def set_seed(seed: int) -> None:
            assert type(seed) is int
            w.set_seed_calls.append(seed)
            w.events.append(f"set_seed:{seed}")

        self.AutoTokenizer = AutoTokenizer
        self.AutoModelForCausalLM = AutoModelForCausalLM
        self.set_seed = set_seed


_SPLIT = re.compile(r"(<bos>|<\|turn>|<turn\|>|\+TP53 -MYC)")

Install = Callable[..., World]


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> Install:
    def make(**knobs: Any) -> World:  # noqa: ANN401 - forwarded to Knobs, which is typed
        world = World(Knobs(**knobs))
        world.torch = StubTorch(world)
        monkeypatch.setitem(sys.modules, "torch", world.torch)
        monkeypatch.setitem(sys.modules, "transformers", StubTransformers(world))
        return world

    return make


@pytest.fixture
def world(install: Install) -> World:
    return install()


def tokenizer_of(w: World) -> StubTokenizer:
    assert w.tokenizer is not None
    return w.tokenizer


def x_ids(text: str) -> list[int]:
    return [BOS, *chars(text)]


# --- construction: what is loaded, and how --------------------------------------------------


def test_defaults_load_the_pinned_repo_and_revision_for_tokenizer_and_model(world: World) -> None:
    TransformersRunner()
    assert world.tokenizer_loads == [{"repo": DEFAULT_REPO, "revision": DEFAULT_REVISION}]
    assert world.model_loads[0]["repo"] == DEFAULT_REPO
    assert world.model_loads[0]["revision"] == DEFAULT_REVISION


def test_a_custom_repo_and_revision_reach_both_loaders(world: World) -> None:
    TransformersRunner("me/other", revision="abc123")
    assert world.tokenizer_loads == [{"repo": "me/other", "revision": "abc123"}]
    assert (world.model_loads[0]["repo"], world.model_loads[0]["revision"]) == (
        "me/other",
        "abc123",
    )


@pytest.mark.parametrize("device_map", ["auto", "cpu", {"": "cpu"}])
def test_device_map_is_passed_through_untouched(
    world: World, device_map: str | dict[str, str]
) -> None:
    TransformersRunner(device_map=device_map)
    assert world.model_loads[0]["device_map"] == device_map


def test_device_map_defaults_to_auto(world: World) -> None:
    TransformersRunner()
    assert world.model_loads[0]["device_map"] == "auto"


def test_the_default_dtype_is_the_torch_bfloat16_object_not_a_string(world: World) -> None:
    TransformersRunner()
    assert world.model_loads[0]["dtype"] is world.torch.bfloat16  # type: ignore[union-attr]


def test_dtype_names_are_resolved_on_torch(world: World) -> None:
    TransformersRunner(dtype="float16")
    assert world.model_loads[0]["dtype"] is world.torch.float16  # type: ignore[union-attr]


@pytest.mark.parametrize("name", ["nonsense", "inference_mode"])
def test_a_dtype_that_is_not_a_torch_dtype_is_refused_before_anything_loads(
    world: World, name: str
) -> None:
    with pytest.raises(ValueError, match="dtype"):
        TransformersRunner(dtype=name)
    assert (world.tokenizer_loads, world.model_loads) == ([], [])


@pytest.mark.parametrize("size", [0, -1])
def test_batch_size_must_be_positive(world: World, size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        TransformersRunner(batch_size=size)
    assert world.model_loads == []


def test_the_model_is_put_in_eval_mode(world: World) -> None:
    TransformersRunner()
    assert world.model is not None
    assert world.model.training is False


def test_construction_sets_left_padding(world: World) -> None:
    TransformersRunner()
    assert tokenizer_of(world).padding_side == "left"


@pytest.mark.usefixtures("world")
def test_it_satisfies_both_protocols_and_claims_validation() -> None:
    runner = TransformersRunner()
    assert isinstance(runner, Runner)
    assert isinstance(runner, ValidatedRunner)
    assert runner.validated is True
    assert runner.name == "transformers"


@pytest.mark.parametrize("missing", ["torch", "transformers"])
def test_a_missing_library_raises_a_named_extra_error(
    install: Install, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    install()
    monkeypatch.setitem(sys.modules, missing, cast("ModuleType", None))
    with pytest.raises(MissingExtraError, match=r"pip install -e '\.\[torch\]'") as caught:
        TransformersRunner()
    assert caught.value.extra == "torch"


def test_importing_the_package_and_the_module_imports_neither_library() -> None:
    # Neither library is installed in this venv, so "not imported" alone would hold whatever
    # the module did. The tripwire records an attempt even when it would fail, and the control
    # at the end proves the tripwire sees the import that construction performs.
    code = textwrap.dedent(
        """
        import sys
        hits = []
        class Tripwire:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("torch", "transformers"):
                    hits.append(name)
                return None
        sys.meta_path.insert(0, Tripwire())
        import cellgemma_kit
        import cellgemma_kit.runners
        import cellgemma_kit.runners.transformers as t
        print(hits)
        from cellgemma_kit.errors import MissingExtraError
        try:
            t.TransformersRunner()
        except MissingExtraError:
            pass
        print(hits)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    before, after = result.stdout.strip().splitlines()
    assert before == "[]"
    assert after == "['torch']"


# --- preflight: design section 5.1 ----------------------------------------------------------


def test_a_clean_tokenizer_passes_preflight(world: World) -> None:
    TransformersRunner()
    assert len(world.model_loads) == 1


@pytest.mark.parametrize("n", [3, 5, 6])
def test_a_canary_that_is_not_exactly_four_tokens_is_refused(install: Install, n: int) -> None:
    install(canary_tokens=n)
    with pytest.raises(RunnerPreflightError, match=rf"canary .* took {n} tokens"):
        TransformersRunner()


def test_preflight_refuses_before_the_weights_are_loaded(install: Install) -> None:
    w = install(canary_tokens=6)
    with pytest.raises(RunnerPreflightError):
        TransformersRunner()
    assert w.tokenizer_loads != []
    assert w.model_loads == []


def test_a_bos_that_is_not_one_token_is_refused(install: Install) -> None:
    install(bos_split=True)
    with pytest.raises(RunnerPreflightError, match=r"'<bos>' is not a single token"):
        TransformersRunner()


def test_a_wrapper_whose_first_token_is_not_bos_is_refused(install: Install) -> None:
    install(bos_not_first=True)
    with pytest.raises(RunnerPreflightError, match="position 0"):
        TransformersRunner()


def test_a_wrapper_with_a_second_bos_is_refused(install: Install) -> None:
    install(bos_after_turn=True)
    with pytest.raises(RunnerPreflightError, match="exactly one BOS"):
        TransformersRunner()


def test_a_split_turn_token_is_refused(install: Install) -> None:
    install(turn_split=True)
    with pytest.raises(RunnerPreflightError, match=r"'<turn\|>' is not a single token"):
        TransformersRunner()


def test_an_unknown_turn_token_is_refused(install: Install) -> None:
    install(turn_unknown=True)
    with pytest.raises(RunnerPreflightError, match="not a known token"):
        TransformersRunner()


def test_a_turn_token_with_no_id_is_refused(install: Install) -> None:
    install(convert_none=True)
    with pytest.raises(RunnerPreflightError, match="not a known token"):
        TransformersRunner()


def test_a_turn_id_that_differs_between_lookup_and_tokenising_is_refused(install: Install) -> None:
    install(turn_id_disagrees=True)
    with pytest.raises(RunnerPreflightError, match="by lookup but"):
        TransformersRunner()


def test_a_tokenizer_without_eos_is_refused(install: Install) -> None:
    install(no_eos=True)
    with pytest.raises(RunnerPreflightError, match="no EOS"):
        TransformersRunner()


def test_a_tokenizer_without_pad_is_refused(install: Install) -> None:
    install(no_pad=True)
    with pytest.raises(RunnerPreflightError, match="no pad"):
        TransformersRunner()


# --- guarantee 4 and the shape of the calls -------------------------------------------------


def test_no_chat_template_is_ever_applied(world: World) -> None:
    TransformersRunner(batch_size=2).generate(["<bos>a", "<bos>bc"], GenerationConfig())
    assert tokenizer_of(world).chat_template_calls == []


def test_every_tokenizer_call_disables_special_tokens(world: World) -> None:
    TransformersRunner(batch_size=2).generate(["<bos>a", "<bos>bc"], GenerationConfig())
    assert len(world.tokenizer_calls) > 4  # preflight probes, the count pass, the batch
    assert all(c["add_special_tokens"] is False for c in world.tokenizer_calls)


def test_the_model_sees_exactly_the_wrapped_prompt_with_one_bos(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert world.generate_calls[0].prompts == [x_ids("x")]


def test_both_stop_ids_and_the_pad_id_are_passed(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig(max_new_tokens=9))
    kwargs = world.generate_calls[0].kwargs
    assert kwargs["eos_token_id"] == [EOS, TURN_CLOSE]
    assert kwargs["pad_token_id"] == PAD
    assert kwargs["max_new_tokens"] == 9


@pytest.mark.parametrize("temperature", [0.7, 0.3])
def test_sampling_passes_the_temperature(world: World, temperature: float) -> None:
    TransformersRunner().generate(
        ["<bos>x"], GenerationConfig(do_sample=True, temperature=temperature)
    )
    kwargs = world.generate_calls[0].kwargs
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == temperature


def test_sampling_passes_top_k_and_top_p_explicitly(world: World) -> None:
    runner = TransformersRunner()
    runner.generate(["<bos>x"], GenerationConfig())
    runner.generate(["<bos>x"], GenerationConfig(top_k=5, top_p=0.5))
    seen = [(c.kwargs["top_k"], c.kwargs["top_p"]) for c in world.generate_calls]
    assert seen == [(64, 0.95), (5, 0.5)]


_REQUIRED = {"input_ids", "attention_mask", "max_new_tokens", "do_sample"}
_STOPPING = {"eos_token_id", "pad_token_id"}


def test_generate_receives_exactly_the_expected_keyword_set_when_sampling(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert world.observations[0].names == _REQUIRED | _STOPPING | {"temperature", "top_k", "top_p"}


def test_generate_receives_exactly_the_expected_keyword_set_when_greedy(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig(do_sample=False))
    assert world.observations[0].names == _REQUIRED | _STOPPING


def test_generate_runs_inside_inference_mode(world: World) -> None:
    TransformersRunner(batch_size=1).generate(["<bos>a", "<bos>b"], GenerationConfig())
    assert [o.inference_depth for o in world.observations] == [1, 1]
    assert world.inference_depth == 0


def test_generate_receives_inputs_on_the_models_device(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig())
    [obs] = world.observations
    assert (obs.input_device, obs.mask_device) == (obs.model_device, obs.model_device)
    assert obs.model_device == "stub:0"


def test_a_missing_accelerate_is_reported_as_a_missing_extra(install: Install) -> None:
    install(model_import_error=True)
    with pytest.raises(MissingExtraError, match="accelerate") as caught:
        TransformersRunner()
    assert caught.value.extra == "torch"
    assert isinstance(caught.value.__cause__, ImportError)


def test_greedy_decoding_does_not_pass_sampling_knobs(world: World) -> None:
    TransformersRunner().generate(["<bos>x"], GenerationConfig(do_sample=False, temperature=0.7))
    kwargs = world.generate_calls[0].kwargs
    assert kwargs["do_sample"] is False
    assert not {"temperature", "top_k", "top_p"} & kwargs.keys()


# --- decoding -------------------------------------------------------------------------------


def test_prompt_tokens_are_stripped_from_the_decoded_output(world: World) -> None:
    world.knobs.reply = lambda _n: "+MYC"
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert result.text == "+MYC"


def test_the_stop_token_is_not_in_the_text_even_if_the_tokenizer_calls_it_ordinary(
    install: Install,
) -> None:
    w = install(turn_is_special=False)
    w.knobs.reply = lambda _n: "+MYC"
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert result.text == "+MYC"


def test_special_tokens_inside_the_reply_are_not_decoded_into_the_text(install: Install) -> None:
    w = install(inject_special=True)
    w.knobs.reply = lambda _n: "+MYC"
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert result.text == "+MYC"


def test_a_ragged_batch_is_left_padded_and_each_row_decodes_its_own_reply(world: World) -> None:
    prompts = ["<bos>a", "<bos>bcde", "<bos>fg"]  # 2, 5 and 3 tokens
    results = TransformersRunner(batch_size=3).generate(prompts, GenerationConfig())
    assert [r.text for r in results] == ["n2", "n5", "n3"]
    assert len(world.generate_calls) == 1


def test_the_default_batch_size_is_one_prompt_per_generate_call(world: World) -> None:
    TransformersRunner().generate(["<bos>a", "<bos>bb", "<bos>ccc"], GenerationConfig())
    assert [len(c.prompts) for c in world.generate_calls] == [1, 1, 1]


def test_batches_are_cut_at_batch_size_and_keep_their_order(world: World) -> None:
    prompts = ["<bos>a", "<bos>bb", "<bos>ccc", "<bos>dddd", "<bos>eeeee"]
    results = TransformersRunner(batch_size=2).generate(prompts, GenerationConfig())
    assert [len(c.prompts) for c in world.generate_calls] == [2, 2, 1]
    assert [r.text for r in results] == ["n2", "n3", "n4", "n5", "n6"]


def test_token_counts_exclude_padding_on_both_sides(world: World) -> None:
    world.knobs.reply = lambda n: "r" * n  # a reply as long as the prompt, so lengths differ
    results = TransformersRunner(batch_size=2).generate(
        ["<bos>a", "<bos>bcdef"], GenerationConfig()
    )
    assert [(r.prompt_tokens, r.completion_tokens) for r in results] == [(2, 3), (6, 7)]


def test_an_empty_request_returns_nothing_and_touches_nothing(world: World) -> None:
    assert TransformersRunner().generate([], GenerationConfig(seed=3)) == []
    assert (world.generate_calls, world.set_seed_calls) == ([], [])


# --- finish reasons -------------------------------------------------------------------------


@pytest.mark.parametrize("stop", ["turn", "eos"])
def test_either_stop_token_ends_the_generation_as_stop(install: Install, stop: str) -> None:
    install(stop_with_eos=stop == "eos")
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert result.finish_reason == "stop"
    assert result.text == "n2"


def test_hitting_the_cap_without_a_stop_is_length(install: Install) -> None:
    install(never_stops=True)
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig(max_new_tokens=4))
    assert (result.finish_reason, result.text, result.completion_tokens) == ("length", "xxxx", 4)


@pytest.mark.usefixtures("world")
def test_a_stop_in_the_very_last_allowed_slot_is_still_stop() -> None:
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig(max_new_tokens=3))
    assert (result.finish_reason, result.text, result.completion_tokens) == ("stop", "n2", 3)


@pytest.mark.usefixtures("world")
def test_a_stop_cut_off_by_the_cap_is_length() -> None:
    [result] = TransformersRunner().generate(["<bos>x"], GenerationConfig(max_new_tokens=2))
    assert (result.finish_reason, result.text, result.completion_tokens) == ("length", "n2", 2)


def test_a_batch_can_mix_stop_and_length(world: World) -> None:
    world.knobs.reply = lambda n: "r" * (n * 2)  # the long prompt's reply is cut by the cap
    results = TransformersRunner(batch_size=2).generate(
        ["<bos>a", "<bos>bcde"], GenerationConfig(max_new_tokens=6)
    )
    assert [r.finish_reason for r in results] == ["stop", "length"]
    assert [r.completion_tokens for r in results] == [5, 6]


# --- seeding --------------------------------------------------------------------------------


def test_a_seed_is_set_once_per_call_before_the_first_generation(world: World) -> None:
    TransformersRunner(batch_size=1).generate(["<bos>a", "<bos>b"], GenerationConfig(seed=7))
    assert world.set_seed_calls == [7]
    assert world.events == ["set_seed:7", "generate", "generate"]


def test_no_seed_means_no_set_seed(world: World) -> None:
    TransformersRunner().generate(["<bos>a"], GenerationConfig(seed=None))
    assert world.set_seed_calls == []


def test_a_seed_of_zero_is_still_a_seed(world: World) -> None:
    TransformersRunner().generate(["<bos>a"], GenerationConfig(seed=0))
    assert world.set_seed_calls == [0]


# --- the context window ---------------------------------------------------------------------


@pytest.mark.usefixtures("world")
def test_a_prompt_plus_max_new_tokens_that_fills_the_window_exactly_is_allowed() -> None:
    prompt = "<bos>" + "a" * 99  # 100 tokens
    [result] = TransformersRunner().generate(
        [prompt], GenerationConfig(max_new_tokens=CONTEXT_TOKENS - 100)
    )
    assert result.finish_reason == "stop"


def test_one_token_over_the_window_is_refused(world: World) -> None:
    prompt = "<bos>" + "a" * 99
    with pytest.raises(ContextOverflowError, match="prompt 0 is 100 tokens"):
        TransformersRunner().generate(
            [prompt], GenerationConfig(max_new_tokens=CONTEXT_TOKENS - 99)
        )
    assert world.generate_calls == []


def test_an_overflow_in_a_later_batch_is_found_before_any_batch_runs(world: World) -> None:
    prompts = ["<bos>a", "<bos>" + "a" * 99]
    with pytest.raises(ContextOverflowError, match="prompt 1 "):
        TransformersRunner(batch_size=1).generate(
            prompts, GenerationConfig(max_new_tokens=CONTEXT_TOKENS - 50, seed=5)
        )
    assert (world.generate_calls, world.set_seed_calls) == ([], [])


@pytest.mark.usefixtures("world")
def test_a_max_new_tokens_larger_than_the_window_is_refused_for_any_prompt() -> None:
    with pytest.raises(ContextOverflowError):
        TransformersRunner().generate(
            ["<bos>"], GenerationConfig(max_new_tokens=CONTEXT_TOKENS + 1)
        )


# --- silent disk/meta offload warning -------------------------------------------------------


@pytest.mark.parametrize("offload", ["disk", "meta"])
def test_offload_in_hf_device_map_warns(install: Install, offload: str) -> None:
    install(hf_device_map={"layers.0": "mps:0", "lm_head": offload})
    with pytest.warns(CellGemmaKitWarning, match=rf"offloaded to {offload}.*device_map='mps'"):
        TransformersRunner()


def test_meta_parameter_warns(install: Install) -> None:
    install(has_meta_param=True)
    with pytest.warns(CellGemmaKitWarning, match="offloaded to meta"):
        TransformersRunner()


def test_resident_device_map_does_not_warn(install: Install) -> None:
    install(hf_device_map={"layers.0": "mps:0", "lm_head": "mps:0"})
    TransformersRunner(device_map="mps")  # filterwarnings = error ensures no warning


