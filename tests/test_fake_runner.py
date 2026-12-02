import dataclasses
from collections.abc import Sequence

import pytest

from cellgemma_kit.errors import InvalidFinishReasonError
from cellgemma_kit.runners import (
    FakeRunner,
    GenerationConfig,
    RawGeneration,
    Runner,
    ValidatedRunner,
)


def _gen(text: str = "+A") -> RawGeneration:
    return RawGeneration(text, "stop", 1, 1)


def test_generation_config_defaults_match_the_card() -> None:
    c = GenerationConfig()
    assert (c.max_new_tokens, c.do_sample, c.temperature) == (8192, True, 0.7)
    assert (c.top_k, c.top_p) == (64, 0.95)
    assert c.seed is None


def test_fake_runner_returns_scripted_responses_in_order() -> None:
    r = FakeRunner([_gen("+A"), _gen("+B")])
    assert [g.text for g in r.generate(["p1", "p2"], GenerationConfig())] == ["+A", "+B"]


def test_a_sequence_continues_across_generate_calls() -> None:
    r = FakeRunner([_gen("+A"), _gen("+B")])
    first = r.generate(["p1"], GenerationConfig())
    second = r.generate(["p2"], GenerationConfig())
    assert [first[0].text, second[0].text] == ["+A", "+B"]


def test_fake_runner_records_every_call() -> None:
    r = FakeRunner(lambda _p: _gen())
    r.generate(["p1"], GenerationConfig(seed=7))
    assert r.calls == [("p1", GenerationConfig(seed=7))]


def test_calls_has_one_entry_per_prompt_not_per_generate_call() -> None:
    r = FakeRunner(_gen)
    cfg = GenerationConfig(seed=1)
    out = r.generate(["p1", "p2"], cfg)
    assert [g.text for g in out] == ["p1", "p2"]
    assert r.calls == [("p1", cfg), ("p2", cfg)]


def test_fake_runner_raises_when_the_script_runs_out() -> None:
    with pytest.raises(IndexError):
        FakeRunner([_gen()]).generate(["p1", "p2"], GenerationConfig())


def test_name_and_validated_default_and_are_settable() -> None:
    default = FakeRunner([])
    assert (default.name, default.validated) == ("fake", True)
    custom = FakeRunner([], name="other", validated=False)
    assert (custom.name, custom.validated) == ("other", False)


def test_fake_runner_satisfies_both_protocols() -> None:
    r = FakeRunner([])
    assert isinstance(r, Runner)
    assert isinstance(r, ValidatedRunner)


def test_a_runner_without_validated_is_admitted_but_not_validated() -> None:
    class Minimal:
        name = "minimal"

        def generate(
            self, wrapped_prompts: Sequence[str], config: GenerationConfig
        ) -> list[RawGeneration]:
            del wrapped_prompts, config
            return []

    assert isinstance(Minimal(), Runner)
    assert not isinstance(Minimal(), ValidatedRunner)


def test_an_object_without_generate_is_not_a_runner() -> None:
    class NotARunner:
        name = "x"
        validated = True

    assert not isinstance(NotARunner(), Runner)


def test_an_object_without_name_is_not_a_runner() -> None:
    class Nameless:
        def generate(
            self, wrapped_prompts: Sequence[str], config: GenerationConfig
        ) -> list[RawGeneration]:
            del wrapped_prompts, config
            return []

    assert not isinstance(Nameless(), Runner)


def test_raw_generation_accepts_both_known_finish_reasons() -> None:
    assert RawGeneration("+A", "stop", None, None).finish_reason == "stop"
    assert RawGeneration("+A", "length", None, None).finish_reason == "length"


def test_raw_generation_refuses_an_unrecognised_finish_reason() -> None:
    with pytest.raises(InvalidFinishReasonError, match="Length"):
        RawGeneration("+A", "Length", 1, 1)  # type: ignore[arg-type]


def test_replace_cannot_smuggle_in_a_bad_finish_reason() -> None:
    with pytest.raises(InvalidFinishReasonError):
        dataclasses.replace(_gen(), finish_reason="eos")  # type: ignore[arg-type]
