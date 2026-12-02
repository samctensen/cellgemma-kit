"""The seam between the kit and whatever runs the language model."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol, get_args, runtime_checkable

from cellgemma_kit.errors import InvalidFinishReasonError
from cellgemma_kit.parse import FinishReason

_FINISH_REASONS: Final = get_args(FinishReason)


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_new_tokens: int = 8192
    do_sample: bool = True
    temperature: float = 0.7
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class RawGeneration:
    """One completion as a runner saw it, before the kit parses it.

    ``finish_reason`` is checked on construction: it is a ``Literal`` that only the type
    checker enforces, and a runner is where a value the kit never chose enters from outside.
    """

    text: str
    finish_reason: FinishReason
    prompt_tokens: int | None
    completion_tokens: int | None

    def __post_init__(self) -> None:
        if self.finish_reason not in _FINISH_REASONS:
            raise InvalidFinishReasonError(self.finish_reason, accepted=_FINISH_REASONS)


@runtime_checkable
class Runner(Protocol):
    """Anything that turns wrapped prompts into raw generations.

    ``validated`` is an optional member: the pipeline reads it as
    ``getattr(runner, "validated", True)``, so a runner without it is assumed validated. It
    states that the runner has proved the server sees the prompt bytes the kit built: same
    tokenizer, no chat template re-applied, no silent truncation. A protocol cannot supply a
    default, hence the ``getattr``. ``isinstance`` checks attribute presence only.
    """

    name: str
    validated: bool

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]: ...
