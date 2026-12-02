"""The seam between the kit and whatever runs the language model."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol, get_args, runtime_checkable

from cellgemma_kit.errors import OutputError
from cellgemma_kit.parse import FinishReason

_FINISH_REASONS: Final = get_args(FinishReason)

STOP_TOKEN: Final = "<turn|>"  # noqa: S105 - a model token, not a credential
BOS_TOKEN: Final = "<bos>"  # noqa: S105
CANARY: Final = "+TP53 -MYC"
# Measured against the real tokenizer.json at DEFAULT_REVISION (6212145e...): the canary is
# ['+', 'TP53', '▁-', 'MYC'], four tokens. Gene symbols live in the extended range (TP53 is id
# 278352, MYC 277135; vocab 282240 against stock Gemma's 262144) while '+' and '▁-' are stock
# tokens, so a stock vocabulary splits each symbol into two or more pieces and lands at six or
# more. Exact equality, not a ceiling. Re-measure whenever DEFAULT_REVISION moves. It is a fact
# about the checkpoint, not about a transport, so every runner's preflight shares this one copy.
CANARY_TOKENS: Final = 4


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_new_tokens: int = 8192
    do_sample: bool = True
    # temperature follows the card's own usage example. It deliberately differs from the 1.0 in
    # generation_config.json; do not "fix" it to match.
    temperature: float = 0.7
    # top_k and top_p are the values generation_config.json publishes at DEFAULT_REVISION
    # (6212145e...): {"temperature": 1.0, "top_k": 64, "top_p": 0.95}. Both runners send them
    # explicitly so neither path depends on a file being read or on a server default.
    # Re-measure whenever DEFAULT_REVISION moves.
    top_k: int = 64
    top_p: float = 0.95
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
            message = (
                f"Unrecognised finish reason {self.finish_reason!r}; expected one of "
                f"{', '.join(_FINISH_REASONS)}. Map the runner's value onto one of these "
                f"rather than guessing which it meant"
            )
            raise OutputError(message)


@runtime_checkable
class Runner(Protocol):
    """Anything that turns wrapped prompts into raw generations.

    ``isinstance(x, Runner)`` is the admission check: every runner must satisfy it, and it
    checks attribute presence only. A runner may also report ``validated`` (see
    ``ValidatedRunner``), but is never required to.
    """

    name: str

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]: ...


@runtime_checkable
class ValidatedRunner(Runner, Protocol):
    """A runner that also reports whether it has verified what the server will see.

    ``validated`` says the runner has proved the server sees the prompt bytes the kit built:
    same tokenizer, no chat template re-applied, no silent truncation. This is a narrowing
    query, never the gate: the pipeline reads ``getattr(runner, "validated", True)``, so a
    plain ``Runner`` without it is assumed validated.
    """

    validated: bool
