"""A scripted runner, so downstream projects can test against the full pipeline."""

from collections.abc import Callable, Sequence

from cellgemma_kit.runners.base import GenerationConfig, RawGeneration

Responder = Callable[[str], RawGeneration] | Sequence[RawGeneration]


class FakeRunner:
    """Answers from a callable (called per prompt) or a sequence (consumed in order).

    ``calls`` gets one ``(prompt, config)`` entry per prompt, not per ``generate`` call. A
    sequence that runs out raises a bare ``IndexError``: this is a test double, not part of
    the kit's error contract.
    """

    def __init__(
        self, responder: Responder, *, name: str = "fake", validated: bool = True
    ) -> None:
        self.name = name
        self.validated = validated
        self.calls: list[tuple[str, GenerationConfig]] = []
        self._responder = responder
        self._next = 0

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig
    ) -> list[RawGeneration]:
        out: list[RawGeneration] = []
        for prompt in wrapped_prompts:
            self.calls.append((prompt, config))
            if callable(self._responder):
                out.append(self._responder(prompt))
            else:
                out.append(self._responder[self._next])
                self._next += 1
        return out
