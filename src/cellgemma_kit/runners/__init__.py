"""Runner protocol and the test double; real backends live in their own modules."""

from cellgemma_kit.runners.base import GenerationConfig, RawGeneration, Runner
from cellgemma_kit.runners.fake import FakeRunner

__all__ = ["FakeRunner", "GenerationConfig", "RawGeneration", "Runner"]
