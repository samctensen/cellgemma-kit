"""The result of one prediction: expression values plus everything needed to audit them."""

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.parse import RankedResponse
from cellgemma_kit.prompt import Prompt
from cellgemma_kit.runners.base import GenerationConfig


def kit_version() -> str:
    """The installed distribution's version, or ``"unknown"`` when running from a bare tree."""
    try:
        return version("cellgemma-kit")
    except PackageNotFoundError:
        return "unknown"


@dataclass(frozen=True, slots=True)
class Provenance:
    """What produced a prediction: enough to rerun it, or to explain why two runs differ."""

    kit_version: str
    repo: str
    revision: str
    decoder: str
    genes_fingerprint: str
    runner: str  # e.g. "transformers", "openai-compat:http://host:8000"
    generation: GenerationConfig
    control_origin: Literal["bundled_control", "user"]
    prompt_validated: bool


@dataclass(frozen=True, slots=True, eq=False)
class Prediction:
    """Predicted expression for one cell under one perturbation. Make one with ``decode``."""

    genes: GeneIndex
    control: npt.NDArray[np.float32]  # input profile
    baseline: npt.NDArray[np.float32]  # mean-shift baseline
    expression: npt.NDArray[np.float32]  # baseline + decoded residual
    lfc: npt.NDArray[np.float32]  # expression - control
    response: RankedResponse
    prompt: Prompt
    provenance: Provenance
    tag: str | None = None  # the request's opaque tag, echoed for the caller's bookkeeping

    def top(self, n: int = 20, *, by: Literal["lfc", "rank"] = "lfc") -> list[tuple[str, float]]:
        """The ``n`` most notable genes as ``(symbol, lfc)``.

        ``by="lfc"``: every gene, largest absolute change first (ties by gene order), so genes
        the model never named can appear through the baseline shift. ``by="rank"``: only genes
        the model called, in its own order (rank 0 first, up before down at equal rank).
        """
        if n < 0:
            message = f"n must be non-negative, got {n}"
            raise ValueError(message)
        symbols = self.genes.symbols
        if by == "lfc":
            order = (-np.abs(self.lfc)).argsort(kind="stable")[:n]
            return [(symbols[int(i)], float(self.lfc[i])) for i in order]
        if by == "rank":
            calls = sorted(self.response.calls, key=lambda c: (c.rank, -c.direction))[:n]
            return [(c.symbol, float(self.lfc[c.index])) for c in calls]
        message = f"by must be 'lfc' or 'rank', got {by!r}"
        raise ValueError(message)

    def to_dict(self, *, arrays: bool = True) -> dict[str, Any]:
        """A JSON-safe dict. ``arrays=False`` drops the per-gene vectors for small payloads."""
        report = asdict(self.response.report)
        out: dict[str, Any] = {
            "provenance": asdict(self.provenance),
            "tag": self.tag,
            "report": {
                k: list(cast("tuple[str, ...]", v)) if isinstance(v, tuple) else v
                for k, v in report.items()
            },
            "calls": [
                {"symbol": c.symbol, "index": c.index, "direction": c.direction, "rank": c.rank}
                for c in self.response.calls
            ],
            "raw_text": self.response.raw_text,
            "perturbation_text": self.prompt.perturbation_text,
        }
        if arrays:
            out["genes"] = list(self.genes.symbols)
            for name in ("control", "baseline", "expression", "lfc"):
                out[name] = getattr(self, name).tolist()
        return out
