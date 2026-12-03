"""Unofficial toolkit for CellGemma prompts and output.

Runners (``cellgemma_kit.runners``) and the AnnData adapter are imported from their own
modules, never from here, so that ``import cellgemma_kit`` pulls in neither torch nor httpx.
"""

from cellgemma_kit import errors
from cellgemma_kit.cell_parts import CellPart, CellParts, load_cell_parts
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.decoder import decode
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.parse import ParseReport, RankedResponse, parse_response
from cellgemma_kit.perturbations import (
    Clinical,
    Combination,
    Cytokine,
    GeneActivation,
    GeneKnockdown,
    RawPerturbation,
    SmallMolecule,
)
from cellgemma_kit.pipeline import CellGemma, PredictionFailure, PredictionRequest
from cellgemma_kit.prediction import Prediction, Provenance
from cellgemma_kit.profile import CellProfile
from cellgemma_kit.prompt import Prompt, build_prompt
from cellgemma_kit.registry import DECODERS, DecoderSpec, decoders_for, get_decoder
from cellgemma_kit.runners.base import GenerationConfig

__all__ = [
    "DECODERS",
    "CellGemma",
    "CellPart",
    "CellParts",
    "CellProfile",
    "Clinical",
    "Combination",
    "Cytokine",
    "DecoderContext",
    "DecoderSpec",
    "GeneActivation",
    "GeneIndex",
    "GeneKnockdown",
    "GenerationConfig",
    "ParseReport",
    "Prediction",
    "PredictionFailure",
    "PredictionRequest",
    "Prompt",
    "Provenance",
    "RankedResponse",
    "RawPerturbation",
    "SmallMolecule",
    "build_prompt",
    "decode",
    "decoders_for",
    "errors",
    "get_decoder",
    "load_cell_parts",
    "load_context",
    "parse_response",
]
