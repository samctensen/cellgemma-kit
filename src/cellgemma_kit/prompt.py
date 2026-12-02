"""Prompt construction: the one place the template CellGemma was trained on is assembled."""

import warnings
from dataclasses import dataclass
from typing import Protocol, assert_never, cast

import numpy as np
import numpy.typing as npt

from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.constants import PREAMBLE, TOP_K, TURN_PREFIX, TURN_SUFFIX
from cellgemma_kit.context import DecoderContext
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    DecoderModalityError,
    ProfileError,
    ValidationError,
)
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.perturbations import (
    Clinical,
    Combination,
    Cytokine,
    GeneActivation,
    GeneKnockdown,
    Perturbation,
    RawPerturbation,
    SmallMolecule,
    contains_raw,
    modalities_of,
)
from cellgemma_kit.profile import CellProfile
from cellgemma_kit.registry import decoders_for

_RESERVED_MARKERS = (
    "Source:",
    "Mean Global prediction:",
    "Target:",
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
)


class KGLookup(Protocol):
    """Anything that maps a gene symbol to its knowledge-graph sentence."""

    def sentence(self, gene: str) -> str:
        """The sentence, or raise ``MissingKGSentenceError``; never the bare symbol."""
        ...


class _LazyKG:
    """The default lookup: opens the 30 MB store on the first gene, never for a drug."""

    def __init__(self, ctx: DecoderContext) -> None:
        self._ctx = ctx
        self._store: KGStore | None = None

    def sentence(self, gene: str) -> str:
        if self._store is None:
            self._store = KGStore.open(self._ctx.source)
        return self._store.sentence(gene)


@dataclass(frozen=True, slots=True, eq=False)
class Prompt:
    """A prompt ready for a runner. Make one with ``build_prompt``.

    ``body`` is what the model card calls the prompt; ``wrapped`` is the same text inside the
    Gemma 4 turn wrapper, which is what runners receive. ``validated`` is False iff a
    ``RawPerturbation`` (anywhere, including inside a combination) supplied part of the text.
    """

    body: str
    wrapped: str
    decoder: str
    revision: str
    genes_fingerprint: str
    perturbation: Perturbation
    perturbation_text: str
    cell: CellProfile
    baseline: npt.NDArray[np.float32]
    n_source_genes: int
    n_baseline_genes: int
    validated: bool


def ranked_gene_sentence(
    values: npt.NDArray[np.floating], genes: GeneIndex, *, k: int = TOP_K
) -> tuple[str, int]:
    """The ``k`` highest strictly-positive genes, highest first, space-separated, and their count.

    Uses the model card's exact formula, ``np.argsort(v)[::-1]`` over the whole vector and then a
    positivity filter, because real expression vectors have many exact ties and only this call
    reproduces the ``Source:`` strings Google shipped in ``controls_sample.json``.
    """
    if k < 1:
        message = f"k must be at least 1, got {k}"
        raise ValueError(message)
    if values.ndim != 1:
        message = f"values must be a 1-D vector, got {values.ndim} dimensions"
        raise ValueError(message)
    if values.shape[0] != len(genes):
        message = (
            f"Expression has {values.shape[0]} values but the genes has {len(genes)}; "
            f"they must align"
        )
        raise ProfileError(message)
    v: npt.NDArray[np.float32] = np.ascontiguousarray(values, dtype=np.float32)  # card's dtype
    order = v.argsort()[::-1]  # the same call as np.argsort(v)
    chosen = cast("list[int]", order[v[order] > 0][:k].tolist())  # NaN is not > 0: dropped
    return " ".join(genes.symbols[i] for i in chosen), len(chosen)


def wrap_chat(body: str) -> str:
    """The Gemma 4 turn wrapper around a prompt body."""
    return TURN_PREFIX + body + TURN_SUFFIX


def render_perturbation(p: Perturbation, *, kg: KGLookup) -> str:
    """The perturbation block of the prompt. ``kg`` is touched only for gene perturbations.

    Note: cytokine, clinical, and combination formats have no worked example in the model card
    and are documented assumptions.
    """
    match p:
        case SmallMolecule():
            # Card-verified by the Tahoe example (tahoe cell 0 and 1 goldens).
            text = (
                f"Drug name: {p.name}\nDrug SMILES: {p.smiles}\n"
                f"Concentration: {p.concentration} {p.unit}"
            )
        case GeneKnockdown():
            # Card-verified by the K562 MYC golden. The sentence already opens with the symbol.
            text = f"Gene knockdown: {kg.sentence(p.gene).strip()}"
        case GeneActivation():
            # Label from preprint Table M.3 (norman is activation); no golden.
            text = f"Gene activation: {kg.sentence(p.gene).strip()}"
        case Cytokine():
            # ASSUMPTION: no label, the KG sentence alone.
            text = kg.sentence(p.gene).strip()
        case Clinical():
            # ASSUMPTION: the bare treatment name, no label.
            text = p.treatment
        case RawPerturbation():
            text = p.text
        case Combination():
            # ASSUMPTION: each part in full, one per newline.
            text = "\n".join(render_perturbation(part, kg=kg) for part in p.parts)
        case _:
            assert_never(p)
    return text


def _directions(p: Perturbation) -> tuple[str, ...]:
    """The CRISPR directions the typed gene leaves ask for (raw text declares none)."""
    leaves = p.parts if isinstance(p, Combination) else (p,)
    found: set[str] = set()
    for leaf in leaves:
        if isinstance(leaf, GeneKnockdown):
            found.add("knockdown")
        elif isinstance(leaf, GeneActivation):
            found.add("activation")
    return tuple(sorted(found))


def _check_decoder_fit(p: Perturbation, ctx: DecoderContext) -> None:
    """Refuse a perturbation the decoder was not trained on, before any asset is fetched."""
    spec = ctx.spec
    needed = modalities_of(p)
    suggestions = tuple(s.name for s in decoders_for(p))
    if not needed <= spec.modalities:
        raise DecoderModalityError(
            spec.name,
            needed=tuple(sorted(needed)),
            accepted=tuple(sorted(spec.modalities)),
            suggestions=suggestions,
            combination=isinstance(p, Combination),
        )
    directions = _directions(p)
    if directions and directions != (spec.genetic_label,):
        raise DecoderModalityError(
            spec.name,
            needed=tuple(sorted(needed)),
            accepted=tuple(sorted(spec.modalities)),
            suggestions=suggestions,
            combination=isinstance(p, Combination),
            directions=directions,
            decoder_direction=spec.genetic_label,
        )


def _check_perturbation_text(text: str) -> None:
    """Ensure rendered perturbation text (including KG sentences) cannot forge prompt sections."""
    if not text.strip():
        message = "Rendered perturbation text is empty"
        raise ValidationError(message)
    for marker in _RESERVED_MARKERS:
        if marker in text:
            message = f"Rendered perturbation text contains reserved prompt marker {marker!r}"
            raise ValidationError(message)


def _assemble(perturbation_text: str, source_line: str, baseline_line: str) -> str:
    """The card's f-string, exactly: three blank-line separators, then ONE newline before Target."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {source_line}\n\n"
        f"Mean Global prediction: {baseline_line}\n"
        "Target: "
    )


def build_prompt(
    cell: CellProfile,
    perturbation: Perturbation,
    ctx: DecoderContext,
    *,
    kg: KGLookup | None = None,
) -> Prompt:
    """Assemble the prompt for ``cell`` under ``perturbation`` for ``ctx``'s decoder.

    The cell must be aligned to the context's genes, and the perturbation must be something
    the decoder was trained on (modality and, for genes, knockdown vs activation); both are
    refused before the knowledge graph is touched, so a mismatch never pays for the download.
    ``kg=None`` opens the default store, and only if the perturbation needs a sentence.
    """
    baseline = ctx.baseline(cell)  # raises ContextMismatchError on a misaligned cell
    _check_decoder_fit(perturbation, ctx)
    lookup = kg if kg is not None else _LazyKG(ctx)
    perturbation_text = render_perturbation(perturbation, kg=lookup)
    _check_perturbation_text(perturbation_text)
    source_line, n_source = ranked_gene_sentence(cell.expression, ctx.genes)
    baseline_line, n_baseline = ranked_gene_sentence(baseline, ctx.genes)
    if n_source == 0 or n_baseline == 0:
        message = "Only 0 genes have expression above zero; at least 1 are required"
        raise ProfileError(message)
    body = _assemble(perturbation_text, source_line, baseline_line)
    if len(ctx.genes) >= TOP_K and n_source < TOP_K:
        warnings.warn(
            f"The profile has {n_source} expressed genes, fewer than the {TOP_K} the model sees "
            f"in training prompts; the prompt is shorter than the format it was trained on.",
            CellGemmaKitWarning,
            stacklevel=2,
        )
    baseline.setflags(write=False)
    return Prompt(
        body=body,
        wrapped=wrap_chat(body),
        decoder=ctx.spec.name,
        revision=ctx.revision,
        genes_fingerprint=ctx.genes.fingerprint,
        perturbation=perturbation,
        perturbation_text=perturbation_text,
        cell=cell,
        baseline=baseline,
        n_source_genes=n_source,
        n_baseline_genes=n_baseline,
        validated=not contains_raw(perturbation),
    )
