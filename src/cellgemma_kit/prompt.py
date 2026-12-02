"""Prompt construction: the one place the template CellGemma was trained on is assembled.

The model returns a confident answer to whatever it is given, so a prompt that drifts from its
training template fails silently. ``build_prompt`` is therefore the only public way to make a
``Prompt``, and it re-parses its own output before returning.
"""

import hashlib
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Protocol, assert_never, cast

import numpy as np
import numpy.typing as npt

from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.constants import PREAMBLE, TOP_K, TURN_PREFIX, TURN_SUFFIX
from cellgemma_kit.context import DecoderContext
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    DecoderModalityError,
    ProfileShapeError,
    ProfileSparseError,
    PromptStructureError,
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

# The body after the preamble: perturbation, Source, Mean Global prediction, then ONE newline
# before Target (verified byte-exact against the card; the asymmetry is real). The gene lines
# are single-line, which is what lets the tail anchor unambiguously.
_BODY_TAIL = re.compile(
    r"(?s)\A(?P<pert>.+?)\n\nSource: (?P<src>[^\n]*)\n\nMean Global prediction: (?P<base>[^\n]*)"
    r"\nTarget: \Z"
)
_STRUCTURAL_MARKERS = ("Source:", "Mean Global prediction:", "Target:")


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
    """A prompt ready for a runner. Make one with ``build_prompt``; nothing else validates it.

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
    _seal: str = field(repr=False, kw_only=True)

    def __post_init__(self) -> None:
        """Refuse any Prompt whose contents are not the ones ``build_prompt`` sealed.

        Not a security boundary (the seal is a plain hash a determined caller could compute);
        it closes the ordinary routes round ``build_prompt``: calling the constructor by hand,
        and ``dataclasses.replace`` changing ``body`` or ``validated`` on a real prompt.
        """
        if self._seal != _seal_of(_contents(self)):
            message = (
                "Prompt is made by build_prompt, which validates it; a Prompt built or edited "
                "any other way is refused"
            )
            raise TypeError(message)


def _contents(p: Prompt) -> dict[str, object]:
    return {f.name: getattr(p, f.name) for f in fields(p) if f.name != "_seal"}


def _seal_of(values: Mapping[str, object]) -> str:
    """A digest of every field that decides what the model is sent or what it is told is checked."""
    digest = hashlib.sha256()
    for name in sorted(values):
        value = values[name]
        if isinstance(value, np.ndarray):
            digest.update(cast("npt.NDArray[np.float32]", value).tobytes())
        elif isinstance(value, CellProfile):
            digest.update(value.genes.fingerprint.encode("ascii"))
            digest.update(value.expression.tobytes())
            # origin, coverage and label are what decode reports as provenance
            meta = repr((value.origin, value.coverage, value.label))
            digest.update(meta.encode("utf-8", "backslashreplace"))
        else:
            digest.update(repr(value).encode("utf-8", "backslashreplace"))
        digest.update(b"\x00")
    return digest.hexdigest()


def ranked_gene_sentence(
    values: npt.NDArray[np.floating], genes: GeneIndex, *, k: int = TOP_K
) -> tuple[str, int]:
    """The ``k`` highest strictly-positive genes, highest first, space-separated, and their count.

    This is the card's own formula, ``np.argsort(v)[::-1]`` over the WHOLE vector and then a
    positivity filter, and it must stay that way: expression values are heavily tied, so the
    order among equals is part of the prompt. A stable, tie-by-gene-index sort (the design's
    section 6.2 deviation) was tried first and changed the Source line of all 200 bundled
    control cells; only the card's call reproduces the strings Google shipped. The cost is that
    tie order is numpy's, not ours, so the 200-cell network test is the tripwire for a numpy
    build whose default sort orders ties differently.
    """
    if k < 1:
        message = f"k must be at least 1, got {k}"
        raise ValueError(message)
    if values.ndim != 1:
        message = f"values must be a 1-D vector, got {values.ndim} dimensions"
        raise ValueError(message)
    if values.shape[0] != len(genes):
        raise ProfileShapeError(expression=values.shape[0], expected=len(genes), what="the genes")
    v: npt.NDArray[np.float32] = np.ascontiguousarray(values, dtype=np.float32)  # card's dtype
    order = v.argsort()[::-1]  # the same call as np.argsort(v)
    chosen = cast("list[int]", order[v[order] > 0][:k].tolist())  # NaN is not > 0: dropped
    return " ".join(genes.symbols[i] for i in chosen), len(chosen)


def wrap_chat(body: str) -> str:
    """The Gemma 4 turn wrapper around a prompt body."""
    return TURN_PREFIX + body + TURN_SUFFIX


def render_perturbation(p: Perturbation, *, kg: KGLookup) -> str:
    """The perturbation block of the prompt. ``kg`` is touched only for gene perturbations.

    Assumptions, not card-verified (design section 10): the cytokine and combination formats
    (rows 7 and 9) and the clinical format (row 8) have no worked example in the card. Each is
    marked where it is made.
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
            # Label from Task 0 (norman is activation); no golden. Design section 10 row 10.
            text = f"Gene activation: {kg.sentence(p.gene).strip()}"
        case Cytokine():
            # ASSUMPTION (design section 10 row 7): no label, the KG sentence alone. Every real
            # sentence already begins with the symbol on its own line (checked across all
            # 19,881), so prepending the symbol again would put it on two lines in a row, a
            # shape knockdown never has. If the card turns out to want symbol + sentence, this
            # is the one line to change.
            text = kg.sentence(p.gene).strip()
        case Clinical():
            # ASSUMPTION (design section 10 row 8): the bare treatment name, no label.
            text = p.treatment
        case RawPerturbation():
            text = p.text
        case Combination():
            # ASSUMPTION (design section 10 row 9): each part in full, one per newline.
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
    """Refuse a perturbation the decoder was not trained on, before any asset is fetched.

    Modality alone is not enough: knockdown and activation are both ``genetic``, and the
    decoder is trained on one of them, so the direction is checked against ``genetic_label``.
    """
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
    if directions and directions != (spec.genetic_label,):  # two directions never match one
        raise DecoderModalityError(
            spec.name,
            needed=tuple(sorted(needed)),
            accepted=tuple(sorted(spec.modalities)),
            suggestions=suggestions,
            combination=isinstance(p, Combination),
            directions=directions,
            decoder_direction=spec.genetic_label,
        )


def _check_gene_line(what: str, line: str, ctx: DecoderContext) -> None:
    """One ranked-gene line: non-empty, only this context's genes, no repeats, at most TOP_K."""
    tokens = line.split(" ")
    if not line or len(tokens) > TOP_K:
        raise PromptStructureError(
            invariant=f"{what} having 1 to {TOP_K} genes", observed=len(tokens)
        )
    for token in tokens:
        position = ctx.genes.get(token)
        if position is None or ctx.genes.symbols[position] != token:
            raise PromptStructureError(
                invariant=f"{what} listing only this decoder's genes", observed=token
            )
    if len(set(tokens)) != len(tokens):
        raise PromptStructureError(invariant=f"{what} with no repeated gene", observed=line[:80])


def _check_structure(body: str, perturbation_text: str, ctx: DecoderContext) -> tuple[str, str]:
    """Re-parse ``body`` and assert the template invariants; return its two gene lines."""
    head = PREAMBLE + "\n\n"
    if not body.startswith(head):
        raise PromptStructureError(invariant="starting with the preamble", observed=body[:60])
    match = _BODY_TAIL.match(body[len(head) :])
    if match is None:
        raise PromptStructureError(
            invariant="perturbation, Source, Mean Global prediction, Target in order",
            observed=body[-120:],
        )
    pert = match["pert"]
    for marker in _STRUCTURAL_MARKERS:
        if marker in pert:
            raise PromptStructureError(invariant=f"exactly one {marker!r}", observed=pert[:80])
    if pert != perturbation_text:
        raise PromptStructureError(
            invariant="the perturbation text it was given", observed=pert[:80]
        )
    _check_gene_line("Source line", match["src"], ctx)
    _check_gene_line("Mean Global prediction line", match["base"], ctx)
    return match["src"], match["base"]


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

    There is deliberately no ``strict`` switch: nothing here is safe to relax. Every refusal
    (misaligned cell, wrong modality or direction, missing KG sentence) guards against a prompt
    the model would answer confidently and wrongly, and a parameter that accepted
    ``strict=False`` and ignored it would let a caller believe otherwise.
    """
    baseline = ctx.baseline(cell)  # raises ContextMismatchError on a misaligned cell
    _check_decoder_fit(perturbation, ctx)
    lookup = kg if kg is not None else _LazyKG(ctx)
    perturbation_text = render_perturbation(perturbation, kg=lookup)
    source_line, n_source = ranked_gene_sentence(cell.expression, ctx.genes)
    baseline_line, n_baseline = ranked_gene_sentence(baseline, ctx.genes)
    for expressed in (n_source, n_baseline):
        if expressed == 0:  # caller's data, not a kit bug: nothing to put on a Source/baseline line
            raise ProfileSparseError(expressed=0, required=1)
    body = _assemble(perturbation_text, source_line, baseline_line)
    parsed_source, parsed_baseline = _check_structure(body, perturbation_text, ctx)
    if parsed_source != source_line or parsed_baseline != baseline_line:
        raise PromptStructureError(
            invariant="gene lines equal to the ones assembled", observed=body[-120:]
        )
    if len(ctx.genes) >= TOP_K and n_source < TOP_K:
        warnings.warn(
            f"The profile has {n_source} expressed genes, fewer than the {TOP_K} the model sees "
            f"in training prompts; the prompt is shorter than the format it was trained on.",
            CellGemmaKitWarning,
            stacklevel=2,
        )
    baseline.setflags(write=False)
    contents: dict[str, object] = {
        "body": body,
        "wrapped": wrap_chat(body),
        "decoder": ctx.spec.name,
        "revision": ctx.revision,
        "genes_fingerprint": ctx.genes.fingerprint,
        "perturbation": perturbation,
        "perturbation_text": perturbation_text,
        "cell": cell,
        "baseline": baseline,
        "n_source_genes": n_source,
        "n_baseline_genes": n_baseline,
        "validated": not contains_raw(perturbation),
    }
    return Prompt(**contents, _seal=_seal_of(contents))  # pyright: ignore[reportArgumentType]
