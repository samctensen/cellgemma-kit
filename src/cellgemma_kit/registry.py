"""The thirteen ExpressionDecoders and the modality gate that selects among them.

Each decoder was trained on one dataset, so using the wrong one yields a confident,
wrong prediction with no error. The registry makes a modality mismatch inexpressible
and never picks a decoder on the caller's behalf: where several fit, it lists them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from types import MappingProxyType
from typing import Literal

from cellgemma_kit.errors import UnknownDecoderError
from cellgemma_kit.perturbations import (
    Combination,
    GeneActivation,
    GeneKnockdown,
    Modality,
    Perturbation,
    modalities_of,
)

GeneticLabel = Literal["knockdown", "activation"]


@dataclass(frozen=True, slots=True)
class DecoderSpec:
    """Facts about one decoder, hand-entered from the model repository."""

    name: str
    modalities: frozenset[Modality]
    keyed_by: Literal["cell_line", "dataset"]
    card_alias: str | None
    description: str
    has_bundled_controls: bool
    genetic_label: GeneticLabel | None

    def __post_init__(self) -> None:
        if not self.modalities:
            message = f"decoder {self.name!r}: modalities must not be empty"
            raise ValueError(message)
        if ("genetic" in self.modalities) != (self.genetic_label is not None):
            message = (
                f"decoder {self.name!r}: genetic_label must be set exactly when "
                f"'genetic' is among its modalities"
            )
            raise ValueError(message)


def _spec(  # noqa: PLR0913
    name: str,
    modality: Modality,
    description: str,
    *,
    keyed_by: Literal["cell_line", "dataset"] = "dataset",
    card_alias: str | None = None,
    has_bundled_controls: bool = False,
    genetic_label: GeneticLabel | None = None,
) -> DecoderSpec:
    return DecoderSpec(
        name=name,
        modalities=frozenset({modality}),
        keyed_by=keyed_by,
        card_alias=card_alias,
        description=description,
        has_bundled_controls=has_bundled_controls,
        genetic_label=genetic_label,
    )


_CARD = "nadig/replogle"

DECODERS: Mapping[str, DecoderSpec] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            _spec("dong", "cytokine", "Dong PBMC cytokine stimulation screen"),
            _spec("emeraldbay", "small_molecule", "EmeraldBay small-molecule screen"),
            _spec(
                "hepg2", "genetic", "HepG2 CRISPR knockdown",
                keyed_by="cell_line", card_alias=_CARD, genetic_label="knockdown",
            ),
            _spec(
                "jurkat", "genetic", "Jurkat CRISPR knockdown",
                keyed_by="cell_line", card_alias=_CARD, genetic_label="knockdown",
            ),
            _spec(
                "k562", "genetic", "K562 CRISPR knockdown",
                keyed_by="cell_line", card_alias=_CARD, genetic_label="knockdown",
                has_bundled_controls=True,
            ),
            _spec("l1000", "small_molecule", "L1000 small-molecule perturbation set"),
            _spec(
                "norman", "genetic", "Norman CRISPR activation screen",
                genetic_label="activation",
            ),
            _spec("parse", "cytokine", "Parse 10M PBMC cytokine stimulation screen"),
            _spec(
                "rpe1", "genetic", "RPE1 CRISPR knockdown",
                keyed_by="cell_line", card_alias=_CARD, genetic_label="knockdown",
            ),
            _spec("sciplex", "small_molecule", "sci-Plex small-molecule screen"),
            _spec(
                "tahoe", "small_molecule", "Tahoe small-molecule screen",
                has_bundled_controls=True,
            ),
            _spec("tisch", "clinical", "TISCH2 patient tumour cohorts under clinical therapies"),
            _spec(
                "vcc", "genetic", "Virtual Cell Challenge CRISPR knockdown",
                genetic_label="knockdown",
            ),
        )
    }
)  # fmt: skip


def get_decoder(name: str) -> DecoderSpec:
    """Look up a decoder by name; an unknown name raises with close-match suggestions."""
    try:
        return DECODERS[name]
    except KeyError:
        suggestions = tuple(get_close_matches(name, DECODERS, n=3))
        raise UnknownDecoderError(name, suggestions=suggestions) from None


def _genetic_labels(p: Perturbation) -> frozenset[GeneticLabel]:
    """Which genetic directions the typed leaves ask for (raw text declares none)."""
    leaves = p.parts if isinstance(p, Combination) else (p,)
    labels: set[GeneticLabel] = set()
    for leaf in leaves:
        if isinstance(leaf, GeneKnockdown):
            labels.add("knockdown")
        elif isinstance(leaf, GeneActivation):
            labels.add("activation")
    return frozenset(labels)


def decoders_for(perturbation: Perturbation) -> tuple[DecoderSpec, ...]:
    """Every decoder that can take this perturbation, sorted by name; never picks one.

    A decoder qualifies when its modalities cover the perturbation's, and, for typed
    gene perturbations, its ``genetic_label`` matches (knockdown vs activation). A
    mixed-modality combination, or one mixing knockdown with activation, has no
    single decoder and returns ``()``.
    """
    needed = modalities_of(perturbation)
    labels = _genetic_labels(perturbation)
    if len(labels) > 1:
        return ()
    return tuple(
        spec
        for _, spec in sorted(DECODERS.items())
        if spec.modalities >= needed and (not labels or spec.genetic_label in labels)
    )
