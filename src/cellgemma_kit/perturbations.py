"""Typed perturbation values, validated at construction so a bad value cannot exist.

Rendering into prompt text, and every check that needs a decoder or knowledge
graph (modality fit, KG sentence present), belongs to ``prompt.py``.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, assert_never, get_args

from cellgemma_kit.errors import PerturbationFormatError
from cellgemma_kit.genes import normalize_symbol

Modality = Literal["small_molecule", "genetic", "cytokine", "clinical"]

# The only unit the model card demonstrates (design section 10, row 18).
ALLOWED_UNITS = frozenset({"uM"})

# Prompt structure a free-text field must not be able to forge or terminate.
_RESERVED_MARKERS = (
    "Source:",
    "Target:",
    "Mean Global prediction:",
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
)

_PLAIN_DECIMAL = re.compile(r"[0-9]+(\.[0-9]+)?")


def _check_text(field: str, value: object) -> str:
    """Shared guard for every free-text field: str, non-blank, one line, no prompt markers.

    Non-ASCII (Greek letters, en-dashes) is legitimate and is preserved untouched.
    """
    if not isinstance(value, str):
        message = f"{field} must be a str, got {type(value).__name__}"
        raise TypeError(message)
    if not value.strip():
        raise PerturbationFormatError(value, field=field, reason="must not be empty")
    for char in value:
        # Cc covers \n \r \t NUL and NEL; Zl/Zp cover U+2028/U+2029.
        if unicodedata.category(char) in {"Cc", "Zl", "Zp"}:
            raise PerturbationFormatError(
                value,
                field=field,
                reason=f"must be a single line without control characters ({char!r})",
            )
    for marker in _RESERVED_MARKERS:
        if marker in value:
            raise PerturbationFormatError(
                value, field=field, reason=f"contains reserved marker {marker!r}"
            )
    return value


def _check_smiles(value: object) -> None:
    """Syntactic only: non-empty, no whitespace, ``()`` and ``[]`` properly nested.

    The kit makes no claim that the string is a chemically valid SMILES.
    """
    text = _check_text("smiles", value)
    if any(c.isspace() for c in text):
        raise PerturbationFormatError(text, field="smiles", reason="must not contain whitespace")
    closers = {")": "(", "]": "["}
    stack: list[str] = []
    for char in text:
        if char in "([":
            stack.append(char)
        elif char in closers and (not stack or stack.pop() != closers[char]):
            raise PerturbationFormatError(text, field="smiles", reason=f"unbalanced {char!r}")
    if stack:
        raise PerturbationFormatError(text, field="smiles", reason=f"unclosed {stack[-1]!r}")


def _check_concentration(value: object) -> None:
    # A float would put repr noise (0.30000000000000004) into the prompt.
    if isinstance(value, Decimal):
        if not value.is_finite() or value < 0 or (value.is_zero() and value.is_signed()):
            raise PerturbationFormatError(
                value, field="concentration", reason="must be finite and >= 0 (not -0)"
            )
        if "E" in str(value):
            # str() would print exponent form, which the model was never trained to read.
            raise PerturbationFormatError(
                value,
                field="concentration",
                reason="must render as a plain decimal, not exponent form (pass a str instead)",
            )
    elif isinstance(value, str):
        if _PLAIN_DECIMAL.fullmatch(value) is None:
            raise PerturbationFormatError(
                value,
                field="concentration",
                reason="must be a plain non-negative decimal such as '0.5'",
            )
    else:
        message = f"concentration must be a Decimal or str, got {type(value).__name__}"
        raise TypeError(message)


@dataclass(frozen=True)
class SmallMolecule:
    """A drug at a concentration. SMILES is checked syntactically, not chemically."""

    name: str
    smiles: str
    concentration: Decimal | str
    unit: str = "uM"

    def __post_init__(self) -> None:
        _check_text("name", self.name)
        _check_smiles(self.smiles)
        _check_concentration(self.concentration)
        if self.unit not in ALLOWED_UNITS:
            allowed = ", ".join(sorted(ALLOWED_UNITS))
            raise PerturbationFormatError(
                self.unit, field="unit", reason=f"must be one of: {allowed}"
            )


@dataclass(frozen=True)
class GeneKnockdown:
    """CRISPR knockdown of one gene; the KG sentence is resolved at render time."""

    gene: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "gene", normalize_symbol(self.gene))


@dataclass(frozen=True)
class GeneActivation:
    """CRISPR activation of one gene (the ``norman`` dataset); differs from knockdown by label."""

    gene: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "gene", normalize_symbol(self.gene))


@dataclass(frozen=True)
class Cytokine:
    """A cytokine, identified by its gene symbol."""

    gene: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "gene", normalize_symbol(self.gene))


@dataclass(frozen=True)
class Clinical:
    """A clinical treatment, free text."""

    treatment: str

    def __post_init__(self) -> None:
        _check_text("treatment", self.treatment)


@dataclass(frozen=True)
class RawPerturbation:
    """Pre-rendered perturbation text for callers who bypass the typed forms."""

    text: str
    modality: Modality

    def __post_init__(self) -> None:
        _check_text("text", self.text)
        if self.modality not in get_args(Modality):
            allowed = ", ".join(get_args(Modality))
            raise PerturbationFormatError(
                self.modality, field="modality", reason=f"must be one of: {allowed}"
            )


Leaf = SmallMolecule | GeneKnockdown | GeneActivation | Cytokine | Clinical | RawPerturbation
_LEAF_TYPES = get_args(Leaf)


@dataclass(frozen=True)
class Combination:
    """Two or more simultaneous perturbations; combinations do not nest."""

    parts: tuple[Leaf, ...]

    def __post_init__(self) -> None:
        if isinstance(self.parts, (str, bytes)):
            message = "parts must be an iterable of Perturbation values, not a single str"
            raise TypeError(message)
        parts = tuple(self.parts)
        for part in parts:
            if isinstance(part, Combination):
                raise PerturbationFormatError(
                    part, field="parts", reason="combinations must not nest"
                )
            if not isinstance(part, _LEAF_TYPES):
                message = f"parts must be Perturbation values, got {type(part).__name__}"
                raise TypeError(message)
        if len(parts) < 2:  # noqa: PLR2004
            raise PerturbationFormatError(
                parts, field="parts", reason="a combination needs at least 2 parts"
            )
        object.__setattr__(self, "parts", parts)


Perturbation = Leaf | Combination


def modalities_of(p: Perturbation) -> frozenset[Modality]:
    """The set of modalities a perturbation uses; a combination is the union of its parts."""
    if isinstance(p, Combination):
        return frozenset(m for part in p.parts for m in modalities_of(part))
    if isinstance(p, SmallMolecule):
        return frozenset({"small_molecule"})
    if isinstance(p, (GeneKnockdown, GeneActivation)):
        return frozenset({"genetic"})
    if isinstance(p, Cytokine):
        return frozenset({"cytokine"})
    if isinstance(p, Clinical):
        return frozenset({"clinical"})
    return frozenset({p.modality})


def contains_raw(p: Perturbation) -> bool:
    """True for a RawPerturbation or a Combination holding one, at any depth (unvalidated prompt).

    Exhaustive: adding a Perturbation type without handling it here fails pyright.
    """
    match p:
        case RawPerturbation():
            return True
        case Combination(parts=parts):
            return any(contains_raw(part) for part in parts)
        case SmallMolecule() | GeneKnockdown() | GeneActivation() | Cytokine() | Clinical():
            return False
        case _:
            assert_never(p)
