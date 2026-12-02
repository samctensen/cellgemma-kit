"""A decoder's three pieces together: its gene list, its mean-shift vector and its MLP weights.

Everything downstream (prompting, parsing, decoding) is keyed to one context. Mixing two would
shift every value by another dataset's offsets and give a confident, wrong prediction, so a
profile is checked against the context's gene fingerprint before it is used.

The gene list is the key order of ``decoders/<name>/mean_delta_global.json``, uppercased: one
file yields both the gene index and the mean-shift vector, so they cannot disagree. Only
``k562`` and ``tahoe`` also ship control cells, whose own gene list is an independent record of
the same order; where it exists it is compared against the first, and that comparison is the
only runtime evidence for the rule. That evidence comes from two decoders and is extrapolated
to the other eleven, where the check never runs.
"""

import json
import math
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import numpy.typing as npt

from cellgemma_kit.assets import AssetSource, default_source
from cellgemma_kit.assets.controls import ControlStore
from cellgemma_kit.decoder import ExpressionDecoder
from cellgemma_kit.errors import (
    AssetSchemaError,
    ContextMismatchError,
    NoBundledControlsError,
    ValidationError,
)
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.profile import CellProfile
from cellgemma_kit.registry import DECODERS, DecoderSpec, get_decoder

_FLOAT32_MAX = float(np.finfo(np.float32).max)
_NO_CONTROLS_ADVICE = (
    "Supply your own baseline with CellProfile.from_mapping or profile_from_anndata."
)


def _mean_delta_path(name: str) -> str:
    return f"decoders/{name}/mean_delta_global.json"


def _schema_error(name: str, problem: str) -> AssetSchemaError:
    return AssetSchemaError(f"decoder {name!r}: {_mean_delta_path(name)} {problem}")


@dataclass(frozen=True, eq=False)
class MeanDelta:
    """A mean-shift vector tagged with the file it was read from.

    Only ``_read_mean_delta`` makes one from data: ``origin`` is the repo-relative path it
    actually opened, so a vector copied from another decoder's context carries that decoder's
    path and a context refuses it. A bare array could not say where it came from, and all
    four 18,238-gene decoders are the same length.
    """

    values: npt.NDArray[np.float32]
    origin: str

    def __len__(self) -> int:
        return len(self.values)


def _read_mean_delta(source: AssetSource, name: str) -> tuple[GeneIndex, MeanDelta]:
    """The decoder's gene index (file key order, uppercased) and its tagged shift vector."""
    filename = _mean_delta_path(name)
    path = source.path(filename)

    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _schema_error(name, f"is not readable JSON ({exc})") from exc
    if not isinstance(raw, dict) or not raw:
        raise _schema_error(name, "must be a non-empty JSON object of gene to shift")
    entries = cast("dict[str, object]", raw)
    values: list[float] = []
    for key, value in entries.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise _schema_error(name, f"has a non-numeric shift for {key!r}: {value!r}")
        if abs(value) > _FLOAT32_MAX or not math.isfinite(value):
            raise _schema_error(
                name, f"has a shift for {key!r} that is not a finite float32: {value!r}"
            )
        values.append(float(value))
    try:
        genes = GeneIndex.from_symbols(entries)  # uppercases; a collision or blank key raises
    except ValidationError as exc:
        raise _schema_error(name, f"has an unusable gene list ({exc})") from exc
    shifts = np.asarray(values, dtype=np.float64).astype(np.float32)
    shifts.setflags(write=False)
    return genes, MeanDelta(shifts, filename)


def _first_difference(left: tuple[str, ...], right: tuple[str, ...]) -> int | None:
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return None


@dataclass(frozen=True, eq=False)
class DecoderContext:
    """One decoder's gene list, mean-shift vector and weights, tied to one asset source.

    The controls file is large and optional, so the store behind ``control`` is opened on
    first use, never at load: a caller who brings their own profile never pays for it.
    """

    spec: DecoderSpec
    source: AssetSource = field(repr=False)
    genes: GeneIndex
    mean_delta: MeanDelta
    decoder: ExpressionDecoder = field(repr=False)
    _opened: list[ControlStore] = field(default_factory=list[ControlStore], init=False, repr=False)

    def __post_init__(self) -> None:
        """Refuse pieces that cannot belong together, by provenance rather than shape."""
        name = self.spec.name
        if self.decoder.dataset != name:
            message = (
                f"Decoder context for {name!r} is inconsistent: "
                f"the decoder weights were loaded for {self.decoder.dataset!r}, not {name!r}; "
                f"every decoder is the same width, so a mix would predict plausibly and wrongly"
            )
            raise ContextMismatchError(message)
        if self.mean_delta.origin != _mean_delta_path(name):
            message = (
                f"Decoder context for {name!r} is inconsistent: "
                f"the mean-delta vector was read from {self.mean_delta.origin!r}, not "
                f"{_mean_delta_path(name)!r}; every decoder's vector can be the same length, "
                f"so a mix would shift every value by another dataset's offsets"
            )
            raise ContextMismatchError(message)
        if len(self.genes) != len(self.mean_delta):
            message = (
                f"Decoder context for {name!r} is inconsistent: "
                f"{len(self.genes)} genes but {len(self.mean_delta)} mean-delta values"
            )
            raise ContextMismatchError(message)

    @property
    def repo(self) -> str:
        return self.source.repo

    @property
    def revision(self) -> str:
        return self.source.revision

    def _controls(self) -> ControlStore:
        """The control store, opened and cross-validated on first use; the one way in.

        The decoder's name is its dataset key in ``controls_sample.json``. The check compares
        the uppercased mean-delta order with the store's, exactly and as sequences: a set
        comparison would miss a reordering, which silently shifts every value.
        """
        if not self.spec.has_bundled_controls:
            available = tuple(sorted(n for n, s in DECODERS.items() if s.has_bundled_controls))
            raise NoBundledControlsError(
                self.spec.name, available=available, instead=_NO_CONTROLS_ADVICE
            )
        if self._opened:
            return self._opened[0]
        store = ControlStore.open(self.source)
        theirs = store.genes(self.spec.name).symbols
        if theirs != self.genes.symbols:
            position = _first_difference(self.genes.symbols, theirs)
            where = (
                f"first differing at position {position}: {self.genes.symbols[position]!r} in "
                f"mean_delta_global.json against {theirs[position]!r} in controls_sample.json"
                if position is not None
                else "one is a prefix of the other"
            )
            message = (
                f"Decoder {self.spec.name!r}: mean_delta_global.json lists {len(self.genes)} "
                f"genes and controls_sample.json lists {len(theirs)}, in a different order "
                f"({where}). Control cells are aligned to the second, so using them would shift "
                f"every value."
            )
            raise AssetSchemaError(message)
        self._opened.append(store)
        return store

    @property
    def n_controls(self) -> int:
        """How many bundled control cells this decoder ships (0 for eleven of the thirteen)."""
        if not self.spec.has_bundled_controls:
            return 0
        return self._controls().n_cells(self.spec.name)

    def control(self, index: int = 0) -> CellProfile:
        """A bundled control cell as a profile, labelled with its source cell id."""
        store = self._controls()
        expression = store.cell(self.spec.name, index)
        label = store.cell_id(self.spec.name, index)
        return CellProfile(self.genes, expression, "bundled_control", 1.0, label)

    def baseline(self, cell: CellProfile) -> npt.NDArray[np.float32]:
        """What the decoder is shown as the unperturbed cell: ``max(0, cell + mean_delta)``.

        ``cell`` must be aligned to this context's genes. Scale is the caller's concern and is
        invisible here: the numbers are used as given.
        """
        if cell.genes.fingerprint != self.genes.fingerprint:
            message = (
                f"Profile gene fingerprint {cell.genes.fingerprint} does not match decoder "
                f"{self.spec.name!r} ({self.genes.fingerprint}): it was built for a different "
                f"gene list"
            )
            raise ContextMismatchError(message)
        return np.maximum(cell.expression + self.mean_delta.values, np.float32(0.0))


def load_context(decoder: str, *, source: AssetSource | None = None) -> DecoderContext:
    """Assemble the context for ``decoder``; touches only that decoder's three small files."""
    spec = get_decoder(decoder)
    src = source if source is not None else default_source()
    genes, mean_delta = _read_mean_delta(src, spec.name)
    base = f"decoders/{spec.name}"
    network = ExpressionDecoder.from_files(
        src.path(f"{base}/config.json"),
        src.path(f"{base}/model.safetensors"),
        dataset=spec.name,
    )
    return DecoderContext(spec, src, genes, mean_delta, network)
