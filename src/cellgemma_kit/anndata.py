"""The AnnData boundary: pseudobulk a population into a profile, and predictions back out.

Needs the ``anndata`` extra. Importing this module is free; ``anndata`` itself is imported when
one of the two functions runs, and its absence raises ``MissingExtraError``.
"""

import importlib
import json
import math
import warnings
from collections.abc import Sequence
from dataclasses import asdict
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt

from cellgemma_kit.context import DecoderContext
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    ContextMismatchError,
    MissingExtraError,
    NoBundledControlsError,
    ProfileError,
)
from cellgemma_kit.prediction import Prediction
from cellgemma_kit.profile import CellProfile

if TYPE_CHECKING:
    from anndata import AnnData

_EXTRA: Final = "anndata"
# A caller's target_sum this far (relative) from the decoder's measured one earns a warning.
_TARGET_DISAGREEMENT = 0.01


def _import(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise MissingExtraError(_EXTRA) from exc


def _is_sparse(matrix: object) -> bool:
    return bool(_import("scipy.sparse").issparse(matrix))


def _row_selection(adata: Any, mask: Any) -> npt.NDArray[np.intp] | None:  # noqa: ANN401
    """Row positions a mask picks out, or ``None`` for every row; refuses a mask that misleads."""
    if mask is None:
        return None
    index = getattr(mask, "index", None)
    if index is not None and not index.equals(adata.obs_names):
        message = (
            "mask is a pandas Series whose index differs from adata.obs_names; "
            "refusing to align it silently"
        )
        raise ValueError(message)
    values = np.asarray(mask)
    if values.dtype != np.bool_:
        message = (
            f"mask must be boolean, got dtype {values.dtype}; an integer array would be read as "
            f"row positions and a 0/1 array silently picks the wrong cells"
        )
        raise ValueError(message)
    if values.shape != (adata.n_obs,):
        message = f"mask has shape {values.shape} but adata has {adata.n_obs} observations"
        raise ValueError(message)
    rows: npt.NDArray[np.intp] = np.arange(values.size)[values]
    if rows.size == 0:
        message = "mask selects no cells"
        raise ValueError(message)
    return rows


def _symbols(adata: Any, gene_symbols: str | None) -> list[str | None]:  # noqa: ANN401
    """One symbol per variable; a missing or blank one is ``None`` but still adds to the library."""
    if gene_symbols is None:
        raw: list[object] = list(adata.var_names)
    else:
        if gene_symbols not in adata.var.columns:
            message = (
                f"gene_symbols={gene_symbols!r} is not a column of adata.var "
                f"(columns: {', '.join(map(str, adata.var.columns)) or 'none'})"
            )
            raise ValueError(message)
        raw = list(adata.var[gene_symbols])
    pandas = _import("pandas")
    out: list[str | None] = []
    for value in raw:
        text = None if pandas.isna(value) else str(value)
        out.append(text if text is not None and text.strip() else None)
    return out


def _matrix(adata: Any, layer: str | None) -> Any:  # noqa: ANN401
    if layer is None:
        if adata.X is None:
            message = "adata.X is None; pass layer= to name the matrix to use"
            raise ValueError(message)
        return adata.X
    if layer not in adata.layers:
        # anndata 0.13 also lists None (the X matrix itself) among a layers mapping's keys.
        available = ", ".join(str(k) for k in adata.layers if k is not None) or "none"
        message = f"layer {layer!r} not in adata.layers ({available})"
        raise ValueError(message)
    return adata.layers[layer]


def _entries(matrix: Any) -> npt.NDArray[np.floating[Any]]:  # noqa: ANN401
    """The stored values of ``matrix`` (non-zeros only when sparse), for whole-matrix checks."""
    stored = matrix.data if _is_sparse(matrix) else np.asarray(matrix)
    return np.asarray(stored, dtype=np.float64)


def _check_counts(matrix: Any, symbols: Sequence[str | None]) -> list[str]:  # noqa: ANN401
    """Refuse values that cannot be counts; return notes for values that are only suspicious."""
    values = _entries(matrix)
    if values.size and (not np.isfinite(values).all() or values.min() < 0):
        dense = np.asarray(matrix.toarray() if _is_sparse(matrix) else matrix, dtype=np.float64)
        bad = ~np.isfinite(dense).all(axis=0) | (dense < 0).any(axis=0)
        positions: list[int] = np.arange(bad.size)[bad].tolist()
        names = tuple(symbols[i] or f"<variable {i}>" for i in positions)
        shown = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")  # noqa: PLR2004
        message = (
            f"Expression values are negative or not finite in the counts for "
            f"{len(names)} gene(s): {shown}"
        )
        raise ProfileError(message)
    if values.size and (values != np.floor(values)).any():
        note = (
            "counts=True but the matrix holds non-integer values, which raw counts do not; "
            "if it is already normalised, pass counts=False, otherwise it will be normalised twice"
        )
        return [note]
    return []


def _library_target(ctx: DecoderContext, target_sum: float | None, notes: list[str]) -> float:
    """The library size to normalise to: the decoder dataset's own, measured from a control."""
    measured: float | None = None
    try:
        control = ctx.control(0)
    except NoBundledControlsError:
        if target_sum is None:
            message = (
                f"Decoder {ctx.spec.name!r} ships no bundled control cells, so the library size "
                f"its dataset was normalised to cannot be measured, and guessing one would give "
                f"confident wrong predictions (the two measurable decoders were normalised to "
                f"12142 for k562 and 1543 for tahoe, so the usual 10000 would be 1.2x and 6.5x "
                f"off). Pass target_sum= if you know it, or normalise and log1p the data yourself "
                f"and pass counts=False"
            )
            raise ProfileError(message) from None
    else:
        measured = float(np.expm1(control.expression.astype(np.float64)).sum())
    if target_sum is None:
        assert measured is not None  # noqa: S101 - the except branch raised
        return measured
    if measured is not None and abs(target_sum - measured) > _TARGET_DISAGREEMENT * measured:
        notes.append(
            f"target_sum={target_sum:g} differs from the {measured:g} that decoder "
            f"{ctx.spec.name!r}'s bundled controls were normalised to; a mismatched scale "
            f"gives wrong expression values from a correct prompt"
        )
    return target_sum


def profile_from_anndata(  # noqa: PLR0913
    adata: "AnnData",
    ctx: DecoderContext,
    *,
    mask: Any = None,  # noqa: ANN401 - a bool array or a pandas Series
    layer: str | None = None,
    gene_symbols: str | None = None,
    counts: bool,
    min_coverage: float = 0.8,
    label: str | None = None,
    target_sum: float | None = None,
) -> CellProfile:
    """Pseudobulk the cells ``mask`` selects into a profile aligned to ``ctx``'s genes.

    ``counts`` has no default. ``counts=True``: the matrix is raw counts; the selected cells are
    summed, normalised to the decoder dataset's library size and ``log1p``-ed, like
    ``scanpy.pp.normalize_total`` then ``log1p``. The library size is the sum over *all*
    variables of ``adata``, including genes outside the decoder's panel, so extra genes dilute
    the panel as they would in the training data. The target size is measured from the decoder's
    bundled controls (12142 for ``k562``, 1543 for ``tahoe``, so scanpy's usual 10000 would be
    1.2x and 6.5x off), which only those two decoders have; any other decoder needs
    ``target_sum=`` (else ``ProfileTargetUnknownError``). ``counts=False``: the matrix is already
    normalised and logged; the selected cells' mean is taken and ``CellProfile`` range-checks it.
    The mean of log values is not the log of the summed counts, so the two modes differ.

    ``mask`` is a boolean array or a Series indexed like ``adata.obs_names``; ``None`` is every
    cell. ``gene_symbols`` names an ``adata.var`` column holding symbols; ``None`` uses
    ``var_names``. Variables with a missing symbol are ignored but still count in the library.
    The matrix must be in memory, dense or scipy-sparse.
    """
    _import(_EXTRA)
    if target_sum is not None:
        if counts is not True:
            message = "target_sum only applies to counts=True; normalised data is taken as it is"
            raise ValueError(message)
        if not (math.isfinite(target_sum) and target_sum > 0):
            message = f"target_sum must be a positive finite number, got {target_sum!r}"
            raise ValueError(message)
    rows = _row_selection(adata, mask)
    matrix = _matrix(adata, layer)
    if rows is not None:
        matrix = matrix[rows]
    symbols = _symbols(adata, gene_symbols)
    notes: list[str] = []
    if counts:
        notes.extend(_check_counts(matrix, symbols))
        total = np.asarray(matrix.sum(axis=0), dtype=np.float64).ravel()
        library = float(total.sum())
        if library <= 0:
            message = "Only 0 genes have expression above zero; at least 1 are required"
            raise ProfileError(message)
        expression = np.log1p(total / library * _library_target(ctx, target_sum, notes))
    else:
        expression = np.asarray(matrix.mean(axis=0), dtype=np.float64).ravel()
    kept = [i for i, s in enumerate(symbols) if s is not None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        profile = CellProfile.from_vector(
            expression[kept],
            [s for s in symbols if s is not None],
            ctx.genes,
            min_coverage=min_coverage,
            label=label,
        )
    # The profile warns about user-supplied data from inside this module; point every warning
    # at the caller's line instead.
    for note in notes:
        warnings.warn(note, CellGemmaKitWarning, stacklevel=2)
    for item in caught:
        warnings.warn(item.message, item.category, stacklevel=2)
    return profile


def _stack(arrays: list[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
    return np.array(arrays, dtype=np.float32)


def _collapse(values: Sequence[str]) -> str | list[str]:
    """The one value every prediction shares, else the distinct values in first-seen order."""
    distinct = list(dict.fromkeys(values))
    return distinct[0] if len(distinct) == 1 else distinct


def predictions_to_anndata(predictions: Sequence[Prediction]) -> "AnnData":
    """A new ``AnnData``: one observation per prediction, one variable per dataset gene.

    ``X`` is the predicted expression; layers ``lfc``, ``baseline`` and ``control`` hold the rest.
    ``obs`` records decoder, perturbation text, tag (missing when the request had none),
    ``kept_fraction``, ``truncated``, ``control_origin`` and ``prompt_validated`` per row.
    ``uns["cellgemma_kit"]`` records provenance: each field is a string when every prediction
    agrees and a list of the distinct values when they do not. Predictions over different gene
    lists cannot share a ``var`` axis and raise ``ContextMismatchError``.
    """
    anndata = _import(_EXTRA)
    pandas = _import("pandas")
    items = list(predictions)
    if not items:
        message = "predictions is empty; there is nothing to put in an AnnData"
        raise ValueError(message)
    first = items[0]
    for item in items[1:]:
        if item.genes.fingerprint != first.genes.fingerprint:
            message = (
                f"Mismatch in prediction gene fingerprint for decoder "
                f"{item.provenance.decoder!r}: expected {first.genes.fingerprint}, got "
                f"{item.genes.fingerprint}. The pieces were built from different sources."
            )
            raise ContextMismatchError(message)
    provenance = [p.provenance for p in items]
    uns: dict[str, Any] = {
        "kit_version": _collapse([v.kit_version for v in provenance]),
        "repo": _collapse([v.repo for v in provenance]),
        "revision": _collapse([v.revision for v in provenance]),
        "decoder": _collapse([v.decoder for v in provenance]),
        "runner": _collapse([v.runner for v in provenance]),
        "generation": _collapse(
            [json.dumps(asdict(v.generation), sort_keys=True) for v in provenance]
        ),
        "genes_fingerprint": first.genes.fingerprint,
    }
    # Built without DataFrame arguments on purpose: anndata 0.13 on pandas 3 reads a deprecated
    # pandas option whenever it is handed a frame, and the warning would land in the caller's code.
    result: AnnData = anndata.AnnData(
        X=_stack([p.expression for p in items]),
        layers={
            "lfc": _stack([p.lfc for p in items]),
            "baseline": _stack([p.baseline for p in items]),
            "control": _stack([p.control for p in items]),
        },
        uns={"cellgemma_kit": uns},
    )
    result.var_names = list(first.genes.symbols)
    result.obs["decoder"] = [p.provenance.decoder for p in items]
    result.obs["perturbation"] = [p.prompt.perturbation_text for p in items]
    result.obs["tag"] = pandas.array([p.tag for p in items], dtype="string")
    result.obs["kept_fraction"] = [p.response.report.kept_fraction for p in items]
    result.obs["truncated"] = [p.response.report.truncated for p in items]
    result.obs["control_origin"] = [p.provenance.control_origin for p in items]
    result.obs["prompt_validated"] = [p.provenance.prompt_validated for p in items]
    return result
