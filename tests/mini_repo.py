"""The synthetic mini model repo every offline test runs against, and its generator.

It mirrors ``google/cellgemma-e4b`` file for file (same names, nesting and JSON shapes)
and reproduces three properties of the real data that a tidy fixture would hide:

* ``controls_sample.json`` covers only some decoders (``k562`` and ``tahoe``, as in
  the real repo); ``sciplex`` ships no controls.
* The gene list comes from ``mean_delta_global.json`` key order. Where a decoder also
  has controls, the two orders agree exactly.
* Some decoders (``tahoe``, ``sciplex``) have mixed-case ``mean_delta_global.json``
  keys, as seven real decoders do; ``k562`` is already uppercase.

The generated tree under ``tests/fixtures/mini_repo`` is committed, so tests need no
generation step. ``python tests/mini_repo.py`` regenerates it, and a test fails if the
committed tree drifts from this module.
"""

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file  # pyright: ignore[reportUnknownVariableType]

MINI_REPO_DIR = Path(__file__).parent / "fixtures" / "mini_repo"

# Uppercase panel in a deliberate (non-sorted) order, so order-sensitive bugs show.
MINI_GENES: tuple[str, ...] = (
    "GAPDH", "ACTB", "MYC", "TP53", "EP300", "BRCA1", "CDKN2A", "E2F1", "MAX", "BIN1",
    "TRRAP", "KAT2A", "GSK3B", "FBXW7", "ZBTB17", "RPL13", "RPS18", "B2M", "MALAT1",
    "HSPA1A", "JUN", "FOS", "CD74", "IL6", "STAT1", "NFKB1", "SOD2", "LDHA", "PKM", "VIM",
)  # fmt: skip

# Decoder name -> its gene panel (the key order of its mean_delta_global.json). sciplex
# deliberately differs from the others (a reversed 24-gene subset) so that nothing can
# get away with assuming one global gene list.
MINI_DECODER_GENES: Mapping[str, tuple[str, ...]] = {
    "k562": MINI_GENES,
    "tahoe": MINI_GENES,
    "sciplex": tuple(reversed(MINI_GENES[:24])),
}
MINI_DECODERS: tuple[str, ...] = tuple(MINI_DECODER_GENES)

# The keys of controls_sample.json: one genetic decoder, one small-molecule decoder.
MINI_DATASETS: tuple[str, ...] = ("k562", "tahoe")
MINI_DECODERS_WITHOUT_CONTROLS: tuple[str, ...] = tuple(
    d for d in MINI_DECODERS if d not in MINI_DATASETS
)
# Decoders whose mean_delta_global.json keys are not all uppercase.
MINI_MIXED_CASE_DECODERS: tuple[str, ...] = ("tahoe", "sciplex")

CELLS_PER_DATASET = 3

MINI_KG_SENTENCES: Mapping[str, str] = {
    "MYC": "MYC is a transcription factor that regulates cell growth and proliferation.",
    "TP53": "TP53 encodes a tumour suppressor that responds to DNA damage.",
    "EP300": "EP300 is a histone acetyltransferase that acts as a transcriptional coactivator.",
    "BRCA1": "BRCA1 participates in homologous recombination repair of DNA breaks.",
    "IFNG": "IFNG encodes interferon gamma, a cytokine central to antiviral immunity.",
    "TNF": "TNF encodes a pro-inflammatory cytokine produced mainly by macrophages.",
}

_INPUT_DIM = 12
_HIDDEN = (32, 32, 32)


def _seed(*parts: str) -> int:
    """A process-independent seed (``hash()`` is salted per process)."""
    return int.from_bytes(hashlib.sha256("/".join(parts).encode()).digest()[:4], "big")


def _dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _mixed_case(symbol: str, index: int) -> str:
    return symbol.capitalize() if index % 2 == 0 else symbol.lower()


def _mean_delta(decoder: str) -> dict[str, float]:
    genes = MINI_DECODER_GENES[decoder]
    rng = np.random.RandomState(_seed(decoder, "mean_delta"))
    values = np.round(rng.normal(0.0, 0.1, len(genes)), 6)
    if decoder in MINI_MIXED_CASE_DECODERS:
        keys = [_mixed_case(g, i) for i, g in enumerate(genes)]
    else:
        keys = list(genes)
    return {k: float(v) for k, v in zip(keys, values, strict=True)}


def prompt_sentence(expression: list[float], genes: tuple[str, ...]) -> str:
    """Card rule: positive values only, ranked by expression descending, space-joined."""
    ranked = sorted(
        (i for i, v in enumerate(expression) if v > 0), key=lambda i: (-expression[i], i)
    )
    return " ".join(genes[i] for i in ranked)


def _controls() -> dict[str, object]:
    out: dict[str, object] = {}
    for dataset in MINI_DATASETS:
        genes = MINI_DECODER_GENES[dataset]
        rng = np.random.RandomState(_seed(dataset, "controls"))
        cells: list[dict[str, object]] = []
        for n in range(CELLS_PER_DATASET):
            raw = np.round(rng.gamma(2.0, 1.0, len(genes)), 4)
            raw[rng.random_sample(len(genes)) < 0.4] = 0.0  # sparse: zeros must not be ranked
            expression = [float(v) for v in raw]
            positives = [v for v in expression if v > 0]
            if len(set(positives)) != len(positives):
                message = f"tie in {dataset} cell {n}; pick another seed"
                raise RuntimeError(message)
            cells.append(
                {
                    "cell_id": f"{dataset}_ctrl_{n}",
                    "expression": expression,
                    "prompt_sentence": prompt_sentence(expression, genes),
                }
            )
        out[dataset] = {"genes": list(genes), "cells": cells}
    return out


def _weights(decoder: str) -> dict[str, np.ndarray]:
    """Random weights in the real state_dict key layout (BatchNorm in, then an MLP)."""
    rng = np.random.RandomState(_seed(decoder, "weights"))
    width = _INPUT_DIM + 1

    def f32(*shape: int) -> np.ndarray:
        return np.round(rng.normal(0.0, 0.1, shape), 6).astype(np.float32)

    def bn(prefix: str, size: int) -> dict[str, np.ndarray]:
        return {
            f"{prefix}.bias": f32(size),
            f"{prefix}.num_batches_tracked": np.array(0, dtype=np.int64),
            f"{prefix}.running_mean": f32(size),
            f"{prefix}.running_var": np.abs(f32(size)) + np.float32(1.0),
            f"{prefix}.weight": f32(size),
        }

    mlp0 = bn("mlp.0", width)
    # ``bn0`` is the same module registered a second time: identical tensors, as in the real repo
    state = {**{k.replace("mlp.0.", "bn0.", 1): v for k, v in mlp0.items()}, **mlp0}
    sizes = (width, *_HIDDEN, 1)
    for layer, (n_in, n_out) in zip((1, 3, 5, 7), pairwise(sizes), strict=True):
        state[f"mlp.{layer}.weight"] = f32(n_out, n_in)
        state[f"mlp.{layer}.bias"] = f32(n_out)
    return dict(sorted(state.items()))


def build_mini_repo(root: Path) -> None:
    """Write the mini repo into ``root`` (created if needed). Fully deterministic."""
    root.mkdir(parents=True, exist_ok=True)
    _dump(root / "controls_sample.json", _controls())
    _dump(root / "kg_sentences.json", dict(MINI_KG_SENTENCES))
    for decoder in MINI_DECODERS:
        d = root / "decoders" / decoder
        _dump(d / "config.json", {"input_dim": _INPUT_DIM, "hidden_dims": list(_HIDDEN)})
        _dump(d / "mean_delta_global.json", _mean_delta(decoder))
        save_file(_weights(decoder), str(d / "model.safetensors"))


def tree_digest(root: Path) -> dict[str, str]:
    """Relative path -> sha256 of every file under ``root``."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# --- corruption -------------------------------------------------------------------
# Each kind takes the root of a pristine copy and damages exactly one thing. Later
# tasks add kinds here; an unknown kind raises rather than returning a clean repo.


def _edit_json(path: Path, edit: Callable[[Any], object]) -> None:
    path.write_text(json.dumps(edit(json.loads(path.read_text())), indent=2) + "\n")


def _drop_cells_key(obj: dict[str, Any]) -> dict[str, Any]:
    del obj["k562"]["cells"]
    return obj


def _swap_first_two_genes(obj: dict[str, Any]) -> dict[str, Any]:
    """Controls genes now disagree with mean_delta key order (same set)."""
    genes: list[str] = obj["k562"]["genes"]
    genes[0], genes[1] = genes[1], genes[0]
    return obj


def _drop_genes_key(obj: dict[str, Any]) -> dict[str, Any]:
    del obj["k562"]["genes"]
    return obj


def _ragged_expression(obj: dict[str, Any]) -> dict[str, Any]:
    """The first k562 cell has one value fewer than there are genes."""
    obj["k562"]["cells"][0]["expression"].pop()
    return obj


def _duplicate_symbol(obj: dict[str, Any]) -> dict[str, Any]:
    """Gene two becomes a lowercase copy of gene one: distinct as written, equal once uppercased."""
    genes: list[str] = obj["k562"]["genes"]
    genes[1] = genes[0].lower()
    return obj


def _negative_value(obj: dict[str, Any]) -> dict[str, Any]:
    obj["k562"]["cells"][0]["expression"][0] = -1.0
    return obj


def _drop_cell_id(obj: dict[str, Any]) -> dict[str, Any]:
    del obj["k562"]["cells"][0]["cell_id"]
    return obj


def _swap_first_two_keys(obj: dict[str, float]) -> dict[str, float]:
    """mean_delta key order now disagrees with the controls genes (same set)."""
    items = list(obj.items())
    items[0], items[1] = items[1], items[0]
    return dict(items)


def _drop_input_dim(obj: dict[str, Any]) -> dict[str, Any]:
    del obj["input_dim"]
    return obj


def _nonnumeric_delta(obj: dict[str, Any]) -> dict[str, Any]:
    obj[next(iter(obj))] = "not-a-number"
    return obj


def _kg_as_list(obj: dict[str, str]) -> list[tuple[str, str]]:
    return list(obj.items())


def _write(path: Path, text: str) -> None:
    path.write_text(text)


_CONTROLS = "controls_sample.json"
_KG = "kg_sentences.json"
_K562 = "decoders/k562"

_CORRUPTIONS: Mapping[str, Callable[[Path], None]] = {
    "missing_controls": lambda r: (r / _CONTROLS).unlink(),
    "missing_kg": lambda r: (r / _KG).unlink(),
    "malformed_controls_json": lambda r: _write(r / _CONTROLS, '{"k562": '),
    "malformed_kg_json": lambda r: _write(r / _KG, "not json"),
    "kg_not_a_mapping": lambda r: _edit_json(r / _KG, _kg_as_list),
    "controls_missing_cells_key": lambda r: _edit_json(r / _CONTROLS, _drop_cells_key),
    "controls_gene_order_mismatch": lambda r: _edit_json(r / _CONTROLS, _swap_first_two_genes),
    "controls_missing_genes_key": lambda r: _edit_json(r / _CONTROLS, _drop_genes_key),
    "controls_ragged_expression": lambda r: _edit_json(r / _CONTROLS, _ragged_expression),
    "controls_duplicate_symbol": lambda r: _edit_json(r / _CONTROLS, _duplicate_symbol),
    "controls_negative_value": lambda r: _edit_json(r / _CONTROLS, _negative_value),
    "controls_missing_cell_id": lambda r: _edit_json(r / _CONTROLS, _drop_cell_id),
    "mean_delta_gene_order_mismatch": lambda r: _edit_json(
        r / _K562 / "mean_delta_global.json", _swap_first_two_keys
    ),
    "mean_delta_nonnumeric": lambda r: _edit_json(
        r / _K562 / "mean_delta_global.json", _nonnumeric_delta
    ),
    "missing_mean_delta": lambda r: (r / _K562 / "mean_delta_global.json").unlink(),
    "config_missing_input_dim": lambda r: _edit_json(r / _K562 / "config.json", _drop_input_dim),
    "missing_weights": lambda r: (r / _K562 / "model.safetensors").unlink(),
    "garbage_weights": lambda r: _write(r / _K562 / "model.safetensors", "not safetensors"),
}

CORRUPTION_KINDS: tuple[str, ...] = tuple(_CORRUPTIONS)


def corrupt_mini_repo(tmp_path: Path, kind: str) -> Path:
    """Copy the pristine mini repo under ``tmp_path``, damage it as ``kind`` says, return it.

    Raises ``ValueError`` for an unknown kind, and ``RuntimeError`` if a known kind
    changed nothing, so a test can never pass against an uncorrupted repo by accident.
    """
    try:
        corrupt = _CORRUPTIONS[kind]
    except KeyError:
        message = f"unknown corruption kind {kind!r}; known kinds: {', '.join(CORRUPTION_KINDS)}"
        raise ValueError(message) from None
    root = tmp_path / f"corrupt_{kind}"
    shutil.copytree(MINI_REPO_DIR, root)
    before = tree_digest(root)
    corrupt(root)
    if tree_digest(root) == before:
        message = f"corruption kind {kind!r} left the repo unchanged"
        raise RuntimeError(message)
    return root


if __name__ == "__main__":
    shutil.rmtree(MINI_REPO_DIR, ignore_errors=True)
    build_mini_repo(MINI_REPO_DIR)
