#!/usr/bin/env python3
"""Generate bundled gene-to-part maps (src/cellgemma_kit/data/cell_parts.json).

Deterministic port of the spike clustering pipeline (kg-spectral-k100-kmeans-k240-seed7):
reads KG sentences via KGStore, builds the symmetric gene adjacency graph, computes the
top-100 spectral embedding, clusters into 240 groups with k-means++ (seed 7), assigns each
group to the first marker-defined part it contains, and records bundled control cell 0
resting activity per part.

Usage:
    .venv/bin/python scripts/build_cell_parts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import eigsh

from cellgemma_kit import load_context
from cellgemma_kit.assets.kg import KGStore

OUT_PATH = Path(__file__).resolve().parent.parent / "src" / "cellgemma_kit" / "data" / "cell_parts.json"

# Marker-resolution order (verbatim from reference parts.py — order decides which part wins a group)
PARTS: list[tuple[str, str, str, list[str]]] = [
    (
        "ribosomes",
        "Protein builders",
        "Ribosomes: tiny machines that build every protein the cell makes.",
        ["RPS11", "RPL4", "RPL19"],
    ),
    (
        "factory",
        "Ribosome factory",
        "The spot inside the nucleus where new ribosomes are assembled.",
        ["NOP58", "BYSL", "NOP56"],
    ),
    (
        "folding",
        "Protein folding crew",
        "Helpers that fold new proteins into shape and rescue damaged ones.",
        ["HSP90AA1", "CCT5", "HSPA5"],
    ),
    (
        "power",
        "Power plants",
        "Mitochondria: they burn fuel to make the cell's energy.",
        ["NDUFS3", "MRPL17", "TOMM40", "ATP5F1A"],
    ),
    (
        "redkit",
        "Red blood cell kit",
        "Hemoglobin and the surface proteins that make a red blood cell.",
        ["GYPA", "HBG1", "ALAS2", "ANK1"],
    ),
    (
        "whitekit",
        "White blood cell traits",
        "Surface sensors and signals typical of white blood cells.",
        ["TYROBP", "CD4", "JAK1", "CYBB"],
    ),
    (
        "dna",
        "DNA spools",
        "Histones: the spools that DNA is wound around.",
        ["H4C6", "H2BC21"],
    ),
    (
        "switches",
        "Gene switches",
        "Proteins in the nucleus that turn other genes on and off.",
        ["MYC", "TP53", "EP300"],
    ),
    (
        "supply",
        "Building-block supply",
        "Pathways that make raw materials such as DNA letters and fats.",
        ["SHMT2", "SQLE", "PKM"],
    ),
    (
        "skeleton",
        "Scaffold and movement",
        "The internal frame that gives the cell its shape and lets it move.",
        ["ACTB", "CDC42", "MYL1", "CD44"],
    ),
    (
        "shredder",
        "Recycling and shredding",
        "Proteasomes and lysosomes that break down worn-out proteins.",
        ["PSMC1", "ATP6V1D", "CTSL"],
    ),
    (
        "division",
        "Division machinery",
        "The machinery that copies the cell and splits it in two.",
        ["CDK1", "CDC20"],
    ),
]

DISPLAY_ORDER: list[tuple[str, str]] = [
    ("dna", "nucleus"),
    ("factory", "nucleus"),
    ("switches", "nucleus"),
    ("ribosomes", "machinery"),
    ("folding", "machinery"),
    ("power", "machinery"),
    ("supply", "machinery"),
    ("shredder", "machinery"),
    ("skeleton", "machinery"),
    ("division", "machinery"),
    ("redkit", "identity"),
    ("whitekit", "identity"),
]

IDENTITY_IDS = {"redkit", "whitekit"}
IDENTITY_DECODERS = {"k562"}
DECODER_NAMES = ("k562", "tahoe")


def load_kg(symbols: list[str], kg: KGStore) -> sp.csr_matrix:
    index = {s: i for i, s in enumerate(symbols)}
    rows: list[int] = []
    cols: list[int] = []
    for sym in kg.symbols():
        sentence = kg.sentence(sym)
        for line in sentence.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] in index and parts[2] in index:
                rows.append(index[parts[0]])
                cols.append(index[parts[2]])
    n = len(symbols)
    adj = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)
    ).tocsr()
    adj = adj.maximum(adj.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def cluster_global(adj: sp.csr_matrix, rng: np.random.Generator, k: int = 240) -> np.ndarray:
    n = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    connected = deg > 0
    s = adj[connected][:, connected].astype(np.float64)
    d = np.asarray(s.sum(axis=1)).ravel()
    dinv = sp.diags(1.0 / np.sqrt(d))
    _, vecs = eigsh(dinv @ s @ dinv, k=100, which="LA", v0=np.ones(s.shape[0]))
    emb = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    _, lab = kmeans2(emb, k, minit="++", seed=int(rng.integers(1 << 30)))
    labels = np.full(n, k, dtype=int)
    labels[connected] = lab
    return labels


def build_decoder(name: str) -> dict[str, object]:
    ctx = load_context(name)
    symbols = list(ctx.genes.symbols)
    control = np.asarray(ctx.control(0).expression, dtype=np.float32)
    kg = KGStore.open(ctx.source)
    adj = load_kg(symbols, kg)
    rng = np.random.default_rng(7)
    clusters = cluster_global(adj, rng)

    pos = {s: i for i, s in enumerate(symbols)}
    part_of_cluster: dict[int, str] = {}
    for pid, _, _, markers in PARTS:
        for marker in markers:
            if marker in pos:
                part_of_cluster.setdefault(int(clusters[pos[marker]]), pid)

    include_identity = name in IDENTITY_DECODERS
    allowed_ids = [
        pid for pid, group in DISPLAY_ORDER if include_identity or group != "identity"
    ]

    genes_by_part: dict[str, list[str]] = {pid: [] for pid in allowed_ids}
    indices_by_part: dict[str, list[int]] = {pid: [] for pid in allowed_ids}

    for i, sym in enumerate(symbols):
        pid = part_of_cluster.get(int(clusters[i]))
        if pid is not None and pid in genes_by_part:
            genes_by_part[pid].append(sym)
            indices_by_part[pid].append(i)

    rest_by_part: dict[str, float] = {}
    print(f"\n== {name} ({len(symbols)} genes, fingerprint={ctx.genes.fingerprint[:12]}...)")
    total_assigned = 0
    for pid in allowed_ids:
        idxs = indices_by_part[pid]
        mean_rest = round(float(control[idxs].mean()), 3) if idxs else 0.0
        rest_by_part[pid] = mean_rest
        total_assigned += len(idxs)
        print(f"   {pid:12s} {len(idxs):5d} genes   rest={mean_rest:.3f}")
    print(f"   total assigned: {total_assigned} / {len(symbols)} ({total_assigned / len(symbols):.1%})")

    return {
        "gene_fingerprint": ctx.genes.fingerprint,
        "n_genes": len(symbols),
        "genes": genes_by_part,
        "rest": rest_by_part,
    }


def main() -> None:
    meta_by_id = {pid: (name, desc) for pid, name, desc, _ in PARTS}
    parts_meta = [
        {
            "id": pid,
            "name": meta_by_id[pid][0],
            "description": meta_by_id[pid][1],
            "group": group,
        }
        for pid, group in DISPLAY_ORDER
    ]
    decoders_out = {name: build_decoder(name) for name in DECODER_NAMES}
    payload = {
        "schema": 1,
        "method": "kg-spectral-k100-kmeans-k240-seed7",
        "parts": parts_meta,
        "decoders": decoders_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
