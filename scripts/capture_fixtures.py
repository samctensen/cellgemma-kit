"""Capture golden fixtures and verify model-card facts for cellgemma-kit (Task 0).

Throwaway tooling: needs torch + huggingface_hub, which are NOT project dependencies.
Run:  scratch/venv/bin/python -I scripts/capture_fixtures.py

Everything between the BEGIN/END VERBATIM markers is copied unmodified from the
google/cellgemma-e4b model card README (revision pinned below), so the goldens come
from Google's code, not a reimplementation. The LM itself is never loaded.
"""
import functools
import os
import sys

REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(ROOT, "tests", "fixtures", "golden")

# ----- BEGIN VERBATIM (model card, section 1: imports) -----
import json
from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn


MODEL_ID = "google/cellgemma-e4b"


# ----- END VERBATIM -----

import huggingface_hub as _hf

# Pin every download to REVISION; the verbatim code below calls hf_hub_download(MODEL_ID, f).
hf_hub_download = functools.partial(_hf.hf_hub_download, revision=REVISION)

# ----- BEGIN VERBATIM (model card, section 1: loaders and ExpressionDecoder) -----
def load_hf_json(filename: str):
    """Download a JSON file from the CellGemma Hub repo."""
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    # NOTE: the model card indents the next line (the docstring opener) with 3 spaces, which is an
    # IndentationError against the 4-space body. Whitespace on that one line is the ONLY edit to the card code.
    """MLP decoder that predicts the expression change relative to baseline.
    The raw output goes through an ELU-like activation scaled by the control
    expression. This keeps negative deltas above baseline, so the predicted
    expression (baseline + delta) is never negative.
    Args:
        input_dim: Size of the input feature vector.
        hidden_dims: Hidden layer widths.
        max_exp_arg: Clamp on the exponent to avoid overflow.
    """
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str):
    """Load the named ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas

# ----- END VERBATIM -----

# ----- BEGIN VERBATIM (model card, section 2: prompt building and reconstruction) -----
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

controls_all = load_hf_json("controls_sample.json")

def load_control_cell(dataset: str, cell_idx: int, mean_deltas: dict):
    """Returns genes, control expression and mean-shift baseline."""
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline

def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes, highest first, as a sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])

def build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )

def parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    """Splits model output into known upregulated and downregulated genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down

def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """Returns (predicted_expr, predicted_lfc) using the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + task_oh
                )
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr
# ----- END VERBATIM -----


# ===================== capture code (ours, not from the model card) =====================
import shutil

TAHOE_TEXT = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)
DATASETS = ["dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000", "norman",
            "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc"]


def verify():
    """Brief steps 2-4: controls keys, decoder configs, mean_delta_global coverage."""
    report = {"revision": REVISION}
    keys = sorted(controls_all.keys())
    report["controls_keys"] = keys
    report["controls_keys_match"] = keys == sorted(DATASETS)
    per = {}
    for name in DATASETS:
        c = controls_all.get(name)
        cfg = load_hf_json(f"decoders/{name}/config.json")
        md = load_hf_json(f"decoders/{name}/mean_delta_global.json")
        row = {"config": cfg}
        if c is not None:
            genes = c["genes"]
            cells = c["cells"]
            vals = [v for cell in cells for v in cell["expression"]]
            gset = {k.upper() for k in md}
            ug = [g.upper() for g in genes]
            row.update(
                n_genes=len(genes), n_cells=len(cells),
                expr_min=min(vals), expr_max=max(vals),
                lens_match=all(len(cell["expression"]) == len(genes) for cell in cells),
                cell_keys=sorted({k for cell in cells for k in cell}),
                top_keys=sorted(c.keys()),
                n_unique_upper=len(set(ug)),
                md_n=len(md),
                md_coverage=sum(g in gset for g in ug) / len(ug),
                md_missing=[g for g in ug if g not in gset][:20],
            )
        per[name] = row
    report["datasets"] = per
    sd = safetensors.torch.load_file(hf_hub_download(MODEL_ID, "decoders/k562/model.safetensors"))
    report["k562_state_dict"] = {k: list(v.shape) for k, v in sd.items()}
    return report


def synthetic_case(n, seed):
    """Fixed synthetic ranked list: ~60% up, ~40% down, features laid out as reconstruct() does."""
    n_up = round(n * 0.6)
    n_down = n - n_up
    rng = np.random.default_rng(seed)
    task_oh = [0.0] * 7 + [1.0]
    feats = []
    for is_up, cnt in ((1.0, n_up), (0.0, n_down)):
        for rank in range(cnt):
            feats.append([is_up, float(rank), float(n_up), float(n_down)] + task_oh)
    ctrl = rng.uniform(0.1, 5.0, size=n).astype(np.float32)
    return (np.array(feats, dtype=np.float32).reshape(n, 12), ctrl)


def capture():
    os.makedirs(GOLDEN, exist_ok=True)
    findings = {}

    # prompts
    kg = load_hf_json("kg_sentences.json")
    myc_kg = kg["MYC"].strip()
    cases = {
        "prompt_k562_myc": ("k562", f"Gene knockdown: {myc_kg}", 0),
        "prompt_tahoe_panobinostat_cell0": ("tahoe", TAHOE_TEXT, 0),
        "prompt_tahoe_panobinostat_cell1": ("tahoe", TAHOE_TEXT, 1),
    }
    for fname, (ds, text, idx) in cases.items():
        _, md = load_decoder(ds)
        genes, ctrl_expr, baseline = load_control_cell(ds, idx, md)
        prompt = build_prompt(text, genes, ctrl_expr, baseline)
        with open(os.path.join(GOLDEN, fname + ".txt"), "w", encoding="utf-8", newline="") as f:
            f.write(prompt)
        findings[fname] = len(prompt)

    # vendored decoder files
    for src, dst in (("config.json", "k562_config.json"), ("model.safetensors", "k562_model.safetensors")):
        shutil.copyfile(hf_hub_download(MODEL_ID, f"decoders/k562/{src}"), os.path.join(GOLDEN, dst))

    # decoder parity, using the vendored copies
    decoder, _ = load_decoder("k562")
    for case, n, seed in (("n10", 10, 10), ("n200", 200, 200), ("n0", 0, 0)):
        feats, ctrl = synthetic_case(n, seed)
        try:
            with torch.no_grad():
                out = decoder(torch.tensor(feats), torch.tensor(ctrl)).cpu().numpy().flatten()
            findings[f"decoder_{case}"] = f"ok, out shape {out.shape}"
        except Exception as e:  # recorded as a finding, arrays emitted empty
            out = np.zeros((0,), dtype=np.float32)
            findings[f"decoder_{case}"] = f"decoder raised {type(e).__name__}: {e}"
        np.save(os.path.join(GOLDEN, f"decoder_{case}_feats.npy"), feats)
        np.save(os.path.join(GOLDEN, f"decoder_{case}_ctrl.npy"), ctrl)
        np.save(os.path.join(GOLDEN, f"decoder_{case}_out.npy"), out.astype(np.float32))

    # reconstruct() cross-check on a synthetic gene list (card's own path, n=10)
    genes = [f"G{i}" for i in range(50)]
    text = " ".join(["+G%d" % i for i in range(6)] + ["-G%d" % i for i in range(10, 14)])
    base = np.linspace(0.5, 4.0, 50).astype(np.float32)
    pred, _ = reconstruct(text, genes, base, base, decoder)
    findings["reconstruct_empty_ok"] = bool(
        np.array_equal(reconstruct("", genes, base, base, decoder)[0], base))
    findings["reconstruct_nonempty_changed"] = bool(not np.array_equal(pred, base))
    return findings


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("verify", "all"):
        print(json.dumps(verify(), indent=1, default=str))
    if mode in ("capture", "all"):
        print(json.dumps(capture(), indent=1, default=str))
