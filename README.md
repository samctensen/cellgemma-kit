# cellgemma-kit

Python toolkit for Google's **CellGemma** (`google/cellgemma-e4b`). Builds the exact prompt the model was trained on, validates and parses its ranked `+GENE` / `-GENE` output, and runs a pure-NumPy port of the stage-2 expression decoder so remote clients never need PyTorch.

> Unofficial toolkit — not affiliated with or endorsed by Google. Research use only; not for clinical or diagnostic use. Every `Prediction` exposes the dataset's mean-shift `baseline` alongside predicted expression.

## How it works

CellGemma runs two stages:

1. **Stage 1 (Gemma-4 LM):** Reads a control cell's top 1,000 expressed genes, a perturbation, and the dataset's mean-shift baseline, and generates a ranked list of `+GENE` / `-GENE` calls.
2. **Stage 2 (per-dataset MLP):** Converts those gene ranks and list lengths into expression residuals added to the baseline. There are 13 dataset-specific decoders (`k562`, `tahoe`, `norman`, etc.), each bound with its gene list and mean-shift vector inside a `DecoderContext`.

## Install

Requires Python 3.11+. Not published on PyPI yet — install from source:

```bash
git clone https://github.com/samctensen/cellgemma-kit.git && cd cellgemma-kit
pip install -e .            # core: prompts, parsing, NumPy decoder, bundled controls
pip install -e '.[http]'    # + OpenAICompatRunner (vLLM / OpenAI-compatible servers)
pip install -e '.[torch]'   # + TransformersRunner (local PyTorch / CUDA / MPS)
pip install -e '.[anndata]' # + AnnData pseudobulk & export adapter
pip install -e '.[all]'     # everything
```

`import cellgemma_kit` only loads `numpy`, `huggingface_hub`, `safetensors`, and `filelock`. Small model assets (decoder weights, gene lists, bundled controls, knowledge-graph sentences) are fetched from Hugging Face on first use and cached at a pinned revision; full LLM weights are only downloaded by `TransformersRunner`.

## Quickstart: Remote GPU (vLLM)

Serve `google/cellgemma-e4b` with vLLM and point `OpenAICompatRunner` at `/v1`. The runner uses `/v1/completions` (never `/v1/chat/completions`) and runs a startup preflight (`/v1/models`, `/tokenize`, single `<bos>`, `<turn|>`, 4-token gene-vocab canary, and prompt token parity) to fail fast if the server alters the prompt.

```python
from cellgemma_kit import CellGemma, GeneKnockdown
from cellgemma_kit.runners.http import OpenAICompatRunner

runner = OpenAICompatRunner("http://gpu-box:8000/v1", model="google/cellgemma-e4b")
cg = CellGemma(runner)

prediction = cg.predict(GeneKnockdown("MYC"), decoder="k562")
print(prediction.top(10))  # (gene, predicted log-fold change)
```

For batch runs, use `cg.predict_many(requests, on_error="return")` — broad perturbations (such as Panobinostat) and sampled runs frequently hit `max_new_tokens=8192`, which raises `TruncatedOutputError` because list length is a stage-2 decoder input.

## Quickstart: Local (`transformers`)

```python
from cellgemma_kit import CellGemma, GenerationConfig, GeneKnockdown
from cellgemma_kit.runners.transformers import TransformersRunner

# On Apple Silicon Macs, pass device_map="mps" explicitly to avoid silent disk offload.
runner = TransformersRunner(device_map="auto")
cg = CellGemma(runner)

prediction = cg.predict(
    GeneKnockdown("MYC"),
    decoder="k562",
    generation=GenerationConfig(do_sample=False),
)
print(prediction.top(10))
```

## Using your own data (`AnnData`)

Only `k562` and `tahoe` ship bundled control cells. For custom populations or the other 11 decoders, pseudobulk an `AnnData` object with `profile_from_anndata`:

```python
from cellgemma_kit import CellGemma, GeneKnockdown, load_context
from cellgemma_kit.anndata import predictions_to_anndata, profile_from_anndata

ctx = load_context("k562")
baseline = profile_from_anndata(
    adata,
    ctx,
    mask=adata.obs["cell_type"] == "K562",
    layer="counts",
    gene_symbols="gene_name",  # omit to use adata.var_names
    counts=True,               # True: normalize + log1p; False: already normalized & logged
)

cg = CellGemma(runner)
prediction = cg.predict(GeneKnockdown("MYC"), decoder="k562", cell=baseline)
result = predictions_to_anndata([prediction])  # X=expression; layers: lfc, baseline, control
```

**Normalization note:** CellGemma expects `log1p` of library-size-normalized expression matching the decoder's training scale (~`12,142` for `k562`, ~`1,543` for `tahoe` — not scanpy's `10,000`). With `counts=True`, the kit uses the measured scale for `k562`/`tahoe` and requires an explicit `target_sum=` for the other 11 decoders (raising `ProfileError` rather than guessing).

## Verification & Testing

* **Verified live:** `OpenAICompatRunner` against `vllm 0.34.0` on NVIDIA L40S (preflight, continuous batching up to 673 tok/s, all 13 decoders) and `TransformersRunner` on MPS (M4 Pro) and CUDA (L40S, including `batch_size=2` left-padding). Full numbers and known caveats (e.g., bf16 greedy non-identity across engines, SGLang untested, arm64-only pytest runs) are tracked in [`docs/support-matrix.md`](docs/support-matrix.md).

```bash
pytest                          # offline unit suite
pytest -m network               # Hugging Face Hub & golden prompt/decoder checks
python scripts/local_stress.py  # local real-socket concurrency & retry benchmark
```

## License & Attribution

Apache 2.0 (see [`LICENSE`](LICENSE)). CellGemma (`google/cellgemma-e4b`) and its model card are Google's; test fixtures include unmodified `k562` decoder files and model-card reference outputs (see [`tests/fixtures/golden/ATTRIBUTION.md`](tests/fixtures/golden/ATTRIBUTION.md)). Model weight usage is governed by the terms published on the model repository.
