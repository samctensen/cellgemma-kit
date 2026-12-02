# cellgemma-kit

A Python toolkit for running Google's CellGemma and getting numbers you can trust back out of it:
it builds the exact prompt the model was trained on, checks the model's output, and decodes it into
expression values.

**Unofficial. This project is not affiliated with, endorsed by, or sponsored by Google.**
"CellGemma" is the name of Google's model (`google/cellgemma-e4b`); this library is an independent
wrapper around it.

**Research use only.** Nothing here is a diagnostic, a clinical tool, or a substitute for an
experiment. Predictions are model output: the library exposes the mean-shift `baseline` next to
every prediction so you can always see how much of an answer is just the dataset average, and it
invents no confidence score.

## Status: read this before you rely on anything

The pieces that do not need a model are tested: prompt construction (byte-for-byte against
Google's own model-card code on three prompts, and the `Source:` sentence against the one shipped
in the model repository for all 200 bundled control cells), the NumPy decoder (against the card's
PyTorch decoder, to 1e-5, on the real `k562` weights and three fixed synthetic inputs), output
parsing, and the AnnData adapter (against the real `anndata`).

**What has and has not been run against a live model:**

- The **served (`OpenAICompatRunner`) path is verified against live `vllm 0.34.0`** on an NVIDIA L40S (2026-12-02, `Gemma4ForCausalLM`, bf16, 16k context): all 5 preflight checks passed (`100.6 ms`), `predict_many` reached `673 tok/s` at `max_concurrency=16` with exact slot alignment across mixed failures, the live truncation guard fired, and all 13 decoders generated cleanly. SGLang and llama.cpp have not been tested yet.
- The **local (`TransformersRunner`) path is verified on both Apple Silicon (M4 Pro 24 GB, MPS) and CUDA (L40S 46 GB)**, including `batch_size=2` left-padding. On CUDA bf16, vLLM and `TransformersRunner` agree on the opening greedy prefix (30–209 chars) before diverging on bf16 kernel numerics; they are **not** bit-identical.
- **Note on real-world truncation:** On live `cellgemma-e4b`, roughly half of sampled calls at `max_new_tokens=8192` hit the token limit (broad perturbagens like Panobinostat or repetition loops). For batch workloads, use `predict_many(..., on_error="return")` and handle `TruncatedOutputError`.
- Offline/network pytest suites have only run on arm64 so far (no x86 CI yet).

Full measurements and remaining open items are in [`docs/support-matrix.md`](docs/support-matrix.md).

## How it works

CellGemma is two models in a row. A language model reads a prompt built from a control cell
(its 1000 most-expressed genes), the perturbation, and the dataset's mean response, and answers
with a ranked list of genes written as `+GENE` / `-GENE` tokens. A small MLP, one per dataset,
then turns that ranking into expression values on top of the dataset's mean-shift baseline. The
two stages share one gene list and one dataset, which is why this library keeps them in a single
`DecoderContext` and refuses to mix pieces from different decoders.

## Install

Python 3.11 or newer.

**cellgemma-kit is not published on PyPI yet.** Install it from a source checkout:

```bash
git clone <this repository> && cd cellgemma-kit
pip install -e .            # the base row below
pip install -e '.[http]'    # or any extra from the table
```

| Extra | Adds | You need it for |
|---|---|---|
| (none) | numpy, huggingface_hub, safetensors, filelock | prompts, parsing, decoding, bundled controls |
| `[http]` | httpx2 | the served runner (`OpenAICompatRunner`) |
| `[torch]` | torch, transformers, accelerate | the local runner (`TransformersRunner`) |
| `[anndata]` | anndata | `cellgemma_kit.anndata` |
| `[all]` | all of the above | everything |

`import cellgemma_kit` never imports torch, transformers, httpx2 or anndata; the module that needs
one raises an error naming the extra if it is missing.

The model repository's small files (decoder weights, gene lists, bundled controls, gene
descriptions) are downloaded from the Hugging Face Hub on first use and cached, pinned to one
revision. The model weights themselves are only fetched by the local runner.

## Quickstart: a remote GPU

Serve `google/cellgemma-e4b` behind an OpenAI-compatible completions server that also exposes a
`/tokenize` endpoint, then point the kit at it. The runner talks to `/v1/completions` and never to
the chat endpoint, because the kit builds the whole prompt wrapper itself.

```python
from cellgemma_kit import CellGemma, GeneKnockdown
from cellgemma_kit.runners.http import OpenAICompatRunner

runner = OpenAICompatRunner("http://gpu-box:8000/v1", model="google/cellgemma-e4b")
cg = CellGemma(runner)

prediction = cg.predict(GeneKnockdown("MYC"), decoder="k562")
print(prediction.top(10))  # (gene, predicted log-fold change) pairs
```

Constructing the runner runs a start-up check against the server (five checks: the served model id is
listed, a single BOS token at the start, the turn-end token being one token, a canary that
tokenises to four tokens, and no hidden template on the generation path) and raises `RunnerPreflightError` if any of it fails. That check
is verified against live `vllm 0.34.0` (see [`docs/support-matrix.md`](docs/support-matrix.md)).
`preflight=False` skips it and marks every prediction's provenance `prompt_validated=False`.

## Quickstart: local

```python
from cellgemma_kit import CellGemma, GenerationConfig, GeneKnockdown
from cellgemma_kit.runners.transformers import TransformersRunner

runner = TransformersRunner()  # downloads the model weights; bfloat16, device_map="auto"
# On Apple Silicon Macs, pass device_map="mps" explicitly — "auto" can silently disk-offload
# part of the 15.5 GB weights and stall generation.
cg = CellGemma(runner)

prediction = cg.predict(
    GeneKnockdown("MYC"),
    decoder="k562",
    generation=GenerationConfig(do_sample=False),  # greedy decoding instead of sampling
)
print(prediction.top(10))
```

Construction runs the start-up check against the tokenizer before loading any weights, so a
vocabulary mismatch fails early rather than producing quiet wrong answers, and warns if
`device_map` offloads parameters to disk/meta.

## Using your own data (AnnData)

Only `k562` and `tahoe` ship bundled control cells. Every other decoder needs a baseline you
supply, and `profile_from_anndata` builds one by pseudobulking a population of cells. For those
eleven the gene list itself (the key order of `mean_delta_global.json`, with non-uppercase keys
folded) is checked against an independent record only for `k562` and `tahoe`; for the rest it is
an extrapolation (see `docs/support-matrix.md`).

```python
from cellgemma_kit import CellGemma, GeneKnockdown, load_context
from cellgemma_kit.anndata import predictions_to_anndata, profile_from_anndata

ctx = load_context("k562")
baseline = profile_from_anndata(
    adata,
    ctx,
    mask=adata.obs["cell_type"] == "K562",  # which cells to pseudobulk
    layer="counts",
    gene_symbols="gene_name",  # var column holding symbols; omit to use var_names
    counts=True,  # required: True means raw counts, and the kit normalises
)
cg = CellGemma(runner)  # a runner from either quickstart
prediction = cg.predict(GeneKnockdown("MYC"), decoder="k562", cell=baseline)
result = predictions_to_anndata([prediction])  # layers: lfc, baseline, control
```

**The normalisation is the part to get right.** CellGemma was trained on log1p of
library-size-normalised values, and each dataset was normalised to its own fixed library size
(measured: about 12,142 for `k562` and 1,543 for `tahoe`; not 10,000). A wrong scale does not
change the prompt, so the output looks fine and the decoded values are wrong.

- With `counts=True` the kit normalises to the decoder's measured size, which it can only do for
  decoders that ship controls (`k562`, `tahoe`). For any other decoder it raises
  `ProfileError` instead of guessing; pass `target_sum=` if you know the number.
- With `counts=False` you assert the data is already normalised and logged; the kit takes the mean
  of the selected cells and range-checks it. It cannot check the scale beyond that.
- The library size is summed over every variable in your `AnnData`, as in `scanpy`'s
  `normalize_total`, then restricted to the decoder's genes.

A profile built from your data always warns, because the kit cannot verify what you pass.

## Testing and CI

The default `pytest` run excludes tests marked `network`, which means a broken network test is
invisible to it. A complete run is both:

```bash
pytest -m 'not network'
pytest -m network
```

and it should run on **x86 as well as arm64**: the golden files were captured on one architecture
and nothing has checked the other. There is no CI configuration in this repository yet; this is the
requirement for one. Tests marked `gpu` need a GPU and the `[torch]` extra, and none exists yet.

## License and attribution

`cellgemma-kit` is licensed under the Apache License 2.0 (see `LICENSE`).

CellGemma, the model repository `google/cellgemma-e4b` and its model card are Google's. This
library implements the prompt template and decoder described in that card, and its test fixtures
include an unmodified copy of the `k562` decoder files and outputs produced by running the card's
reference code (see `tests/fixtures/golden/ATTRIBUTION.md`), used under the Apache License 2.0.
The terms that govern the model weights you download are the ones published with the model; read
them there.
