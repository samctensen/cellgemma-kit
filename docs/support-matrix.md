# Support matrix

What this library has and has not been shown to do. "Established" means a test in this repository
establishes it and says how. "Open" means no test can, and names what would settle it. The next GPU
run (the plan's Task 19) is the one that closes the open items marked **GPU**; nothing in this
file has been filled in by that run yet.

Pinned model revision: `google/cellgemma-e4b` at `6212145e0131d3744171739ea5232afc6aaa7c76`.
Tests ran on arm64 only.

## Established

| Claim | How | Needs |
|---|---|---|
| Prompts match Google's model-card code byte for byte | 3 captured prompts, produced by running the card's code (`k562` MYC knockdown; `tahoe` Panobinostat on two cells) | network tier |
| The `Source:` sentence matches the one shipped in the model repo | all 100 `k562` and 100 `tahoe` bundled cells | network tier |
| NumPy decoder matches the card's PyTorch decoder | 1e-5 absolute, real `k562` weights, three fixed synthetic inputs (0, 10 and 200 ranked genes); no real model output was decoded | offline |
| Output parsing, decoding, validation, error paths | offline suite on a synthetic mini repo | offline |
| AnnData adapter | the real `anndata` (0.13.4), dense and sparse input, `.h5ad` round trip | offline |
| `import cellgemma_kit` pulls in no torch, transformers, httpx2 or anndata | subprocess check | offline |
| The real tokenizer satisfies the local runner's start-up check | `tests/test_transformers_tokenizer_network.py` runs the production `_prove_tokenizer` against the pinned tokenizer | network tier **and** the `[torch]` extra; it skips visibly where `transformers` is absent |

## Not established, by runner

### Served path (`OpenAICompatRunner`): never run against a real server

Its tests use a mock transport. Open, all **GPU**:

- A real vLLM, SGLang or llama.cpp build exposes `/tokenize`, returns the token list the
  start-up check expects, and adds nothing to the prompt on `/v1/completions` (no extra BOS, no
  template). This is the item that could force a redesign.
- The start-up check's five checks pass on the real checkpoint (the served model id is listed; one
  BOS at position 0; `<turn|>` a single token; the canary `+TP53 -MYC` exactly four tokens; matching
  prompt length on the generation path).
- A server's own sampling defaults do not override the explicit `top_k` and `top_p` the runner
  sends, and the knobs are honoured when sent.

### Local path (`TransformersRunner`): never run against real weights

Its offline tests use a stand-in for `torch` and `transformers` that the runner's author wrote,
so a behaviour marked **open** below is a belief encoded in that stand-in, not an observation.

On 2026-12-02 the tokenizer half was closed against the real thing: `transformers` 5.25.1,
`torch` 2.15.0, the pinned revision's own tokenizer, on arm64. Those items are marked **closed**
and are now held by `tests/test_transformers_tokenizer_network.py` rather than by this note —
the mutations `CANARY_TOKENS 4 -> 5` and `padding_side left -> right` each fail it. No weights
were loaded, so everything that needs them is still open.

1. `from_pretrained` accepts `dtype=`, `revision=` and `device_map=` on both Auto classes (older
   `transformers` releases spelled the first `torch_dtype=`). **closed**. Verified: `revision=` is
   an explicit parameter; `dtype=`, `device_map=` and `torch_dtype=` are accepted through
   `**kwargs` on `AutoModelForCausalLM.from_pretrained`.
2. The real tokenizer call returns what the runner reads from it (`BatchEncoding`, `.to(device)`,
   `["input_ids"]`, and a plain `str` giving a list of ids). **closed, except the device move**.
   Verified: a real call returns a `BatchEncoding` carrying `input_ids` and `attention_mask`, a
   plain `str` gives `list[int]`, and `.to` exists. That `.to(device)` moves tensors to a real
   accelerator is still unobserved.
3. `model.generate` accepts exactly the keyword arguments passed; a list `eos_token_id` stops on
   either id; finished rows are padded with the pad id. **open — needs weights**.
4. Whether real `transformers` and vLLM honour the explicit `top_k=64`, `top_p=0.95`. The values
   themselves are the checkpoint's published ones and are sent on both paths; that the two paths
   then sample alike is unestablished. **open — needs weights**.
5. How `convert_tokens_to_ids` behaves for an unknown token, per tokenizer class. **closed**.
   Verified: an unknown token returns the unk id (3), which the runner handles.
6. Setting `tokenizer.padding_side = "left"` after loading is honoured. **closed**. Verified: the
   assignment is honoured and left padding is actually applied.
7. `set_seed`'s signature and its process-wide effect; `torch.inference_mode` as a context
   manager; real tensor `.tolist()` and `.shape` behaviour. **open — needs weights**.
8. bfloat16, memory and Apple-silicon (MPS) behaviour: no special-casing exists. **open — needs
   weights**.
9. With `device_map="auto"` and `accelerate` missing, real `transformers` raises an `ImportError`
   the kit turns into `MissingExtraError`. The conversion is tested; what real `transformers`
   raises is a belief. **open — needs an environment without `accelerate`**, not weights.
10. The pinned checkpoint's tokenizer really yields four canary tokens and a single BOS. The
    measurements exist at the pinned revision; that they still hold when the runner loads is
    what its start-up check will show on the first real run. **closed**. Verified at load time,
   which is what the start-up check does: the canary is exactly 4 tokens (`['+', 'TP53', '▁-',
   'MYC']`), BOS is single and first, `<turn|>` is one token; eos=1, turn=106, pad=0.
11. Splatting a real `BatchEncoding` into `generate` yields only keyword arguments `generate`
    accepts. A tokenizer that also emitted `token_type_ids` would break it. **closed**. Verified: a
   real batch carries exactly `input_ids` and `attention_mask` — no `token_type_ids`.


## Measured by hand, not by a test

True when measured; nothing in this repository would notice if they stopped being true.

- **Cold-start network run.** The 7-test network tier passed with `HF_HOME` and
  `CELLGEMMA_KIT_CACHE` both empty: 93 MB fetched to the hub cache, 68 MB of kit cache built.
  arm64 only; x86 unverified. (A run from a warm cache proves nothing about fetching.)
- **Gene tokens are not special.** 0 of 20,096 gene-extended tokens are flagged special in the
  tokenizer, so `skip_special_tokens` does not delete them. This disproved an earlier worry.

## Not established, whichever runner

- **Normalisation scale.** `k562` and `tahoe` were each normalised to a fixed, dataset-specific
  library size (measured from their bundled controls). For the other eleven decoders it is not
  discoverable from any published asset, and those are the decoders that need a user-supplied
  baseline. `profile_from_anndata(counts=True)` refuses them without `target_sum=`. The measured
  size comes from the first bundled control; a network-tier test checks that all 100 cells of each
  dataset still share one size and that it is the one the error message quotes.
- **The gene list of the other eleven decoders.** The kit takes each decoder's gene list to be
  the key order of its `mean_delta_global.json`, uppercased. That rule was cross-checked against
  an independent record (the bundled controls' own gene list) for `k562` and `tahoe` only, where
  set and order agreed exactly. For the other eleven the check cannot run, and seven of them have
  non-uppercase keys the kit folds. If the order or the folding is wrong for one of them, every
  prompt for it lists the wrong symbols against the right values, with no error raised.
  Network-tier tests confirm all thirteen decoders load, not that their gene order is right.
- **Only `uM` concentrations** have been shown in the training prompts; other units are refused.
- **Sampled output is not reproducible across runners.** Greedy decoding
  (`GenerationConfig(do_sample=False)`) is the only setting where two runs should agree, and
  even that has not been compared across paths.
- **Other architectures.** Golden files were captured on arm64. An x86 run of the full suite has
  not happened.
- **Scientific accuracy.** Nothing here measures how close predictions are to real experiments.
  The model card reports margins over the mean-shift baseline that vary from large to inside the
  error bars depending on the benchmark; that is why `Prediction.baseline` is always exposed.

## Known warning from a dependency

With pandas 3.1.2 and anndata 0.13.4, anndata emits `Pandas4Warning: The 'future.infer_string'
option is deprecated` whenever it is handed a pandas DataFrame, and again when writing `.h5ad`.
`predictions_to_anndata` builds its result without passing frames, so constructing it is silent
(tested with warnings as errors). The warning can still appear when you pass your own
`DataFrame`s to `AnnData`, or call `write_h5ad` on the result. It is anndata's to fix; this
library does not suppress it.

## What the next GPU run fills in

| Field | Value |
|---|---|
| Date | |
| Hardware / driver | |
| `transformers` / `torch` versions | |
| Server and version (vLLM / SGLang / llama.cpp) | |
| Local runner start-up check passes | |
| Served runner start-up check passes | |
| Greedy output, local vs served: identical? | |
| Items closed (numbers from the lists above) | |
| Items disproved | |
