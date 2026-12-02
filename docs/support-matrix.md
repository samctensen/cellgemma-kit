# Support matrix

What this library has and has not been shown to do. "Established" means a test in this repository
establishes it and says how. "Measured on live GPU" records observations from the 2026-12-02 L40S
and M4 Pro runs (`scripts/gpu_stress.py` / `scripts/gpu_stress_modal.py`). "Open" means nothing has
checked it yet.

Pinned model revision: `google/cellgemma-e4b` at `6212145e0131d3744171739ea5232afc6aaa7c76`.
Offline/network pytest tiers ran on arm64; the GPU stress and parity runs ran on x86_64 Linux (NVIDIA L40S).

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

## Runner verification status

### Served path (`OpenAICompatRunner`): verified against live vLLM 0.34.0 on NVIDIA L40S (2026-12-02)

Unit tests use `httpx2.MockTransport`; live serving was verified on Modal (`NVIDIA L40S 46 GiB`,
driver `620.70.06`, `vllm 0.34.0`, `TRITON_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0` on CUDA 12.4):

- **vLLM serves `google/cellgemma-e4b` (`Gemma4ForCausalLM`, bf16, `max_model_len=16384`):**
  **closed**. Loads `14.63 GiB` weights with `22.77 GiB` KV cache (`866,382` tokens, **52.88×** max
  concurrency at 16k context). SGLang and llama.cpp remain **open**.
- **All five start-up preflight checks pass on the live server:** **closed** (`100.6 ms`: `/v1/models`
  lists the model, `/tokenize` with `add_special_tokens: false` yields single `<bos>` at 0, single
  `<turn|>`, 4-token canary `+TP53 -MYC`, and `/v1/completions` prompt token count matches `/tokenize`
  with no hidden chat template).
- **Concurrency & slot alignment under continuous batching:** **closed** (`scripts/gpu_stress.py`
  Gate 4: `conc=8` peaked at `452.8 tok/s`, `conc=16` peaked at `673.4 tok/s`, `aligned=True`,
  `err=0` with scattered validation errors at slots 0, mid, and end; local real-socket stress harness
  `scripts/local_stress.py` verified concurrency saturation up to 32 + HTTP 503 retries).
- **Server sampling overrides:** vLLM logged that `generation_config.json` overrides server defaults
  to `{'temperature': 1.0, 'top_k': 64, 'top_p': 0.95}`, confirming why the runner sends explicit
  sampling knobs (`temperature`, `top_k`, `top_p`) on every sampled call and `temperature=0` when
  greedy.
- **Live truncation frequency:** Roughly half of sampled calls at `max_new_tokens=8192` truncated
  (Gate 4: `9/16` at `conc=8`, `8/13` at `conc=16`), often on broad perturbagens (e.g. Panobinostat)
  or model repetition loops (300–1,600 duplicates). Production batch callers should use
  `on_error="return"` and handle `TruncatedOutputError`.

### Local path (`TransformersRunner`): verified on MPS (M4 Pro) and CUDA (NVIDIA L40S)

Its offline tests use a stand-in for `torch` and `transformers`. Live runs on 2026-12-02 verified
both Apple Silicon (`M4 Pro 24 GB`, bf16, `device_map="mps"`, `transformers 5.25.1` / `torch 2.15.0`)
and CUDA (`NVIDIA L40S 46 GiB`, bf16, `device_map="cuda"`, `transformers 5.22.2` / `torch 2.14.0`):

1. `from_pretrained` accepts `dtype=`, `revision=` and `device_map=` on both Auto classes: **closed**.
2. Real tokenizer call (`BatchEncoding`, `.to(device)`, `["input_ids"]`, plain `str`): **closed**
   (verified on both MPS and CUDA).
3. `model.generate` kwargs, list `eos_token_id`, and `batch_size > 1` left-padding on real weights:
   **closed** (controlled `batch_size=1` vs `batch_size=2` greedy test on L40S with
   `prompt_tokens=[4484, 4559]` — 75 tokens of left-padding — produced clean valid gene calls on
   both rows, `kept=0.977`, `unk=1/3`, matching the opening 120–154 chars before CUDA bf16 cuBLAS
   batch-size drift; zero pad leakage).
4. **Greedy parity (`do_sample=False`), local `TransformersRunner` vs served vLLM in bf16:**
   **disproved for bit-identity; prefix-matched then diverges on bf16 numerics.** On the same L40S
   in bf16: `k562_myc_c0` matched for `209/6034` chars (`finish=stop` on both, `calls 819 vs 675`,
   `max_lfc_diff=0.834`); `tahoe_pano_c0` (`cap=2048`) matched for `116/7416` chars (`calls 996 vs 997`);
   `tahoe_pano_c1` (`cap=2048`) matched for `30/7470` chars (`calls 1006 vs 1003`). Same engine
   `batch_size=1` vs `batch_size=2` on CUDA bf16 also diverges after `120–154` chars.
5. `convert_tokens_to_ids` for an unknown token returns unk id (3): **closed**.
6. Setting `tokenizer.padding_side = "left"` after loading is honoured: **closed**.
7. `torch.inference_mode` and tensor `.tolist()`/`.shape` behaviour: **closed** on MPS and CUDA.
   `set_seed` repeatability across runs remains **open**.
8. bfloat16, memory and accelerator throughput: **closed** on MPS (`M4 Pro 24 GB`, `device_map="mps"`,
   8s load, ~6 tok/s; `device_map="auto"` silently offloads and stalls, now warned on) and CUDA
   (`L40S 46 GiB`, `device_map="cuda"`, 22s load, `17.6 GiB` VRAM, ~16.5 tok/s vs vLLM's ~65 tok/s
   single-stream and 673 tok/s at `conc=16`).
9. With `device_map="auto"` and `accelerate` missing, real `transformers` raises `ImportError`
   mapped to `MissingExtraError`: **open — needs an environment without `accelerate`**, not weights.
10. Pinned checkpoint tokenizer yields 4 canary tokens (`['+', 'TP53', '▁-', 'MYC']`), single BOS,
    single `<turn|>` (eos=1, turn=106, pad=0): **closed**.
11. Splatting `BatchEncoding` into `generate` passes only `input_ids` and `attention_mask`: **closed**.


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
  baseline. `profile_from_anndata(counts=True)` refuses them without `target_sum=` (raising
  `ProfileError`). The measured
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
- **Sampled and bf16 greedy output are not bit-identical across runners (or batch sizes).** Even
  under `GenerationConfig(do_sample=False)`, bf16 kernel differences between vLLM (`TRITON_ATTN` +
  `torch.compile`) and `transformers` (and between `batch_size=1` and `batch_size=2` on CUDA) match
  for the opening prefix (~30–209 chars) and then diverge.
- **Other architectures.** Golden files and offline/network pytest suites were run on arm64 only.
  The live GPU runs ran on x86_64 Linux, but the pytest suite itself has no x86 CI job yet.
- **All 13 decoders live sanity check (2026-12-02, L40S, vLLM 0.34.0):** All 13 decoders generated
  in one parallel wave (`conc=13`), using bundled controls for `k562`/`tahoe` and a synthetic uniform
  log1p baseline for the other 11. `k562`, `tahoe`, `norman`, `parse`, `vcc` had `unknown=0`;
  `emeraldbay` had `1`; `hepg2` (`7`), `tisch` (`114`), `sciplex` (`134`), `rpe1` (`221`), `jurkat`
  (`225`) had moderate unknowns; smaller-panel decoders `l1000` (11,923 genes: `916` unknown,
  `kept=0.500`) and `dong` (14,985 genes: `1,486` unknown, `kept=0.434`) emitted real HGNC symbols
  outside their smaller panels on the synthetic baseline. No decoder showed a corrupted vocabulary,
  though exact gene *order* for the 11 control-less decoders still cannot be cross-checked against an
  independent upstream file.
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

## GPU verification run (2026-12-02, Modal L40S)

| Field | Value |
|---|---|
| Date | 2026-12-02 |
| Hardware / driver | NVIDIA L40S (46,068 MiB) / driver `620.70.06` (x86_64 Linux, CUDA 12.4) |
| `transformers` / `torch` versions | `5.22.2` / `2.14.0` (Modal L40S); `5.25.1` / `2.15.0` (M4 Pro MPS) |
| Server and version | `vllm 0.34.0` (`TRITON_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0`, 14.63 GiB weights, 22.77 GiB KV cache / 52.88× max concurrency at 16k ctx); SGLang / llama.cpp untested |
| Throughput (L40S) | vLLM: ~65 tok/s (`conc=1`), 452.8 tok/s (`conc=8`), 673.4 tok/s (`conc=16`, 13 active); `TransformersRunner`: ~16.5 tok/s (`batch_size=1`), 17.6 GiB VRAM |
| Local runner start-up check passes | yes (MPS + CUDA) |
| Served runner start-up check passes | yes (`100.6 ms`, all 5 checks) |
| Greedy output, local vs served: identical? | **No** (bf16 kernel divergence after 30–209 char identical prefix; `k562_myc_c0` `max_lfc_diff=0.834`, `calls 819 vs 675`) |
| Items closed | Served path vLLM serving, `/tokenize`, 5-check preflight, concurrency/slot alignment; Local path items 1–3 (incl. `batch_size=2` left-padding), 5–8 (CUDA + MPS), 10–11 |
| Items disproved | Bit-identical greedy output between vLLM and `TransformersRunner` (and `batch_size=1` vs `batch_size=2`) in bf16 |
