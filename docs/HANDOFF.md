# cellgemma-kit — handoff

**State:** branch `feat/kit-v1`, open as
[samctensen/cellgemma-kit#1](https://github.com/samctensen/cellgemma-kit/pull/1). Not merged,
not published to PyPI. 879 offline tests + 22 network tests; `ruff check .` clean under
`select = ["ALL"]`; `pyright` clean under strict. ~4,050 lines of source, ~7,660 of tests.

---

## 1. What it is

A Python toolkit for running Google's CellGemma (`google/cellgemma-e4b`) and getting numbers back
out of it that you can account for.

CellGemma is two models in a row. A Gemma-4 language model reads a prompt built from a control
cell's 1000 most-expressed genes, a perturbation, and the dataset's mean response, and answers
with a ranked list written as `+GENE` / `-GENE`. A small per-dataset MLP then turns that ranking
into expression values on top of the dataset's mean-shift baseline. There are 13 such decoders,
one per training dataset.

The library owns prompt construction, asset and decoder management, output parsing, a NumPy port
of stage 2 (so a remote prediction needs no torch), two runners, a pipeline, and an AnnData
adapter.

## 2. The thesis, and why the code looks like this

**A wrong prompt or a wrong decoder produces a confident, wrong answer with no error.** The gene
list is right, the numbers are plausible, nothing raises. That is the failure this library exists
to prevent, and it explains nearly every design choice that would otherwise look paranoid:

- `DecoderContext` binds a gene list, a decoder and a mean-shift vector together, and refuses to
  pair pieces from different datasets — checked by *provenance*, not by shape, because `hepg2`,
  `jurkat`, `k562` and `rpe1` all carry exactly 18,238 genes and length cannot tell them apart.
- `Prompt` is a frozen dataclass produced by `build_prompt`, which validates perturbation text
  against reserved prompt markers before assembly.
- `decode` builds its own `Provenance` and takes no `provenance` argument, so a caller cannot
  misreport a field the function already knows.
- `parse_response` takes a required `finish_reason`, with no default: a truncated ranking is not
  a shorter answer, it is a wrong one, because the list's *length* is a decoder input.
- `counts=True` in the AnnData adapter **refuses** the eleven decoders whose library size cannot
  be measured, rather than guessing scanpy's conventional `1e4`. The two measurable ones are
  12,142 (k562) and 1,543 (tahoe), so that default would be wrong for both.
- Every relaxation is explicit and recorded on the result: `RawPerturbation` sets
  `Prompt.validated = False`, which flows to `Provenance.prompt_validated`.

## 3. Map of the code

| Module | Lines | What it owns |
|---|---|---|
| `prompt.py` | 262 | Prompt assembly and chat wrapper |
| `perturbations.py` | 243 | The seven perturbation types and their rendering |
| `parse.py` | 214 | `+GENE`/`-GENE` parsing, `RankedResponse`, `ParseReport` |
| `decoder.py` | 359 | NumPy stage 2, `featurize`, `decode` |
| `context.py` | 213 | `DecoderContext` — the binding of genes, decoder and mean-delta |
| `registry.py` | 155 | The 13 decoders, their modalities and labels |
| `assets/` | 623 | Hub/local sources, caching, controls and knowledge-graph stores |
| `profile.py` | 207 | `CellProfile` and its validation |
| `pipeline.py` | 172 | `CellGemma`, validate-all-before-generate, `predict_many` |
| `runners/http.py` | 371 | `OpenAICompatRunner` — vLLM/SGLang/llama.cpp |
| `runners/transformers.py` | 259 | `TransformersRunner` — the local reference path |
| `anndata.py` | 298 | Pseudobulk in, `AnnData` out |
| `errors.py` | 207 | The error hierarchy; messages explain *why*, not just *what* |

Public surface is 28 re-exported names. Runners and the AnnData adapter are **not** re-exported —
`import cellgemma_kit` must not pull in torch, transformers, httpx2 or anndata, and a subprocess
test enforces that.

## 4. What is proven, and how

Everything here is checked against Google's own artifacts, not against our expectations.

| Claim | Evidence |
|---|---|
| Prompts match the model card's code byte for byte | 3 captured prompts from running the card's own code |
| The `Source:` sentence matches the one Google ships | all 200 bundled control cells |
| NumPy decoder matches the card's PyTorch decoder | 1e-5, real `k562` weights, 3 fixed inputs |
| Parsing matches the card's parser | independent reimplementation + `hypothesis` over token soup |
| All 13 decoders load from the real repo | network tier, verified from a cold cache |
| The real tokenizer satisfies the start-up check | `_prove_tokenizer` run against the pinned tokenizer |
| AnnData adapter | the real `anndata` 0.13.4, dense/sparse/h5ad |

## 5. What is NOT proven

`docs/support-matrix.md` is the authority and separates *a test establishes this* from *measured
on live GPU* from *nobody has checked*. The short version:

- **SGLang and llama.cpp** are untested (vLLM `0.34.0` is verified on L40S).
- **Bit-identical greedy parity across runners does NOT hold in bf16** (measured on L40S: vLLM and
  `TransformersRunner` match for the opening 30–209 chars then diverge on bf16 numerics; same for
  `TransformersRunner` `batch_size=1` vs `batch_size=2`).
- **Eleven of thirteen decoders rely on an extrapolated gene list.** Live L40S runs confirmed all 13
  decoders generate with valid HGNC vocabularies (0 unknowns on `norman`/`parse`/`vcc`, 1 on
  `emeraldbay`), but the exact *order* of `mean_delta_global.json` can only be cross-checked against
  an independent file for `k562` and `tahoe`.
- **x86 CI is not set up.** The live GPU runs executed on x86_64 Linux, but the offline/network
  pytest suites have only run on arm64 so far. There is no `.github/` yet.
- **No claim is made about biological accuracy.** It is explicitly a non-goal; `Prediction.baseline`
  is exposed so a caller can see how much of an answer is just the dataset average.

## 6. The first real run — 2026-12-02

The local path ran against real weights for the first time on an M4 Pro (24 GB), transformers
5.25.1, torch 2.15.0, bf16 on MPS.

```
loaded in 8s        devices={'mps:0'}  dtypes={'torch.bfloat16'}
generated in 133s   777 tokens, 769 gene calls, truncated=False
kept_fraction=0.990  unknown=0
decoder_n_up=376  decoder_n_down=401  len(up)=372
MYC lfc = -0.4361
```

Four things that run established:

1. **bf16 on MPS works**, with no special-casing, which the design had declined to promise.
2. **`unknown=0` across 769 calls.** Every gene the model emitted was in the decoder's list.
   A wrong prompt would have produced plausible genes from the wrong vocabulary.
3. **`decoder_n_up=376` against `len(up)=372`.** The model repeated itself four times in the up
   list and four in the down list. The `len(up) != n_up` hazard that drove `decoder_features()`,
   the mandatory parity test and three fix rounds is **real and present in the first generation**.
4. **The truncation guard fired correctly on real output.** At a smaller token budget the model
   was cut off and `decode` refused, with `strict=False` set — because a cut-off list does not
   lose its tail, it corrupts every value.

**A defect in our own defaults, found by that run:** `device_map="auto"` on a 24 GB Mac silently
disk-offloads part of the model (`devices={'mps:0', 'meta'}`) and then produces **zero tokens in
five minutes**. `device_map="mps"` fits and runs. **Fixed:** `TransformersRunner` now emits a
`CellGemmaKitWarning` when disk/meta offload is detected, and `README.md` instructs Mac users to
pass `device_map="mps"`.

## 7. Open work, in priority order

1. **x86 CI.** Add a `.github/workflows/` job running offline + network pytest tiers, `ruff`, and
   `pyright` on x86_64 Linux (closes the arm64-only pytest gap for free; no GPU needed).
2. **Optional heavy concurrency stress run** (`scripts/gpu_stress_modal.py --requests 64 --concurrencies 16,32 --skip-parity`)
   or SGLang check if you want a second serving backend besides vLLM `0.34.0`.
3. **Publish decisions**: the package is not on PyPI and the LICENSE's copyright appendix is an
   unfilled placeholder.

*(Completed on 2026-12-02: disk/meta offload warning in `TransformersRunner`, exception/prompt slop
cleanup, local real-socket stress harness `scripts/local_stress.py`, and Modal L40S GPU stress,
all-13-decoder sanity, greedy parity, and `batch_size=2` left-padding verification via
`scripts/gpu_stress.py` + `scripts/gpu_stress_modal.py` — full numbers in `docs/support-matrix.md`.)*

## 8. How to work on it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[all]'
.venv/bin/python -m pytest          # offline tier, 904 tests, no network
.venv/bin/python -m pytest -m network   # 22 tests, hits the HF Hub
.venv/bin/python -m ruff check .
.venv/bin/pyright
```

A complete run is **both** tiers. The default excludes `network`, which means a broken network
test is invisible to it — that is how the tier stayed dormant for most of the build.

Note that torch and transformers are deliberately **absent** from the dev environment, so
`TransformersRunner`'s offline tests run against a hand-written stand-in. Install the `[torch]`
extra in a separate venv to run the real-tokenizer tests; they skip, visibly, otherwise.

### The standard

**A guard is tested when you have deleted it and watched a named test fail.** A green suite is not
evidence. `docs/testing-notes.md` records the eight distinct ways a test in this repository passed
while proving nothing — every one of them found by mutation, none by reading. Read it before adding
tests. The short form: mutate with an anchored string asserted to match exactly once, never bare
`sed -i`, run pytest without `-x`, and report a mutant count as a count over a chosen set rather
than as a mutation score.

## 9. Decisions worth a second opinion

These were judgement calls. Each is recorded with what it costs if wrong, but they are the places
a fresh reader should push back:

- The gene list comes from `mean_delta_global.json` key order, verified on 2 of 13 decoders (§5).
- `counts=True` refuses 11 decoders rather than guessing a normalisation target.
- `temperature=0.7` follows the card's example rather than `generation_config.json`'s `1.0`;
  `top_k` and `top_p` follow the file.
- The kit follows the model card, not the preprint, where they differ.
- Duplicate `+GENE` tokens keep the first occurrence; the card's loop would let the last win. The
  decoder *features* are identical either way — only the residual at one gene differs, and only
  when the model contradicts itself.
- Stable tie-breaking was considered and **withdrawn on measurement**: it changed the `Source:`
  line of 200/200 real cells.

## 10. Where the detail lives

| File | What |
|---|---|
| `docs/superpowers/specs/2026-12-01-cellgemma-kit-design.md` | The design, amended throughout as measurements corrected it |
| `docs/superpowers/plans/2026-12-01-cellgemma-kit.md` | The 20-task plan it was built from |
| `docs/support-matrix.md` | What is established, measured by hand, or unchecked |
| `docs/testing-notes.md` | The eight ways a test here passed while proving nothing |
| `docs/verification-2026-12-01.md` | Task 0's measurements against the real checkpoint |
| `README.md` | User-facing; its Status section leads with what has never been run |

The design document's amendment notes are the most useful thing for a new reader — each says what
was believed, what was measured, and what changed.
