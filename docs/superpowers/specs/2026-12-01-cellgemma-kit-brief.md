# cellgemma-kit — design brief

**Status:** planning only. No code has been written and none is authorized yet.
**Date:** 2026-12-01
**For:** whoever picks up the architecture decision and writes the design doc.

---

## 1. What we're building and why

`cellgemma-kit` — a Python library that owns the awkward parts of running Google's
CellGemma: prompt construction, decoder management, and output parsing.

The reasoning: CellGemma is easy to *load* and miserable to *drive*. The prompt has four
positional sections, a verbatim preamble, a baseline cell encoded as a ranked gene list, a
precomputed "mean global prediction" that depends on which decoder you picked, and a
perturbation block whose format differs per perturbation type — including a case where you
must supply a knowledge-graph *sentence* rather than the gene symbol you'd naturally reach
for. Get any of it subtly wrong and the model returns a plausible, wrong gene list with no
error. Nobody has shipped the layer that makes this safe.

Sam considered two alternatives before landing here: a single-prediction web UI (Google's
own HF Space already does that) and a large-scale virtual screening runner (valuable, but
needs this library underneath it anyway). The kit was chosen as the foundation that makes
both possible.

---

## 2. The model — verified facts

Source: `https://huggingface.co/google/cellgemma-e4b` model card and repo tree, read
2026-12-01. Announcement: Google DeepMind blog, same day.

### Identity
- `google/cellgemma-e4b`, Apache 2.0, **not gated**, text-only modality.
- Built on **Gemma 4 E4B (dense)**; base model `google/gemma-4-E4B`.
- **8B total parameters with embeddings; 4.5B "effective"** (the `E` is for effective
  parameters — it uses Per-Layer Embeddings). BF16 tensors.
- 42 layers. Hybrid attention: local sliding-window (512-token window) interleaved with
  global layers; global layers use unified keys/values and proportional RoPE (p-RoPE).
- Vocabulary 282K, extended with roughly 20,000 human protein-coding gene symbols, each a
  single token.
- Context length **16K tokens**; default `max_new_tokens` 8192.

### Two-stage architecture — important
1. **CellGemma (stage 1):** decoder-only LM. Emits a *ranked list of residual
   differentially-expressed genes* as `+GENE` / `-GENE` tokens. It predicts the **residual
   from a mean-shift baseline**, not the full response.
2. **ExpressionDecoder (stage 2):** small per-dataset MLPs (BatchNorm + MLP with an
   ELU-like activation scaled by control expression). Maps the ranked gene list plus
   baseline expression to continuous expression and log-fold-change vectors.

One LM checkpoint serves everything; **decoders are per-dataset** and do not transfer
across assays with different normalization or sequencing technology. A new assay requires
training a new decoder on matched data.

### Prompt format — the thing the library exists to own
A single text prompt, four parts, in this order:

1. **Preamble** — must be used verbatim from the card's Getting Started code. Opens with
   `Examine how the single-cell sample, captured in 'Source:', responds transcriptionally
   to the perturbation`.
2. **Perturbation description** — format varies by type (below).
3. **`Source:`** — the baseline cell as its top **1,000** expressed genes: uppercase HGNC
   symbols, space-separated, highest expression first, keeping only genes with expression
   above zero.
4. **`Mean Global prediction:`** — same style of ranked gene list, computed as
   `max(0, control + mean_delta_global)` using the **chosen decoder's**
   `mean_delta_global.json`.

Then a trailing `Target: `.

**Perturbation formats:**
| Type | Format |
|---|---|
| Small molecule | `Drug name: <name>`, `Drug SMILES: <smiles>`, `Concentration: <value> <unit>` (e.g. `Concentration: 0.5 uM`) |
| Genetic | `Gene knockdown: ` + the gene's **knowledge-graph sentence** from `kg_sentences.json` — *not* the bare symbol |
| Cytokine | gene name plus its KG sentence |
| Clinical | plain-text treatment name |
| Combinatorial | each perturbation written out in full, one after another |

**Chat wrapper** (the model is non-conversational but still uses Gemma 4 turn format):
```
<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
```
Tokenize with `add_special_tokens=False`. Stop tokens: the EOS token and `<turn|>`.
Do **not** add a system prompt, a `<|think|>` token, or free-form questions.

**Generation defaults from the card:** `do_sample=True`, `temperature=0.7`,
`max_new_tokens=8192`.

**Output:** a ranked, space-separated list of `+GENE` / `-GENE` tokens. Earlier rank means
a larger predicted residual. Parse tokens beginning with `+` or `-`; drop genes not in the
target dataset's gene list.

### Repo inventory (commit `6212145`, 15.6 GB total)
| Path | Size |
|---|---|
| `model-00001-of-00003.safetensors` | 4.95 GB |
| `model-00002-of-00003.safetensors` | 6.07 GB |
| `model-00003-of-00003.safetensors` | 4.44 GB |
| `model.safetensors.index.json` | 56 kB |
| `tokenizer.json` | 40.6 MB |
| `tokenizer_config.json` | 822 B |
| `config.json` | 2.75 kB |
| `generation_config.json` | 182 B |
| `kg_sentences.json` | **30.8 MB** |
| `controls_sample.json` | **65.2 MB** |
| `decoders/` | 7.85 MB total |
| `README.md` | 28.1 kB |

**Decoders — 13 named directories:** `dong, emeraldbay, hepg2, jurkat, k562, l1000,
norman, parse, rpe1, sciplex, tahoe, tisch, vcc`. (The tree listing reported 14
subdirectories but enumerated 13 — verify this before relying on the count.)

Each decoder holds three files; `k562` as the example (602 kB total):
- `config.json` — 68 B
- `mean_delta_global.json` — 590 kB
- `model.safetensors` — 12.1 kB

**No gene-list file** was found at the repo root or inside `decoders/k562/`, despite the
card instructing you to drop genes not in the dataset's gene list. Where that list actually
comes from is an **open question to resolve** — it may be derivable from
`mean_delta_global.json` keys.

### Naming mismatch worth handling
The model card describes CRISPR decoders as "nadig/replogle", but on disk they are keyed by
**cell line** (`hepg2`, `jurkat`, `k562`, `rpe1`), while drug decoders are keyed by
**dataset** (`tahoe`, `l1000`, `sciplex`, `emeraldbay`). The card's own example calls
`predict("k562", ...)`, confirming selection is by directory name. A registry mapping human
intent to decoder — and refusing to pair, say, a small-molecule prompt with a CRISPR-only
decoder — is genuine value the kit can add.

### Coupling that constrains the design
Because `Mean Global prediction:` is computed from the chosen decoder's
`mean_delta_global.json`, **prompt construction already depends on decoder selection.**
Prompt building and decoding cannot be independent modules.

### Evaluation (context, not a design input)
32 held-out splits across 10 benchmarks, reported as Pearson Δ against a mean-shift
baseline. CellGemma wins every row, but margins vary widely: Tahoe unseen-perturbation
0.56 ± 0.02 vs 0.26 ± 0.02, while Dong unseen-cell-type is 0.53 ± 0.06 vs 0.50 ± 0.06 —
inside the error bars. Worth keeping in mind for any confidence surfaced to users.

### Stated limitations
- Research use only. Not for clinical diagnosis, patient care, or medical decisions.
- Not conversational, and cannot be made so by prompting. Output is gene lists.
- Predictions require experimental validation.
- Decoders are dataset-specific and don't transfer across assays.

---

## 3. Distribution reality — affects testing and runners

- **No GGUF, MLX, ONNX, LiteRT, or transformers.js build. No quantized variants.** BF16
  only. The card's example uses `AutoModelForCausalLM` with `device_map="auto"` and
  `dtype=torch.bfloat16` (note: `dtype=`, not `torch_dtype=`).
- The HF Hub panel offers generic vLLM / SGLang / Docker Model Runner snippets, but these
  are boilerplate text-completion examples — the card never explains how the
  ExpressionDecoder stage would run under a served endpoint. **That integration is ours to
  design.**
- No inference providers have it deployed.
- The card gives no hardware or memory requirements and no library version pins.

---

## 4. Environment and the person

Sam is a software engineer — strongest in TypeScript and Python, comfortable in Java.
Works on an **Apple Silicon Mac with no local NVIDIA GPU**. Shell is zsh 5.9 (no bash);
`grep` is ugrep. Editor is Zed.

**Consequence for the design:** ~15.5 GB of BF16 weights means single predictions might
limp along over MPS, but any batch work needs a rented GPU. The library must therefore be
**fully developable and testable without the weights present** — prompt construction,
parsing, decoder registry, and asset handling are all pure logic and should be unit-tested
offline against fixtures. Only the runners need hardware, and they need a mocking story.

---

## 5. The architecture decision to make

Three layouts were put to Sam. He has **not** chosen, and explicitly asked that this
decision be made here rather than by him.

**A — Thin functional core.** `build_prompt()`, `parse_response()`, `decode()`, plus
dataclasses for `CellSentence` / `Perturbation` / `Prediction`. No torch and no anndata in
the base package; `[torch]` and `[vllm]` extras add runners. Maximally transparent,
trivially testable, and a web backend can import it without pulling scanpy. Reads like
Python rather than like bioinformatics.

**B — scverse-native.** Follow the scanpy / scvi-tools convention the field already uses:
`cg.pp.to_cell_sentence(adata)`, `cg.tl.predict(adata, perturbation=...)`, results written
back into `adata.layers` and `.obs`. AnnData in, AnnData out. A computational biologist
opens this and already knows where everything lives. Costs a hard `anndata` dependency and
an opinionated shape that's awkward when you aren't starting from an `.h5ad`.

**C — Layered: A underneath, B as a facade.** Pure core with no heavy dependencies,
runners as extras, and a thin scverse-shaped surface on top for people arriving with an
AnnData. Two public surfaces to document and keep honest, but the core stays usable from a
job queue or a web server where AnnData is just baggage.

**The prior recommendation was C**, built as A first with the facade added once the core is
proven — on the grounds that it's the only option serving both a bench user and a future
screening runner, at mostly documentation cost. Treat that as a starting position to argue
with, not a conclusion.

**The unresolved input:** who the primary user is. A bioinformatician living in notebooks
and `.h5ad` files pushes toward B. Sam-in-three-weeks building a screening application on
top pushes toward A. That question was asked and deliberately handed over rather than
answered — so **make the call, state it plainly as an assumption, and justify it well
enough that Sam can disagree on the merits.**

---

## 6. What to produce

A design document covering:

1. **The audience call and the layout choice** (A, B, C, or something better), with the
   reasoning laid out so it can be challenged.
2. **Module layout** — packages and modules, the public API surface, key types and
   function signatures.
3. **Dependency strategy** — what's in the base install, what's behind extras, and why.
4. **Asset strategy** — how `kg_sentences.json` (30.8 MB), `controls_sample.json`
   (65.2 MB), and the decoders get fetched, cached, and read. A prior call, open to
   revision: fetch lazily via `hf_hub_download` and transcode the two large JSONs into a
   random-access format (sqlite or parquet) on first use, so a single gene lookup doesn't
   cost a 30 MB parse.
5. **Runner design** — local transformers, and how a served endpoint (vLLM/SGLang) works
   given that stage 2 lives outside the LM.
6. **Validation strategy** — what the kit refuses to do, and how it catches a malformed
   prompt before it becomes a plausible-but-wrong gene list.
7. **Testing strategy** given no local GPU.
8. **Explicit non-goals for v1.**
9. **Open questions for Sam**, shortest list possible, most consequential first.

Also flag anything in section 2 that needs verifying against the real repo before anyone
writes code — the dataset gene list and the decoder count are two known gaps.

---

## 7. Process constraints

- This is a brainstorming-and-design phase. **Nothing gets built until Sam approves the
  design document** — no scaffolding, no dependency installs, no project creation.
- After approval, the next step is a written implementation plan, not code.
- Where the project will eventually live on disk hasn't been decided.
