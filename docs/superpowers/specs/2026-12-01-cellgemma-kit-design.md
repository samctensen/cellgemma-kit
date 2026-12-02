# cellgemma-kit — design

**Status:** proposed, awaiting Sam's approval. No code exists. Next step after approval is an implementation plan, not code.
**Date:** 2026-12-01
**Input:** `cellgemma-kit-brief.md` (same directory), plus a targeted re-read of the model card and repo tree to close the brief's two flagged gaps.

**How to read the evidence in this document.** Three confidence levels are used and marked:

- **[brief]** — established in the brief; not re-researched.
- **[card-summary]** — read from the model card's Getting Started code *through a summarising fetch tool*, not as raw text. Accurate-looking paraphrases, not quotes.
- **[unverified]** — an assumption or inference of mine. Called out wherever a design choice rests on one.
- **[raw-card]** — **added after this document was first written.** The raw `README.md` was subsequently downloaded from
  `https://huggingface.co/google/cellgemma-e4b/raw/main/README.md` (28,148 bytes) and read as text. Every `[card-summary]`
  claim below was checked against it. **All of them held.** Six rows of section 10 are now resolved, one is corrected, and
  three are partially resolved; the table records the outcome per row. Claims still marked `[card-summary]` in the body
  text have been verified unless section 10 says otherwise.

---

## 1. The audience call and the layout

### The assumption

**The primary user of v1 is an engineer driving CellGemma from code that is not a notebook** — concretely, Sam building the screening runner on top of this, on a Mac, with the model on a rented GPU somewhere else. The bioinformatician with an `.h5ad` is a real but secondary user in v1.

### The decision

**Layout A, plus an AnnData adapter at the boundary. Not B, and not C's `pp`/`tl` facade.**

- A pure functional core: typed values in, typed values out, no torch, no anndata.
- Runners behind extras.
- One optional module, `cellgemma_kit.anndata`, with exactly two jobs: turn an AnnData selection into a `CellProfile`, and turn a list of `Prediction`s into a *new* AnnData. It is a converter, not a second API.

### Why — the argument to disagree with

1. **The only confirmed consumer is the screening runner.** The brief says the kit was chosen because the screening runner "needs this library underneath it anyway". That consumer runs in job workers, wants batch-first calls, wants errors as values, and has no AnnData in hand. Designing for a hypothetical notebook user first and the known consumer second is backwards.

2. **Sam's hardware forces a client/server split, and the split falls cleanly on A's seams.** Finding from today's read: the stage-2 ExpressionDecoder is a 12-input, 3×32-hidden MLP with a BatchNorm in front — 12 kB of weights [card-summary]. That is trivially a NumPy forward pass. So the entire kit except the local-transformers runner can be torch-free, and the "served endpoint" problem in the brief dissolves: the GPU box runs a stock completion server, and stage 2 runs in the client process. A scverse-native package that hard-depends on anndata and reaches for torch buys none of this.

3. **B's central idiom is the wrong shape for this model.** scanpy's `tl.*` convention is "annotate the AnnData you gave me, in place". A CellGemma prediction is not an annotation of the input cells. It is a new object indexed by *(baseline profile × perturbation × sample)*; a screen produces thousands of them from one baseline. There is no honest `adata.layers[...]` slot for that on the input object. The field's own perturbation tools reflect this — scGen-style `predict()` returns a *new* AnnData. So the scverse-shaped thing worth building is the return-a-new-AnnData converter, which is what the adapter does.

4. **B would also mislead about the unit of input.** The card says training data was pseudobulked, library-size normalised and log1p-transformed [card-summary]. The "baseline cell" is really a pseudobulk profile. `cg.tl.predict(adata)` invites per-cell calls on sparse single-cell rows — plausible output, wrong regime, no error. The adapter makes aggregation an explicit, named step.

5. **C's facade is a cost with no v1 customer.** Two public surfaces must both be documented, tested and kept consistent. The facade can be added later on top of A without changing A; the reverse is not true. Deferring it is free; building it now is not.

### What would flip this

If the actual goal is adoption by computational biologists (a package people `pip install` next to scanpy, announced on the scverse forum), then C becomes right and the facade moves into v1. That is a goal question, not a technical one, and it is open question 1 in section 9.

---

## 2. Module layout and public API

Distribution name `cellgemma-kit`, import name `cellgemma_kit`. `src/` layout, Python >= 3.11, fully typed with `py.typed`.

```
src/cellgemma_kit/
  __init__.py          public re-exports (listed at the end of this section)
  constants.py         DEFAULT_REPO, DEFAULT_REVISION, PREAMBLE, PREAMBLE_SHA256, TOP_K, CONTEXT_TOKENS, chat wrapper pieces
  errors.py            exception hierarchy
  genes.py             GeneIndex, normalize_symbol
  perturbations.py     SmallMolecule, GeneKnockdown, Cytokine, Clinical, Combination, RawPerturbation, Modality
  registry.py          DecoderSpec, DECODERS, get_decoder, decoders_for
  assets/
    __init__.py        AssetSource protocol, default_source(), warm()
    hub.py             HubSource (hf_hub_download, pinned revision)
    local.py           LocalDirSource (a directory shaped like the repo; used by tests and air-gapped boxes)
    cache.py           derived-artifact cache dir, locking, manifest
    kg.py              KGStore (sqlite)
    controls.py        ControlStore (per-dataset .npy + gene list)
  context.py           DecoderContext, load_context
  profile.py           CellProfile
  prompt.py            Prompt, build_prompt, render_perturbation, ranked_gene_sentence, wrap_chat
  parse.py             GeneCall, ParseReport, RankedResponse, parse_response
  decoder.py           DecoderConfig, ExpressionDecoder (NumPy), featurize, decode
  prediction.py        Prediction, Provenance
  runners/
    __init__.py        Runner protocol, GenerationConfig, RawGeneration
    fake.py            FakeRunner (public; scripted outputs for tests and downstream tests)
    transformers.py    TransformersRunner        — needs [torch]
    http.py            OpenAICompatRunner        — needs [http]
  pipeline.py          CellGemma, PredictionRequest, PredictionFailure
  anndata.py           profile_from_anndata, predictions_to_anndata — needs [anndata]
```

Dependency direction is strictly downward: `pipeline` → `runners`, `prompt`, `parse`, `decoder` → `context` → `assets`, `registry`, `genes`. Nothing below `pipeline` imports a runner. `runners/transformers.py`, `runners/http.py` and `anndata.py` import their heavy dependency inside the module and raise `MissingExtraError` naming the extra if it is absent; importing `cellgemma_kit` itself never imports torch, transformers, httpx2 or anndata.

### 2.1 The coupling, expressed in types

The brief says prompt construction depends on decoder selection. More precisely, three things depend on one shared **dataset context**: the gene list, the mean-shift vector, and the decoder weights. The gene list does **not** live in the decoder directory — it comes from `controls_sample.json[<dataset>]["genes"]` [card-summary]. So the unit of coupling is a `DecoderContext`, loaded once per decoder name, and passed to every stage:

```
load_context("k562") ──► DecoderContext ──┬─► build_prompt(cell, perturbation, ctx) ─► Prompt
                                          ├─► parse_response(text, ctx.genes)        ─► RankedResponse
                                          └─► decode(response, prompt, ctx)          ─► Prediction
```

`Prompt` carries the decoder name, the revision, the cell and the baseline vector it was built from. `decode` takes the `Prompt`, not loose arrays, and raises `ContextMismatchError` if `prompt.decoder != ctx.spec.name` or the gene fingerprints differ. Decoding a response against the wrong dataset is therefore a type-level impossibility through the public API rather than a convention.

### 2.2 Types and signatures

```python
# genes.py
def normalize_symbol(symbol: str) -> str: ...            # strip + upper; no alias resolution

@dataclass(frozen=True, slots=True, eq=False)
class GeneIndex:
    symbols: tuple[str, ...]                             # uppercase, unique, dataset order
    def __len__(self) -> int: ...
    def __contains__(self, symbol: str) -> bool: ...
    def get(self, symbol: str) -> int | None: ...        # position, or None
    def position(self, symbol: str) -> int: ...          # raises UnknownGeneError
    @property
    def fingerprint(self) -> str: ...                    # sha256("\n".join(symbols))[:16]
```

```python
# perturbations.py
Modality = Literal["small_molecule", "genetic", "cytokine", "clinical"]

@dataclass(frozen=True, slots=True)
class SmallMolecule:
    name: str
    smiles: str
    concentration: Decimal | str      # never float: "0.5" must render as "0.5", not "0.50000001"
    unit: str = "uM"

@dataclass(frozen=True, slots=True)
class GeneKnockdown:
    gene: str                         # symbol; the KG sentence is resolved at render time

@dataclass(frozen=True, slots=True)
class Cytokine:
    gene: str

@dataclass(frozen=True, slots=True)
class Clinical:
    treatment: str

@dataclass(frozen=True, slots=True)
class Combination:
    parts: tuple[SmallMolecule | GeneKnockdown | Cytokine | Clinical, ...]   # len >= 2, no nesting

@dataclass(frozen=True, slots=True)
class RawPerturbation:                # escape hatch; marks the resulting Prompt validated=False
    text: str
    modality: Modality

Perturbation = SmallMolecule | GeneKnockdown | Cytokine | Clinical | Combination | RawPerturbation

def modalities_of(p: Perturbation) -> frozenset[Modality]: ...
```

```python
# registry.py
@dataclass(frozen=True, slots=True)
class DecoderSpec:
    name: str                              # directory name under decoders/
    modalities: frozenset[Modality]        # what this decoder may be paired with
    keyed_by: Literal["dataset", "cell_line"]
    card_alias: str | None                 # e.g. "nadig/replogle" for the four cell-line decoders
    description: str
    has_bundled_controls: bool             # R2: k562 and tahoe only
    genetic_label: Literal["knockdown", "activation"] | None   # R4: "activation" for norman

DECODERS: Mapping[str, DecoderSpec]        # 13 entries, see table below

def get_decoder(name: str) -> DecoderSpec: ...                       # raises UnknownDecoderError with close matches
def decoders_for(perturbation: Perturbation) -> tuple[DecoderSpec, ...]: ...
```

Initial registry contents. The modality grouping is from the card's decoder list; the split of the last group is now
resolved from the card's Training Dataset section [raw-card].

| Decoder | Modalities | Keyed by | Card alias |
|---|---|---|---|
| `tahoe`, `l1000`, `emeraldbay`, `sciplex` | small_molecule | dataset | — |
| `hepg2`, `jurkat`, `k562`, `rpe1` | genetic | cell_line | `nadig/replogle` |
| `vcc`, `norman` | genetic | dataset | — |
| `parse`, `dong` | cytokine | dataset | — |
| `tisch` | clinical | dataset | — |

The last split is from the card's dataset descriptions [raw-card]: Parse 10M PBMC and Dong PBMC are both cytokine
stimulation screens; TISCH2 is "patient tumor microenvironment single-cell profiles from clinical cohorts treated with
clinical therapies." The card groups all three under one heading, which is what made this look unresolved.

`decoders_for` never auto-picks; choosing a cell line is a scientific decision the kit must not make silently.

**Superseded during Task 4.** This section originally said a genetic perturbation returns
six candidates. That predates `GeneActivation`, added in Task 3 once Task 0 established
that `norman` uses the label `Gene activation:`. Selection now filters on `genetic_label`
as well as modality:

| Perturbation | Candidates |
|---|---|
| `GeneKnockdown` | `hepg2`, `jurkat`, `k562`, `rpe1`, `vcc` — five, `norman` excluded |
| `GeneActivation` | `norman` only |
| `Combination` of a knockdown and an activation | `()` — no single decoder handles both directions |
| `RawPerturbation(modality="genetic")` | all six, since raw text declares no direction |
| `Combination` mixing modalities (drug + knockdown) | `()` |

```python
# profile.py
@dataclass(frozen=True, slots=True, eq=False)
class CellProfile:
    genes: GeneIndex
    expression: NDArray[np.float32]        # shape (len(genes),), aligned to genes, finite, >= 0
    origin: Literal["bundled_control", "user"]
    coverage: float                        # fraction of dataset genes the caller actually supplied
    label: str | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, float], genes: GeneIndex, *,
                     min_coverage: float = 0.8, label: str | None = None) -> "CellProfile": ...
    @classmethod
    def from_vector(cls, expression: ArrayLike, symbols: Sequence[str], genes: GeneIndex, *,
                    min_coverage: float = 0.8, label: str | None = None) -> "CellProfile": ...
```

```python
# context.py
@dataclass(frozen=True, slots=True, eq=False)
class DecoderContext:
    spec: DecoderSpec
    repo: str
    revision: str                          # resolved 40-char commit SHA
    genes: GeneIndex
    mean_delta: NDArray[np.float32]        # (G,), aligned to genes
    decoder: "ExpressionDecoder"
    n_controls: int

    def control(self, index: int = 0) -> CellProfile: ...            # bundled control cell
    def baseline(self, cell: CellProfile) -> NDArray[np.float32]: ... # max(0, cell.expression + mean_delta)

def load_context(decoder: str, *, source: "AssetSource | None" = None) -> DecoderContext: ...
```

```python
# prompt.py
@dataclass(frozen=True, slots=True, eq=False)
class Prompt:
    body: str                              # preamble … "Target: " (what the card calls the prompt)
    wrapped: str                           # body inside the Gemma 4 turn wrapper; what runners receive
    decoder: str
    revision: str
    genes_fingerprint: str
    perturbation: Perturbation
    perturbation_text: str
    cell: CellProfile
    baseline: NDArray[np.float32]
    n_source_genes: int                    # <= TOP_K; < TOP_K means the profile was sparse
    n_baseline_genes: int
    validated: bool                        # False iff a RawPerturbation was used

def render_perturbation(p: Perturbation, *, kg: "KGLookup") -> str: ...
def ranked_gene_sentence(values: NDArray[np.float32], genes: GeneIndex, *, k: int = TOP_K) -> tuple[str, int]: ...
def wrap_chat(body: str) -> str: ...
def build_prompt(cell: CellProfile, perturbation: Perturbation, ctx: DecoderContext, *,
                 kg: "KGLookup | None" = None) -> Prompt: ...
```

`KGLookup` is `Protocol` with `def sentence(self, gene: str) -> str` (raises `MissingKGSentenceError`). `kg=None` uses the default `KGStore`; it is only touched if the perturbation contains a `GeneKnockdown` or `Cytokine`, so small-molecule work never downloads the 30.8 MB file.

Body assembly [raw-card, verified byte-exact]: `PREAMBLE`, blank line, perturbation text, blank line, `Source: <genes>`, blank line, `Mean Global prediction: <genes>`, **single** newline, `Target: ` with trailing space. Note the asymmetry — three `\n\n` separators but only one `\n` before `Target: `. Wrapper: `<bos><|turn>user\n{body}<turn|>\n<|turn>model\n`.

`PREAMBLE` verbatim from the card, which is the value `PREAMBLE_SHA256` must pin:

```python
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
```

One ordering subtlety the kit must match [raw-card]: the card filters unknown genes out of the up and down lists
*before* assigning ranks, so `rank` is a position in the **filtered** list, not in the raw emission. `featurize` must
filter first, then enumerate, or every feature row after the first unknown gene is off by one.

```python
# parse.py
FinishReason = Literal["stop", "length"]

@dataclass(frozen=True, slots=True)
class GeneCall:
    symbol: str
    index: int                             # position in GeneIndex
    direction: Literal[1, -1]
    rank: int                              # 0-based rank within its own direction

@dataclass(frozen=True, slots=True)
class ParseReport:
    n_tokens: int
    n_calls: int
    unknown: tuple[str, ...]               # well-formed +/-SYMBOL not in the dataset gene list
    malformed: tuple[str, ...]             # tokens with no leading + or -
    duplicates: tuple[str, ...]            # same gene, same sign, seen again (later ones dropped)
    sign_conflicts: tuple[str, ...]        # same gene with both signs (first occurrence kept — deviation (d))
    truncated: bool                        # finish_reason == "length"
    @property
    def kept_fraction(self) -> float: ...

@dataclass(frozen=True, slots=True)
class RankedResponse:
    raw_text: str
    calls: tuple[GeneCall, ...]            # original emission order
    report: ParseReport
    def __post_init__(self) -> None: ...   # refuses inconsistent ranks / n_calls
    def decoder_features(self) -> tuple[tuple[float, float, float, float], ...]: ...
    @property
    def up(self) -> tuple[GeneCall, ...]: ...    # for inspection — len() is NOT n_up
    @property
    def down(self) -> tuple[GeneCall, ...]: ...  # for inspection — len() is NOT n_down

def parse_response(text: str, genes: GeneIndex, *, finish_reason: FinishReason,   # required — see below
                   strict: bool = True) -> RankedResponse: ...
```

```python
# decoder.py
@dataclass(frozen=True, slots=True)
class DecoderConfig:
    input_dim: int                         # 12 for k562
    hidden_dims: tuple[int, ...]           # (32, 32, 32) for k562

class ExpressionDecoder:
    """Inference-only NumPy port of the card's torch module. Eval-mode BatchNorm."""
    def __init__(self, config: DecoderConfig, weights: Mapping[str, NDArray[np.float32]]) -> None: ...
    @classmethod
    def from_files(cls, config_path: Path, weights_path: Path) -> "ExpressionDecoder": ...
    def __call__(self, features: NDArray[np.float32], control: NDArray[np.float32]) -> NDArray[np.float32]: ...
        # features (N, input_dim), control (N,) -> delta (N,)

def featurize(response: RankedResponse) -> NDArray[np.float32]: ...          # (N, 12)
def decode(response: RankedResponse, prompt: Prompt, ctx: DecoderContext, *,
           runner: str = "unspecified", generation: GenerationConfig | None = None,
           runner_validated: bool = True) -> "Prediction": ...
```

`decode` always builds the `Provenance` itself and takes no `provenance` argument. Seven of
its nine fields are derivable here — `kit_version`, `repo`, `revision`, `decoder` and
`genes_fingerprint` from `ctx`, `control_origin` from `prompt.cell.origin`, and
`prompt_validated` from `prompt.validated and runner_validated` — so only `runner` and
`generation` come from the caller, and a caller cannot misreport a field it cannot supply.

An earlier draft let `CellGemma` pass a whole `Provenance` in, with `decode` comparing two
of its fields. That was worse than it looks: `decode` refuses a `prompt.revision` that
disagrees with `ctx` and would have accepted a `provenance.revision` that does, so
`to_dict()` could emit an audit record contradicting the computation that produced it.

`prompt_validated` has two independent sources, which is why `runner_validated` is a
separate parameter: the prompt's own `validated` is false when a `RawPerturbation` was
used, and the runner's is false for an un-preflighted server. Its default `True` matches
the `getattr(runner, "validated", True)` policy for a runner that does not report one.

Stage-2 semantics [raw-card, verified against the card's torch module]:

- Per listed gene, 12 features: `[is_up, rank_within_direction, n_up, n_down]` followed by an 8-wide one-hot written
  `[0.0] * 7 + [1.0]`, commented in the card as the *mean_global residual task*. So there are eight training tasks and
  we always occupy the last slot. **Constant for our purposes** — the earlier "not known" is resolved: the kit hardcodes
  it and names the constant `TASK_MEAN_GLOBAL_RESIDUAL`.
- `forward` concatenates the gene's baseline value (the mean-shift baseline, *not* the raw control) onto the features,
  so the first BatchNorm has width `input_dim + 1` = 13.
- **Layer order:** `bn0` is the first element of `self.mlp`, not a separate step — `Sequential(BatchNorm1d(13),
  Linear(13,32), ReLU, Linear(32,32), ReLU, Linear(32,32), ReLU, Linear(32,1))`. Hidden activations are **ReLU**. The
  "ELU-like" description in the brief refers only to the output transform below, not to any layer.
- Output transform, with `eps = 1e-6`: `c = ctrl - eps` where `x >= 0` else `ctrl + eps`; result is `x` where `x > 0`,
  else `c * (exp(min(x / c, 88)) - 1)`; then `+ eps`.
- `predicted = baseline + residual` (residual is zero for genes the LM did not list); `lfc = predicted - control`. Since
  inputs are log1p-transformed, that difference is already a log fold change.
- The NumPy port must read `running_mean`, `running_var`, `weight` and `bias` for the BatchNorm from the
  safetensors and apply the eval-mode affine transform; there is no training path to replicate.

  > **Corrected in Task 9.** This line originally also said to read `eps` from the
  > safetensors. There is no such tensor — `eps` is a constructor argument to
  > `nn.BatchNorm1d`, not state, so it is never serialised. The real `k562` checkpoint
  > holds 18 tensors and none is named `eps`. The port hardcodes torch's default of
  > `1e-5`, which is what the card's unmodified `nn.BatchNorm1d(...)` call uses, and
  > golden parity corroborates it to 1.2e-6.
  >
  > The same checkpoint stores the BatchNorm **twice**, under both `bn0.*` and `mlp.0.*`,
  > with byte-identical values — an artefact of the card's module being registered under
  > two names (`layers = [self.bn0]`, then `self.mlp = nn.Sequential(*layers, …)`). The
  > port loads `mlp.0.*` and raises if the `bn0.*` copy ever disagrees.

```python
# prediction.py
@dataclass(frozen=True, slots=True)
class Provenance:
    kit_version: str
    repo: str
    revision: str
    decoder: str
    genes_fingerprint: str
    runner: str                            # e.g. "transformers", "openai-compat:http://host:8000"
    generation: "GenerationConfig"
    control_origin: Literal["bundled_control", "user"]
    prompt_validated: bool

@dataclass(frozen=True, slots=True, eq=False)
class Prediction:
    genes: GeneIndex
    control: NDArray[np.float32]           # input profile
    baseline: NDArray[np.float32]          # mean-shift baseline
    expression: NDArray[np.float32]        # baseline + decoded residual
    lfc: NDArray[np.float32]               # expression - control
    response: RankedResponse
    prompt: Prompt
    provenance: Provenance
    tag: str | None                        # echoed from PredictionRequest.tag; None from predict()
    def top(self, n: int = 20, *, by: Literal["lfc", "rank"] = "lfc") -> list[tuple[str, float]]: ...
    def to_dict(self, *, arrays: bool = True) -> dict[str, Any]: ...      # JSON-safe, for queues
```

```python
# runners/__init__.py
@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_new_tokens: int = 8192
    do_sample: bool = True
    temperature: float = 0.7      # the card's example; deliberately NOT the file's 1.0
    top_k: int = 64               # from generation_config.json at DEFAULT_REVISION
    top_p: float = 0.95           # likewise
    seed: int | None = None

@dataclass(frozen=True, slots=True)
class RawGeneration:
    text: str
    finish_reason: FinishReason
    prompt_tokens: int | None
    completion_tokens: int | None

@runtime_checkable
class Runner(Protocol):
    name: str
    def generate(self, wrapped_prompts: Sequence[str], config: GenerationConfig) -> list[RawGeneration]: ...
```

**Both runners send every sampling parameter explicitly.** `generation_config.json` at the pinned revision publishes `{"do_sample": true, "temperature": 1.0, "top_k": 64, "top_p": 0.95}`. `transformers` reads that file locally; a served OpenAI-compatible endpoint applies whatever *it* defaults to. If the kit sent only `temperature`, the two paths would sample differently with no error and no sign to the user — someone comparing a local run against their GPU box would get different gene lists and nothing would say why. So `top_k` and `top_p` live on `GenerationConfig` with the checkpoint's published values and are sent on both paths, and neither depends on a file being read or a server default being what we hoped. Re-measure if `DEFAULT_REVISION` moves. (`top_k` is a vLLM/SGLang/llama.cpp extension rather than OpenAI-standard, which is consistent with §5.3 targeting a vLLM-shaped contract and failing closed on mismatch.)

`temperature` stays at the card's example value of 0.7 rather than the file's 1.0; that divergence is deliberate and pinned by a test.

```python

@runtime_checkable
class ValidatedRunner(Runner, Protocol):
    validated: bool
```

`validated` says whether this runner has proved the server will see the prompt bytes
the kit built — same tokenizer, no chat template re-application, no silent truncation.
`FakeRunner` and `TransformersRunner` set it `True`; `OpenAICompatRunner` sets it `False`
when constructed with `preflight=False`, because nothing then checks those guarantees. It
flows to `Provenance.prompt_validated`, so a prediction made against an unverified server
is marked as one.

**`Runner` is the admission contract and `ValidatedRunner` is a narrowing query, never
the gate.** An earlier draft of this document put `validated` on `Runner` itself and
called it an "optional member, read with `getattr`". That is a contradiction: a
`runtime_checkable` Protocol's `isinstance` checks attribute presence, and a static
`Runner` annotation requires every declared member, so a third-party runner carrying only
`name` and `generate` would be rejected both ways — exactly the runner the `getattr` was
meant to admit. Two protocols say the real thing: everything must be a `Runner`, and a
runner *may also* report its validation state. `CellGemma` still reads
`getattr(runner, "validated", True)`, so an unannotated runner is assumed validated.

```python
# pipeline.py
@dataclass(frozen=True, slots=True)
class PredictionRequest:
    perturbation: Perturbation
    decoder: str
    cell: CellProfile | None = None        # None -> bundled control at control_index
    control_index: int = 0
    tag: str | None = None                 # opaque; echoed back for the caller's bookkeeping

@dataclass(frozen=True, slots=True)
class PredictionFailure:
    request: PredictionRequest
    error: "CellGemmaKitError"

class CellGemma:
    def __init__(self, runner: Runner, *, source: "AssetSource | None" = None, strict: bool = True) -> None: ...
    def context(self, decoder: str) -> DecoderContext: ...                 # cached per instance
    def predict(self, perturbation: Perturbation, *, decoder: str, cell: CellProfile | None = None,
                control_index: int = 0, generation: GenerationConfig | None = None) -> Prediction: ...
    def predict_many(self, requests: Sequence[PredictionRequest], *,
                     generation: GenerationConfig | None = None,
                     on_error: Literal["raise", "return"] = "raise") -> list[Prediction | PredictionFailure]: ...
```

`predict_many` builds and validates **all** prompts before the first generation call, so a bad request in position 900 fails before any GPU time is spent. Output order matches input order.

```python
# anndata.py   (requires the [anndata] extra)
def profile_from_anndata(adata: "AnnData", ctx: DecoderContext, *,
                         mask: "NDArray[np.bool_] | pd.Series | None" = None,   # which obs to pseudobulk; None = all
                         layer: str | None = None,                              # None = adata.X
                         gene_symbols: str | None = None,                       # var column; None = var_names
                         counts: bool,                                          # required: True = raw counts, kit normalises
                         min_coverage: float = 0.8, label: str | None = None) -> CellProfile: ...

def predictions_to_anndata(predictions: Sequence[Prediction]) -> "AnnData": ...
    # one obs per prediction, var = dataset genes; X = expression;
    # layers: "lfc", "baseline", "control"; obs: decoder, perturbation text, tag, kept_fraction, truncated;
    # uns["cellgemma_kit"] = provenance. Raises if predictions span more than one gene fingerprint.
```

`counts` has no default on purpose. `counts=True` means sum the masked cells, library-size normalise, log1p. `counts=False` means "already normalised; take the mean and trust me" and still goes through the `CellProfile` range checks. The exact normalisation target (scale factor) each decoder's dataset used is **not known**; see section 10.

Illustrative end-to-end use:

```python
from decimal import Decimal
from cellgemma_kit import CellGemma, GeneKnockdown, SmallMolecule
from cellgemma_kit.runners.http import OpenAICompatRunner

cg = CellGemma(OpenAICompatRunner("http://gpu-box:8000/v1", model="google/cellgemma-e4b"))
pred = cg.predict(GeneKnockdown("MYC"), decoder="k562")          # bundled control cell 0
pred.top(10)
cg.predict(SmallMolecule("Panobinostat", smiles="...", concentration=Decimal("0.5")), decoder="k562")
# -> DecoderModalityError: decoder 'k562' accepts {genetic}; got small_molecule. Candidates: tahoe, l1000, emeraldbay, sciplex
```

Public re-exports from `cellgemma_kit`: `CellGemma`, `PredictionRequest`, `PredictionFailure`, `Prediction`, `Provenance`, `CellProfile`, `GeneIndex`, the six perturbation types, `DecoderSpec`, `DECODERS`, `get_decoder`, `decoders_for`, `DecoderContext`, `load_context`, `Prompt`, `build_prompt`, `RankedResponse`, `ParseReport`, `parse_response`, `decode`, `GenerationConfig`, and `errors`. Runners and the AnnData adapter are imported from their submodules, never from the top level, so the top-level import stays light.

### 2.3 Errors

```
CellGemmaKitError
├── MissingExtraError
├── AssetError
│   ├── AssetNotFoundError            file missing from repo/dir, or offline and not cached
│   └── AssetSchemaError              JSON/safetensors not shaped as expected (names the path and the key)
├── UnknownDecoderError
├── UnknownGeneError
├── ValidationError
│   ├── DecoderModalityError
│   ├── MissingKGSentenceError
│   ├── PerturbationFormatError       empty name, bad SMILES characters, unknown unit, newline in a field, …
│   ├── ProfileError                  NaN/negative, looks like raw counts, coverage below threshold, too sparse
│   └── ContextOverflowError
├── ContextMismatchError
├── RunnerError
│   ├── RunnerPreflightError          tokenizer/served-model check failed
│   └── GenerationError               transport or server failure (carries retryable: bool)
└── OutputError
    ├── TruncatedOutputError
    └── SuspiciousOutputError         empty, or kept_fraction below threshold
```

---

## 3. Dependency strategy

| Install | Adds | Why |
|---|---|---|
| base | `numpy`, `huggingface_hub`, `safetensors`, `filelock` | Arrays are unavoidable; `hf_hub_download` is the asset path; `safetensors.numpy.load_file` reads decoder weights without torch. sqlite and json are stdlib. **`filelock` added in Task 6** — already transitive via `huggingface_hub`, but the cache's cross-process build lock imports it directly, and §4.3 relies on it. Declaring what you import adds no install, only honesty about it. |
| `[http]` | `httpx2` | Served-endpoint runner. Deliberately **not** the `vllm` package: that is a Linux/CUDA server, will not install on Sam's Mac, and the client needs nothing from it. |
| `[torch]` | `torch`, `transformers`, `accelerate` | Local runner, matching the card's install line. No upper pins; lower bounds set to whatever the GPU smoke test passes on (the card pins nothing). |
| `[anndata]` | `anndata` (brings pandas, scipy) | Adapter only. |
| `[all]` | all three | |
| dev group | `pytest`, `hypothesis`, `respx` or httpx2 mock transport, `ruff`, `pyright`, plus `torch` CPU wheel in one optional CI job for decoder parity regeneration | |

Rejected for the base install: `pyarrow`/parquet (large wheel for a key→string lookup that sqlite does for free), `pandas`, `platformdirs` (one function; an env var plus `~/.cache` covers it), `pydantic` (frozen dataclasses suffice; the values are arrays).

The base install is what a queue worker or web backend imports. The consequence worth stating: **a complete prediction against a remote GPU needs only base + `[http]`** — no torch on the client.

---

## 4. Asset strategy

### 4.1 What is needed when

> **Corrected by the Task 0 verification spike (2026-12-01).** The table below originally
> made `controls_sample.json` mandatory for every prediction, on the belief that it was the
> only source of each dataset's gene list. That is wrong: the file covers **only `k562` and
> `tahoe`**. The gene list for all 13 decoders comes from `decoders/<name>/mean_delta_global.json`
> key order, verified against both datasets where the two sources overlap — identical set and
> identical order. See ledger rulings R1 and R2. The corrected table follows.

| Asset | Size | Needed for | Fetched |
|---|---|---|---|
| `decoders/<name>/{config.json, mean_delta_global.json, model.safetensors}` | ~0.6 MB each | **Every prediction** with that decoder — `mean_delta_global.json` yields both the gene list and the mean-shift vector | First `load_context(name)` |
| `kg_sentences.json` | 30.8 MB | Only genetic and cytokine perturbations | First KG lookup |
| `controls_sample.json` | 65.2 MB | **Optional** — 100 bundled control cells for `k562` and `tahoe` only; nothing for the other 11 decoders | First request for a bundled control cell |
| LM weights + tokenizer | 15.5 GB | Only `TransformersRunner` | By transformers, never by `assets/` |

This is a better outcome than the original framing. The mandatory per-prediction asset is
now **590 kB**, not 65 MB. A caller supplying their own `CellProfile` for a small-molecule
screen downloads under a megabyte; one using a bundled `k562` control downloads ~66 MB; a
genetic screen on bundled cells ~97 MB.

The cost is that **eleven of thirteen decoders ship no control cells**, so using them
requires the caller's own baseline profile — which makes design §9 question 2 (user-supplied
profiles in v1) no longer optional. They are the only way to reach most of the model.

### 4.2 Fetching

```python
# assets/__init__.py
class AssetSource(Protocol):
    repo: str
    revision: str                                   # resolved commit SHA, or a stable id for a local dir
    def path(self, filename: str) -> Path: ...      # local path to the original file; raises AssetNotFoundError

def default_source() -> AssetSource: ...            # HubSource(DEFAULT_REPO, DEFAULT_REVISION), honouring env overrides
def warm(decoders: Sequence[str] | None = None, *, kg: bool = True, source: AssetSource | None = None) -> None: ...
```

- `HubSource` calls `hf_hub_download(repo, filename, revision=...)` per file. It never calls `snapshot_download`, so the 15 GB of weights cannot be pulled by accident.
- `DEFAULT_REVISION` is a full 40-character commit SHA baked into each kit release. The preamble constant, prompt formats and registry are all facts about one checkpoint; a floating `main` would let Google change the repo underneath a kit version that still claims to be correct. Users override with `HubSource(revision=...)` or `CELLGEMMA_KIT_REVISION`; doing so emits a one-time warning that the kit's format tables were validated against a different revision. The brief records the short hash `6212145`; the full SHA must be captured before release.
- With a full commit SHA and the file already in the HF cache, `hf_hub_download` resolves locally without a network call; `HF_HUB_OFFLINE=1` is respected and turns a cache miss into `AssetNotFoundError` with the exact filename. [unverified against the currently released `huggingface_hub`; this is long-standing behaviour but is cheap to confirm in the integration test.]
- `LocalDirSource(path)` serves the same filenames from a directory. Tests use it with a tiny synthetic repo; it also covers air-gapped machines.
- `warm()` exists so a GPU box or CI image can pre-fetch and pre-transcode in a build step rather than on the first request.

### 4.3 Derived artifacts (the transcode)

Original files stay in the HF cache untouched. Derived, random-access artifacts live in the kit's own cache:

```
${CELLGEMMA_KIT_CACHE:-${XDG_CACHE_HOME:-~/.cache}/cellgemma-kit}/
  <repo-slug>/<revision>/v<SCHEMA>/
    kg.sqlite
    controls/<dataset>/genes.txt          one uppercase symbol per line, dataset order
    controls/<dataset>/cells.npy          float32, shape (n_cells, n_genes), opened with mmap_mode="r"
    manifest.json                         source file sizes + etags, schema version, kit version
```

- **KG sentences → sqlite** (`kg(symbol TEXT PRIMARY KEY, sentence TEXT NOT NULL) WITHOUT ROWID`), opened read-only with `mode=ro&immutable=1`. One gene lookup is a B-tree probe instead of a 30 MB parse. `KGStore.sentence(gene)`, `KGStore.__contains__`, `KGStore.symbols()`.
- **Controls → per-dataset `genes.txt` + `cells.npy`.** A matrix belongs in an array file, not in sqlite rows. Loading a context memory-maps one dataset's cells and reads one gene list; other datasets are never touched.
- **`mean_delta_global.json` is not transcoded.** At 590 kB it parses in milliseconds; `load_context` reads it, aligns it to the gene index, and the result is cached in-process.
- **Parquet is rejected** (dependency weight, section 3).
- Transcoding parses the whole 65 MB JSON once with stdlib `json`; expect a few hundred MB of transient memory and a few seconds. That is acceptable as a one-off; a streaming parser is not worth a dependency.
- **Concurrency and atomicity:** build into a sibling temp directory, `os.replace` into place, guarded by a `filelock` lock (already a transitive dependency of `huggingface_hub`). Sixteen workers starting at once produce one transcode and fifteen waits.
- **Invalidation:** keyed by revision and `SCHEMA`; bumping `SCHEMA` in a kit release rebuilds. No TTLs.
- **Transcode-time validation**, each failing with `AssetSchemaError`: every dataset has `genes` and `cells`; every cell's `expression` length equals the gene count; symbols are unique after uppercasing; values finite and non-negative.

`load_context` additionally checks that the decoder name exists as a `decoders/<name>/` directory. (A paragraph here once described a `mean_delta_coverage` report and a 0.99 floor, and a check against the controls file's keys for every decoder. Both were voided by the Task 0 correction in §4.1 and ruling R3 in §9: the gene list *is* the `mean_delta_global.json` key list, so coverage is 1.0 by construction, and only `k562` and `tahoe` have a controls file to compare against.)

---

## 5. Runner design

### 5.1 The contract

A runner does one thing: wrapped prompt strings in, raw text plus a finish reason out. It knows nothing about genes, decoders or perturbations. Stage 2 is never a runner's job.

All runners must guarantee, and prove at construction time (`RunnerPreflightError` otherwise):

1. The wrapped prompt tokenises with exactly one BOS, at position 0.
2. `<turn|>` is a single known token and is a stop condition alongside EOS.
3. The canary `+TP53 -MYC` tokenises to **exactly 4** tokens — evidence that the gene-extended vocabulary is the one actually loaded.

   Measured against `tokenizer.json` at the pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`: `['+', 'TP53', '▁-', 'MYC']`. The vocabulary holds 282240 tokens against stock Gemma 3's 262144, and every gene symbol sits in the added range (`TP53` 278352, `MYC` 277135, `EGFR` 272125, `BRCA1` 280167) while `+` (236862) and `▁-` (753) are ordinary stock tokens. On a stock vocabulary `TP53` and `MYC` each split into two or more pieces, putting the canary at six or more — so a `<= 6` bound would pass the very vocabulary this check exists to reject, and the test must be equality. Re-measure if `DEFAULT_REVISION` moves.
4. No chat template, system prompt or thinking token is applied by the runner or the server.

And per request: `prompt_tokens + max_new_tokens <= 16384`, else `ContextOverflowError` before generation. Truncation is reported through `finish_reason="length"`, never hidden.

### 5.2 `TransformersRunner` — the reference path

```python
class TransformersRunner:
    def __init__(self, repo: str = DEFAULT_REPO, *, revision: str = DEFAULT_REVISION,
                 device_map: str | dict = "auto", dtype: str = "bfloat16", batch_size: int = 1) -> None: ...
    def generate(self, wrapped_prompts: Sequence[str], config: GenerationConfig) -> list[RawGeneration]: ...
```

Follows the card: `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, device_map="auto")`, tokenise with `add_special_tokens=False`, `eos_token_id=[eos, <turn|> id]`, `pad_token_id=tokenizer.pad_token_id` [brief, card-summary]. Batching uses left padding. Seeding uses `transformers.set_seed`, which is process-global — documented, and the reason `seed` lives on `GenerationConfig` rather than per request. Decoding strips the prompt tokens and special tokens.

Not promised: that this works on MPS. BF16 support on MPS and a ~16 GB footprint on a unified-memory Mac are both [unverified]; the runner will not special-case MPS in v1.

### 5.3 `OpenAICompatRunner` — the served path

```
 Mac / worker (base + [http])                         rented GPU
┌────────────────────────────────────────┐           ┌──────────────────────────────┐
│ build_prompt ─► Prompt.wrapped ────────┼─ POST ───►│ stock `vllm serve <repo>`    │
│                                        │ /v1/completions  (no custom code)        │
│ parse_response ◄── text, finish_reason ┼───────────│                              │
│ decode (NumPy ExpressionDecoder)       │           └──────────────────────────────┘
└────────────────────────────────────────┘
```

**Stage 2 runs in the client.** The decoder is twelve kilobytes of MLP; shipping it to the server would mean a custom server image for no benefit. The server stays a completely stock text-completion endpoint, which is exactly what the Hub's generic vLLM/SGLang snippets already stand up.

```python
class OpenAICompatRunner:
    def __init__(self, base_url: str, *, model: str, api_key: str | None = None,
                 max_concurrency: int = 8, timeout_s: float = 600.0, max_retries: int = 2,
                 preflight: bool = True) -> None: ...
    def generate(self, wrapped_prompts: Sequence[str], config: GenerationConfig) -> list[RawGeneration]: ...
    async def agenerate(self, wrapped_prompts: Sequence[str], config: GenerationConfig) -> list[RawGeneration]: ...
```

- Uses `/v1/completions` (raw prompt), **never** `/v1/chat/completions` — the chat endpoint would apply a template on top of the hand-built wrapper.
- Request: `prompt`, `max_tokens`, `temperature` (0 when `do_sample=False`), `seed`, `stop: ["<turn|>"]`, and the vLLM extension `add_special_tokens: false` because the wrapper already contains `<bos>`.
- Preflight calls `/v1/models` (served model id matches) and the server's tokenize endpoint to prove guarantees 1–3 above. If the server has no tokenize endpoint, preflight fails closed unless `preflight=False` is passed explicitly, in which case predictions are stamped `prompt_validated=False`.
- One request per prompt with bounded concurrency; the server does the batching. Retries only on connection errors and 5xx, never on a successful-but-odd completion.
- The client cannot prove which weights revision the server loaded. Provenance records the kit's revision and the server's reported model id, and the docs say so.

Unverified and decisive: **whether vLLM or SGLang can load this architecture at all** (Gemma 4 E4B with per-layer embeddings, hybrid attention) and whether `add_special_tokens` and the tokenize endpoint behave as assumed on the versions that do. The Hub snippets are boilerplate and prove nothing [brief]. v1 targets vLLM only; SGLang is "should work, untested".

### 5.4 `FakeRunner`

```python
class FakeRunner:
    def __init__(self, responder: Callable[[str], RawGeneration] | Sequence[RawGeneration]) -> None: ...
    calls: list[tuple[str, GenerationConfig]]
```

Public, in the base install, so the screening runner's own tests can drive the full pipeline with scripted outputs.

---

## 6. Validation strategy

The failure this kit exists to prevent is a well-formed call that yields a plausible, wrong gene list. So the rule is: **strict by default, every relaxation is explicit and is recorded on the result.**

**`strict` applies to response parsing only, and `build_prompt` takes no such flag.** Every
refusal in §6.1 guards against a prompt the model would answer confidently and wrongly, so
none of them is safe to relax; a `strict=False` parameter there would be accepted and
ignored, which is itself the failure this kit exists to prevent. A caller who wants to
bypass a prompt-level refusal uses `RawPerturbation`, which is explicit and is recorded as
`validated=False` on the result. `CellGemma(strict=...)` therefore reaches `parse_response`
and nothing else.

### 6.1 Refused before generation

| Check | Error |
|---|---|
| Decoder name not in registry (with nearest matches) | `UnknownDecoderError` |
| Perturbation modality not in `spec.modalities`; for a `Combination`, any part's modality | `DecoderModalityError` |
| Genetic/cytokine gene has no KG sentence. **Never** falls back to the bare symbol. | `MissingKGSentenceError` |
| Gene symbol not uppercase-normalisable, or not in the KG store | `UnknownGeneError` / `MissingKGSentenceError` |
| Small molecule: empty name; SMILES empty, containing whitespace, or with unbalanced brackets/parentheses; concentration not a positive decimal; unit outside the allowlist | `PerturbationFormatError` |
| Any free-text field containing a newline, `Source:`, `Target:`, `Mean Global prediction:`, or a turn/BOS token string | `PerturbationFormatError` |
| Combination with fewer than two parts or nested combinations | `PerturbationFormatError` |
| Profile has NaN/inf/negative values, or is not aligned to `ctx.genes` (fingerprint) | `ProfileError` / `ContextMismatchError` |
| Profile looks like raw counts (all values integral and max above ~20) | `ProfileError` |
| Profile coverage below `min_coverage`, or fewer than 200 genes above zero | `ProfileError` |
| Token budget exceeded (checked by the runner, which has a tokenizer) | `ContextOverflowError` |

SMILES checks are syntactic sanity only; the base install does not depend on RDKit and does not claim chemical validity. The unit allowlist starts as `{"uM"}` because that is the only unit the card demonstrates; which units appeared in training is **not known**.

Warned, not refused (via `warnings.warn` with a `CellGemmaKitWarning` subclass): `n_source_genes < 1000`; `origin == "user"` profiles (a reminder that normalisation must match the decoder's dataset); a non-default revision.

Deliberately **not** validated: whether the gene being knocked down is expressed in the baseline, whether a drug is in any training set, whether the result is biologically sensible. The kit guards the format, not the science.

### 6.2 Structural guards on the prompt itself

- `PREAMBLE` is a constant copied byte-for-byte from the card at the pinned revision, with `PREAMBLE_SHA256` beside it; a unit test recomputes the hash, so an editor "fixing" a quote mark fails CI.
- `build_prompt` is the only public constructor of `Prompt`. After assembly it re-parses its own output and asserts: exactly one each of `Source:`, `Mean Global prediction:`, `Target: `; correct order; both gene sentences contain only symbols from `ctx.genes`, at most 1000, no repeats; body ends with `Target: `.
- Golden tests pin whole prompts (section 7).
- `RawPerturbation` skips the perturbation-specific checks but not the structural ones, and sets `validated=False`, which flows to `Provenance.prompt_validated`.

> **Withdrawn in Task 11 — the measurement this paragraph asked for came back against it.**
> The original text proposed a stable descending sort with ties broken by gene index, so
> prompts would be reproducible across NumPy versions, and called it "a deliberate, tiny
> deviation" whose effect the golden test would measure. It measured it:
>
> ```
> k562:  100/100 cells where the two orderings differ
> tahoe: 100/100 cells where the two orderings differ
> ```
>
> **Every single real cell.** Expression vectors are full of repeated small values, so ties
> at the top-1000 boundary are ubiquitous rather than rare. The deviation would have changed
> the `Source:` line of every prompt the library ever built, and none of them would have
> matched what Google's code produces.
>
> `ranked_gene_sentence` therefore uses the card's `np.argsort(v)[::-1]` verbatim. Tie order
> is NumPy's and is formally unspecified: it matches on numpy 2.5.5 arm64 and is unverified
> on other builds or architectures. That residual risk is real but strictly smaller than
> being wrong everywhere by construction, and the 200-cell `prompt_sentence` network test is
> the tripwire — it compares against Google's own precomputed strings, so a NumPy change in
> tie order fails it loudly.
>
> The lesson generalises: "reproducible across versions" sounded like a free improvement and
> was a rewrite of the thing we were trying to reproduce.
>
> **How exposed is the residual?** Measured during Task 11's review. `np.argsort` with the
> default kind is not stable, and NumPy 2.x dispatches 32-bit argsort to x86-simd-sort on
> AVX2/AVX-512, which may order ties differently from arm64:
>
> ```
> default-vs-stable argsort differs in 100/100 cells, both datasets
> ~5,500 tied values per k562 cell, ~7,300 per tahoe cell
> ```
>
> Roughly a third of expressed genes are tied, so tie order is not a corner case — it is
> most of the ranking. **But there is a real cross-platform oracle, and it passes.** The
> bundled control cells ship a `prompt_sentence` field that Google generated, and the
> 200-cell network test asserts our ranking reproduces it exactly. That is our NumPy on
> this architecture agreeing with whatever produced Google's strings, on 200 real cells —
> positive evidence rather than proof, and far better than the goldens alone, which were
> captured by running the card's code on this same machine and so cannot speak to
> portability at all.
>
> **The action is CI, not code.** The 200-cell test must run on x86 as well as arm64;
> it is the tripwire and it currently runs only on whichever host invokes `-m network`.
> Carried into the CI note for Task 18.

### 6.3 Caught after generation

| Condition | Strict behaviour |
|---|---|
| `finish_reason == "length"` | `TruncatedOutputError` (the list was cut mid-ranking; `n_up`/`n_down` are decoder inputs, so a truncated list decodes wrongly, not just incompletely) |
| Zero valid calls | `SuspiciousOutputError` |
| `kept_fraction < 0.5` | `SuspiciousOutputError` — the model is emitting genes outside this dataset, the usual symptom of a wrong decoder or a broken prompt |
| Unknown / malformed / duplicate / sign-conflict tokens below those thresholds | kept in `ParseReport`, never silently discarded |

With `strict=False` these become warnings and the `Prediction` is still returned with the full `ParseReport`. The card's own snippet drops unknown genes silently and lets a duplicate's last occurrence win [card-summary]; the kit keeps the **first** occurrence (earlier rank is the stronger call) and reports the rest. That is a second deliberate deviation; decoder parity tests use duplicate-free inputs so it does not affect them.

### 6.4 What the kit says about confidence

Nothing numeric. The brief notes margins over the mean-shift baseline range from large to inside the error bars depending on the benchmark. `Prediction` exposes `baseline` alongside `expression` so callers can always see how much of the answer is just the mean shift, and the docs carry the research-use-only statement. No confidence score is invented.

---

## 7. Testing strategy (no local GPU)

Four tiers. Tiers 1–2 are the default `pytest` run and need neither network nor torch.

**Tier 1 — pure logic on a synthetic repo.** `tests/fixtures/mini_repo/` is a hand-made directory shaped like the real repo: two decoders (one small-molecule, one genetic), ~30 genes, three control cells, six KG sentences, random decoder weights with the real key layout. Served through `LocalDirSource`. Covers the registry, asset transcode (including corrupt-input and concurrent-build cases), `GeneIndex`, `CellProfile` validation, every perturbation renderer, `build_prompt` structure, `parse_response` (with `hypothesis` generating token soup: property = never raises in non-strict mode, report counts always sum to `n_tokens`), `featurize`, `decode`, `Prediction.to_dict` round-trip, and the AnnData adapter.

**Tier 2 — golden fixtures captured once from the real repo.** These need the ~97 MB of JSON assets but **no model weights and no GPU**, so they can be generated on the Mac:

- *Prompt goldens.* Run the card's own prompt-building code (copied into a throwaway capture script, not into the package) for a small matrix — at minimum `k562` + MYC knockdown and `tahoe` + the card's Panobinostat example, control cell 0 — and commit the resulting prompt strings. The kit's `build_prompt` must reproduce them byte-for-byte. This is the single most valuable test in the project: it is the only thing standing between a typo and a silent wrong answer.
- *Decoder parity.* Run the card's torch `ExpressionDecoder` with the real `k562` weights on a handful of fixed synthetic ranked lists; commit inputs and outputs as `.npy`. The NumPy port must match within 1e-5. The real 12 kB weights file can be vendored into the test fixtures (Apache 2.0, with attribution) so this runs offline.
- A capture script regenerates both when `DEFAULT_REVISION` moves; a diff in the goldens is then a reviewed event rather than a surprise.

**Tier 3 — integration, marked `network`.** Real `HubSource` against the pinned revision: all 13 registry names exist as decoder directories and every decoder's config loads (the controls-file keys exist for `k562` and `tahoe` only; coverage is 1.0 by construction, ruling R3); offline re-run succeeds from cache. Run on demand and on a schedule, not per commit.

**Runner tests without hardware.**
- `OpenAICompatRunner`: an in-process mock transport asserts the exact request body (endpoint, `add_special_tokens: false`, stop, seed), exercises preflight pass/fail, retry-on-5xx, no-retry-on-200, concurrency bound, and `finish_reason` mapping.
- `TransformersRunner`: unit-tested with `torch`/`transformers` objects replaced by stubs — asserts `add_special_tokens=False`, the two stop ids, prompt stripping, left padding. An optional CI job with CPU torch runs it against a tiny random causal LM to prove the real `generate` call signature.
- Pipeline tests use `FakeRunner` end to end, including `predict_many` ordering, validate-all-before-generate, and `on_error="return"`.

**Tier 4 — GPU smoke, manual, marked `gpu`.** One script, run on a rented GPU before each release, roughly an hour of machine time: (a) card's reference `predict` versus the kit with `do_sample=False`, same prompt, expect identical text and expression within tolerance; (b) the same through a live `vllm serve`, which is also the experiment that answers whether vLLM supports the model; (c) record peak memory and tokens/sec, since the card gives no hardware guidance. Results get written into the repo's docs as the kit's stated support matrix.

---

## 8. Non-goals for v1

- A scanpy-style `pp`/`tl`/`pl` namespace or in-place AnnData mutation (the adapter is the whole AnnData story).
- A screening runner: job queues, sharding, resumability, result stores. The kit provides `predict_many` and JSON-safe results; orchestration is the next project.
- A web UI or HTTP service of its own.
- Training or fine-tuning decoders for new assays, or any LM fine-tuning.
- Quantisation, GGUF/MLX conversion, or any promise of local Mac inference.
- A custom inference server or a server-side stage 2.
- Gene alias resolution (synonyms, Ensembl IDs, mouse orthologs). Input must already be current uppercase HGNC symbols; the adapter lets you name the `var` column that holds them and nothing more.
- Chemistry: SMILES canonicalisation, name→SMILES lookup, RDKit.
- Aggregating multiple stochastic samples into a consensus prediction, and any confidence or uncertainty score.
- A CLI beyond, at most, `python -m cellgemma_kit.assets` calling `warm()`.
- Plotting, differential-expression statistics, enrichment analysis.
- Async for the local runner; streaming generation.
- SGLang as a tested target.

---

## 9. Open questions for Sam

Most consequential first. Each has the default this design assumes if unanswered.

1. **Is the goal a foundation for your screening runner, or a package for computational biologists to adopt?** This is the audience call. *Default: the former → A + adapter.* If the latter, the scverse facade and docs written for biologists move into v1 and the timeline roughly doubles.

2. **Do user-supplied baseline profiles ship in v1, or only the bundled control cells?** Bundled controls are guaranteed to match each decoder's normalisation. A user's own cells are the scientifically interesting case, but the kit cannot verify they were normalised the way the decoder's dataset was, and the card does not publish the per-dataset recipe. *Default: ship both, with user profiles validated heuristically, warned on, and stamped `control_origin="user"`.* The conservative alternative is bundled-only in v1.

3. **Where does the GPU come from, and is roughly an hour of rented time available before implementation is finalised?** Two design assumptions can only be settled on hardware: whether vLLM loads this architecture, and what the memory footprint is. *Default: build `TransformersRunner` first as the card-blessed reference, `OpenAICompatRunner` second, and treat the smoke run as a gate before calling the served path supported.*

4. **Will this be published (PyPI, public repo)?** Affects vendoring the real `k562` weights into test fixtures (permitted under Apache 2.0, but a choice), the "unofficial, not affiliated with Google" wording a name containing "CellGemma" needs, and how much documentation counts as done. *Default: private repo, built to be publishable.*

5. **Are the three deliberate deviations from the card's snippet acceptable?** (a) Stable tie-breaking in gene ranking; (b) first-occurrence-wins for duplicate output genes, where the card's fancy-index assignment silently lets the *last* win; (c) treating a dataset gene missing from `mean_delta_global.json` as zero and raising below 0.99 coverage, where the card raises `KeyError` on the first one. *Default: yes to all three, with the golden test reporting whether tie-breaking ever changes a real prompt.*

   > **Resolved — only (b) survives.** Sam approved all three. Two were then withdrawn on
   > evidence rather than opinion:
   >
   > - **(a) withdrawn in Task 11.** The golden test did the job it was asked to do and
   >   reported that stable tie-breaking changes the `Source:` line of **200 of 200** real
   >   cells. See §6.2. The card's `np.argsort(v)[::-1]` is used verbatim.
   > - **(c) deleted in Task 0 (ruling R3).** Once the gene list was found to *be* the
   >   `mean_delta_global.json` key list, a gene could not be absent from it, so the
   >   coverage concept and its floor were unreachable by construction.
   >
   > **(b) stands**, and is the one place the kit deliberately behaves better than the card:
   > an earlier rank is the stronger call, so keeping the first occurrence of a duplicated
   > gene is right where the card's last-wins is an accident of `numpy` fancy indexing.
   >
   > **(d) added in Task 12 — sign conflicts.** The implementer found a fourth divergence
   > the design had not noticed it was specifying. When the model emits a gene with *both*
   > signs, the card builds every up row and then every down row, so at
   > `residual_vec[idxs] = deltas` the **down** call always wins. The kit keeps the
   > **first emission**, whichever sign that is.
   >
   > Kept, for consistency rather than parity: a caller told "the first occurrence wins"
   > should not need a footnote saying "except when the signs differ, in which case the
   > down one wins regardless of order". The card's behaviour here is an artefact of loop
   > order, not a decision. The divergence is tightly bounded — Task 12 verified that
   > `decoder_n_up` and `decoder_n_down` still match the card exactly, so every decoder
   > *feature* is identical and only the residual value at one gene differs, in the
   > pathological case where the model contradicts itself. `ParseReport.sign_conflicts`
   > names the gene, so it is never silent.

**`finish_reason` is required, changed in Task 12.** It originally defaulted to `"stop"`.
A default that means "not truncated" silently disables a *fatal* guard for any caller who
forgets to forward the runner's value — and truncation is fatal here rather than merely
lossy, because a cut-off list has wrong `n_up`/`n_down`, which are decoder features, so
**every** decoded value is wrong and not just the missing tail. A parameter whose default
quietly turns off a correctness check is the shape this library exists to eliminate.
There are few call sites; making each one state what it knows costs nothing.

**`RankedResponse` carries invariants and emits its own feature rows.** Two API-boundary
hazards found in Task 12's review, both closed by removing the choice rather than
documenting it:

- `len(response.up)` is **not** the decoder's `n_up`, and nothing stopped a caller using
  it. `RankedResponse.decoder_features()` now returns `(is_up, rank, n_up, n_down)` per
  call, so a consumer never picks a count. Task 13 appends
  `TASK_MEAN_GLOBAL_RESIDUAL` to reach the 12-wide row.

  > **This is mitigation, not removal — stated plainly because the difference matters.**
  > `up` and `down` stay public and still have a `len()`. Removal was considered and
  > rejected: they are genuinely useful for inspecting a result ("which genes went up?"),
  > and the alternatives are worse — turning them into methods only moves the trap to
  > `len(r.up())`, and a collection type without `__len__` is hostile for no gain.
  >
  > The real guard is downstream and must not be skipped: **Task 13 carries a mandatory
  > parity test of its full feature matrix against the card's, on `+MYC +MYC +EGFR`**,
  > the case where `len(up)` is 2 and `n_up` is 3. That test fails if a consumer picks
  > the wrong count; a docstring does not.
  >
  > **And Task 13 must scatter by `(direction, rank)`, never by row position.** Because
  > duplicate rows are dropped, `decoder_features()` is *shorter* than the card's matrix —
  > 3 rows against 4 for `+MYC +MYC +EGFR -TP53` — so row *i* here is not row *i* there.
  > Task 12's parity test already encodes the correct mapping; reuse it rather than
  > re-deriving it.
- `RankedResponse` was freely constructible with inconsistent values — ranks past their
  counts, `n_calls` disagreeing with `len(calls)`. `__post_init__` now refuses those, so
  accidental inconsistency is impossible (forgery is not the threat model).

**Correction to the counts property.** The design and brief said the `ParseReport` counts
sum to `n_tokens` over four buckets. They do not: `sign_conflicts` is a fifth bucket and
the identity is false without it — `"+MYC -MYC"` is the smallest counterexample. Task 12
tested the five-bucket sum over arbitrary token soup with `hypothesis`.

**A field-naming hazard worth keeping.** `len(response.up)` is **not** the `n_up` the
decoder wants. Duplicates and sign-conflicted tokens are dropped from `calls` but still
take a rank and still count toward the card's `len(up)`. `ParseReport` therefore exposes
`decoder_n_up` / `decoder_n_down` separately, and Task 13 must use those. Verified:

```
'+MYC +MYC +EGFR'  card n_up=3  decoder_n_up=3  len(r.up)=2   EGFR keeps rank 2
```

---

## 10. Verify against the real repo before writing code

The raw `README.md` has since been read as text, which resolves much of this table. **Status column updated.** What
remains needs the real JSON files, a GPU, or is unanswerable from published material. The half-day spike is still
worth doing but is now mostly about the JSON files, not the card.

| # | Item | Current belief | Status |
|---|---|---|---|
| 1 | Decoder count | **13.** | ✅ Verified (tree API, and the card's own decoder list sums to 13) |
| 2 | Source of the dataset gene list | `controls_sample.json[<dataset>]["genes"]`, uppercased; expression index-aligned to it. **Not** from `mean_delta_global.json` keys. | ✅ Verified in raw card |
| 3 | `controls_sample.json` has a key for all 13 decoder names | Assumed; card demonstrates `tahoe` and `k562` only | ❌ Needs the file — spike item |
| 4 | Full 40-char SHA for `DEFAULT_REVISION` | Short hash `6212145` only | ❌ To capture |
| 5 | Preamble text, exact bytes | **Now reproduced verbatim in section 2.2** | ✅ Verified |
| 6 | Exact separators in body assembly | Three `\n\n`, then a single `\n` before `Target: ` | ✅ Verified |
| 7 | Cytokine format | **The KG sentence alone** — it already begins with the symbol. See below. | ⚠️ Well-evidenced but unprovable; no golden exists for cytokine |
| 8 | Clinical format | Plain-text treatment name, **no label prefix** | ⚠️ Confirmed in prose; no worked example |
| 9 | Combination separator | Each part in full, one after another; a dual knockdown is two `Gene knockdown:` entries in a row | ⚠️ Confirmed in prose; literal separator still assumed newline |
| 10 | `norman` prompt prefix | Card confirms Norman is CRISPR **activation** yet documents only `Gene knockdown:`. The tension is real, not a misreading. | ❌ Genuinely open — ask Google or test empirically |
| 11 | `parse` / `dong` / `tisch` — cytokine vs clinical | **`parse` and `dong` are cytokine; `tisch` is clinical** | ✅ Verified from the Training Dataset section |
| 12 | The 8-wide one-hot | `[0.0] * 7 + [1.0]`, the "mean_global residual task". Eight tasks; we always use the last. Constant. | ✅ Verified |
| 13 | Decoder layer order and activation | `bn0` is inside `self.mlp`; hidden activations are **ReLU**; the ELU-like part is the output transform only | ✅ Verified |
| 14 | Do all 13 decoder configs share `input_dim: 12`? | Only `k562` read (`{"input_dim": 12, "hidden_dims": [32,32,32]}`). The 12 = 4 + 8 one-hot decomposition makes a shared value very likely. | ❌ Needs the files — spike item |
| 15 | Dataset genes absent from `mean_delta_global.json` | **Corrected:** the card does `mean_deltas[g] for g in genes`, a direct index — so it raises `KeyError`. Assuming zero is a *third* deliberate deviation, not a gap-fill. | ⚠️ Card behaviour known; our deviation needs Sam's sign-off (see open question 5) |
| 16 | Control cell count per dataset; stored already normalised | Card consumes `cell["expression"]` as-is | ⚠️ Usage confirmed; counts need the file |
| 17 | Per-dataset normalisation recipe (scale factor) | **Partly answered in Task 8 — measured, not published.** Each dataset is normalised to a *fixed, dataset-specific* library size, not to CP10k or CPM. See below. | ⚠️ Measured for the two decoders with controls; unknowable for the other eleven |
| 18 | Concentration units seen in training | Only `uM` demonstrated | ❌ Unchanged |
| 19 | vLLM/SGLang support; `add_special_tokens` and tokenize-endpoint behaviour | Assumed for vLLM | ❌ Needs GPU — the one item that could force a redesign |
| 20 | `hf_hub_download` offline behaviour at a full-SHA revision | Long-standing behaviour | ❌ Cheap to confirm in the integration test |
| 21 | MPS viability | No claim made | ❌ Unchanged |

### Row 17 in detail — the normalisation scale, measured during Task 8

Summing `expm1` over every bundled control cell gives an exactly constant library size
per dataset, with zero variance across all 100 cells:

| Dataset | Library size | Max `log1p` value |
|---|---|---|
| `k562` | **12,142** | 6.66 |
| `tahoe` | **1,543** | 3.34 |

So each dataset was library-size normalised to a **fixed, dataset-specific target** — not
CP10k (9.21 max) and not CPM (13.82 max). The values are not round numbers, which is what
`scanpy.pp.normalize_total(target_sum=None)` produces: it normalises to the *median*
library size of the source data. That is almost certainly the recipe.

**Why this matters, and where it does not.** Scale is irrelevant to stage 1 and decisive
for stage 2:

- The prompt's `Source:` and `Mean Global prediction:` lines are **ranked gene lists**, and
  ranking is invariant under any monotonic rescaling. A profile normalised to the wrong
  target still produces a byte-identical prompt.
- `ExpressionDecoder` takes the baseline expression value as a **numeric feature**. A
  mis-scaled profile therefore yields wrong decoded expression and LFC while the prompt
  that produced it was perfectly correct — a silent error of exactly the kind this
  library exists to prevent, and one no prompt-level test can catch.

**Consequences for later tasks:**

- **Task 13 / 18:** `profile_from_anndata(counts=True)` must normalise to the *decoder's*
  target, not a convention of its own. For `k562` and `tahoe` that target is discoverable
  at runtime — sum `expm1` over any bundled control. For the other eleven decoders it is
  not discoverable at all, and those are precisely the decoders that *require* a
  user-supplied profile. Document the limitation rather than guessing a number.
- **Task 8:** this confirms the raw-count ceiling. The largest real value is 6.66, so a
  ceiling of 15 has roughly an order of magnitude of headroom while still rejecting
  unlogged CP10k data.

### Row 7 in detail — the cytokine format, and what the KG sentences actually look like

The card says to "write IFN-γ as `IFNG` plus its sentence", which reads as concatenation.
Inspecting the real `kg_sentences.json` shows why it probably is not:

```
IFNG: 'IFNG\nIFNG functional IFNGR1\nIFNG functional IFNGR2\nIFNG function…'
TNF:  'TNF\nTNF functional TNFRSF1A\nTNF functional NFKB1\nTNF functional …'
IL6:  'IL6\nIL6 functional IL2\nIL6 functional IL6R\nIL6 functional IL6ST\n…'
```

Two things neither the card nor the brief mentioned. **The sentence's first line *is* the
bare symbol**, so literal concatenation yields `IFNG\nIFNG\nIFNG functional …` with the
symbol duplicated. And **KG sentences are multi-line**, which is why the prompt body
contains newlines inside the perturbation section and why `build_prompt`'s structural
re-parse cannot simply split on `\n`.

The kit therefore renders the sentence alone. The card's wording most plausibly means
"use the symbol form `IFNG` rather than the display name IFN-γ, and its sentence" — not
string concatenation. This is **evidence, not proof**: no cytokine golden exists, the
preprint has no worked example, and the two decoders affected are `parse` and `dong`.
It is one line to flip if a cytokine golden ever becomes available, and Task 19's GPU run
is the natural place to test both forms against the model.

Also noted from the raw card, not previously flagged: the YAML frontmatter declares `base_model: google/gemma-4-E4B-it`
(the instruction-tuned checkpoint) while the body prose links the base `gemma-4-E4B`. Nothing in this design depends on
which is right, but it is a discrepancy in Google's own card and worth not being surprised by.

Remaining blast radius: row 3 or 14 failing changes `assets/` and `decoder.py` loading, not the API. Rows 7–10 change
renderer strings only. Row 19 failing would remove the served path's "stock server" property and is the one item that
could force a redesign of section 5.3.

---

## Approaches considered

**A — thin functional core.** Chosen as the base. Matches the known consumer, keeps the client torch-free, and every stage is unit-testable offline. Its weakness — nothing for the person holding an `.h5ad` — is covered by the adapter.

**B — scverse-native.** Rejected. The in-place `tl` idiom has no natural slot for *(baseline × perturbation)* outputs; per-cell calls misrepresent a model trained on pseudobulk; a hard anndata dependency is baggage for the consumer that is known to exist; and it serves a user who is, today, hypothetical.

**C — A underneath, B-shaped facade on top.** The brief's prior recommendation. Rejected *for v1* as specified, kept as a possible v2. The core is identical to what is proposed here; the difference is that C commits to a second public namespace now. The facade's main promise ("already know where everything lives") is weakest exactly where this model is unusual, so it would need as much explanation as the plain API. It can be layered on later without touching the core.

**A + boundary adapter (chosen).** C's reach for the AnnData user at a fraction of the surface: two functions, one of which returns a new AnnData in the way the field's perturbation tools already do.

**Sub-decisions with a real alternative:**

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Stage 2 implementation | NumPy port | Reuse the card's torch module | Removes torch from every client; makes the served path trivial. Cost: a parity test, which is cheap. |
| Served stage 2 location | Client | Custom server wrapping LM + decoder | Stock server, no image to maintain; decoder is 12 kB. |
| KG storage | sqlite | Parquet; in-memory dict | Stdlib, random access, no 30 MB parse per process. |
| Controls storage | per-dataset `.npy` + `genes.txt` | sqlite; parquet | It is a matrix; mmap gives one-dataset access for free. |
| Revision | Pinned SHA per kit release | Track `main` | The kit's correctness claims are about one checkpoint. |
| Strictness | Raise by default | Warn by default | The whole point is that the default path cannot silently produce a wrong list. |
| Decoder choice | Caller must name it | Auto-select from perturbation | Picking a cell line is a scientific decision. |
| Served endpoint | `/v1/completions` | `/v1/chat/completions` | Chat would re-template a hand-built wrapper. |
| `[http]` extra contents | `httpx2` only | the `vllm` package | `vllm` is a Linux/CUDA server and is not needed by a client. |
