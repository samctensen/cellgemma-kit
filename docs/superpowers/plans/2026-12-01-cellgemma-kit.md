# cellgemma-kit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python library that owns CellGemma's prompt construction, decoder management, and output parsing, so a caller cannot silently produce a plausible-but-wrong gene list.

**Architecture:** A pure functional core — typed values in, typed values out, no torch and no anndata — with runners behind extras and a two-function AnnData adapter at the boundary. Stage 2 (the 12 kB ExpressionDecoder MLP) is ported to NumPy so a complete prediction against a remote GPU needs only the base install plus `httpx2`, and the GPU runs a stock completion server with no custom code.

**Tech Stack:** Python ≥ 3.11, NumPy, `huggingface_hub`, `safetensors`, sqlite (stdlib). Optional: `httpx2`, `torch`/`transformers`/`accelerate`, `anndata`. Tests: `pytest`, `hypothesis`.

**Spec:** [`docs/superpowers/specs/2026-12-01-cellgemma-kit-design.md`](../specs/2026-12-01-cellgemma-kit-design.md), approved 2026-12-01. The brief it was written from is [`2026-12-01-cellgemma-kit-brief.md`](../specs/2026-12-01-cellgemma-kit-brief.md) alongside it. Executors read the design doc with this plan; every `§` reference below points into it.

## Global Constraints

Every task's requirements implicitly include these.

- Python `>= 3.11`. `src/` layout. Distribution name `cellgemma-kit`, import name `cellgemma_kit`, ships `py.typed`.
- Base dependencies are **exactly** `numpy`, `huggingface_hub`, `safetensors`, `filelock`. Extras: `[http]` = `httpx2`; `[torch]` = `torch`, `transformers`, `accelerate`; `[anndata]` = `anndata`; `[all]` = all three.

  > **`filelock` added during Task 6.** It was already present transitively via
  > `huggingface_hub`, and the cache's cross-process build lock imports it directly.
  > Declaring what you import is the same lesson the `httpx2` episode taught: a transitive
  > dependency is someone else's choice and can change without notice. This widens the
  > original "exactly three" constraint by one, deliberately — it adds no new install,
  > only an honest declaration.

  > **`httpx2`, not `httpx` — corrected during Task 5.** `huggingface_hub` 2.5.0 requires
  > `httpx2` (2.17.0, by httpx's own author, at `github.com/pydantic/httpx2`), and plain
  > `httpx` is not installed at all. The base install therefore already carries an HTTP
  > client; declaring `[http] = ["httpx"]` would pull in a *second*, different one. An
  > automated scan flagged `import httpx2` as a typosquat — it is not, and the scan's
  > suggested fix had the direction backwards.
  >
  > **`pyproject.toml` still reads `http = ["httpx"]` and `all = [..., "httpx", ...]`.**
  > This is inert until someone installs the extra, so it was left rather than patched
  > mid-task. **Task 16 must fix both lines** when it builds the HTTP runner, and import
  > `httpx2`.
- Explicitly rejected from the base install: `pyarrow`, `pandas`, `platformdirs`, `pydantic`, `rdkit`.
- `import cellgemma_kit` must never import `torch`, `transformers`, `httpx2` or `anndata`. Task 1 adds the test that enforces this; it must keep passing.
- Heavy-dependency modules import their dependency inside the module and raise `MissingExtraError` naming the extra when it is absent.
- `DEFAULT_REVISION` is a full 40-character commit SHA, never `main`.
- Never call `snapshot_download` — per-file `hf_hub_download` only, so the 15.5 GB of weights cannot be pulled by accident.
- `TOP_K = 1000`. `CONTEXT_TOKENS = 16384`.
- `strict=True` is the default everywhere it appears. Every relaxation is explicit and is recorded on the result.
- Concentration is `Decimal | str`, never `float`.
- All public API fully typed; `pyright` clean; `ruff` clean.
- Attribution: Apache 2.0, and the README states the project is unofficial and not affiliated with Google.
- Prompt-affecting constants (`PREAMBLE`, separators, `TOP_K`) are facts about one checkpoint. Changing `DEFAULT_REVISION` requires regenerating goldens (Task 0's capture script).

## Review Focus

Five input classes the design implies but whose tests no task would otherwise write. Each line's test is added to the owning task, in that task's step style.

1. **A `float` concentration.** The type hint says `Decimal | str`; Python does not enforce it. `SmallMolecule("X", smiles="C", concentration=0.1)` would render `0.1`, but `Decimal(0.1)`-class values render as `0.30000000000000004`. Expected: `TypeError` at construction, not a silently wrong prompt. → **Task 3.**
2. **Non-ASCII in a free-text field.** Drug and treatment names really do contain `γ`, en-dashes and Greek letters (`IFN-γ`, `TGF-β`). The design forbids newlines and label strings but says nothing about these. Expected: allowed and passed through unchanged, with a test pinning that they survive prompt assembly byte-for-byte. → **Task 3** (field rule) and **Task 11** (round-trip).
3. **Case-colliding duplicate symbols in a user mapping.** `CellProfile.from_mapping({"Myc": 1.0, "MYC": 5.0}, ...)` normalises both to `MYC`. Dict iteration order silently picks one. Expected: `ProfileError` naming the colliding symbol. → **Task 8.**
4. **`predict_many([])` and other degenerate batches.** An empty request list, and a batch where every request fails with `on_error="return"`. Expected: `[]` and a list of `PredictionFailure` respectively — never a crash, never a call to the runner. → **Task 15.**
5. **A `Combination` mixing modalities.** Drug plus knockdown has no decoder that accepts both, so `decoders_for` returns empty and `build_prompt` must reject. Expected: `DecoderModalityError` whose message names both modalities and says no decoder accepts the combination — not an empty-candidate list the caller has to interpret. → **Task 4** (`decoders_for`) and **Task 11** (rejection).

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Packaging, extras, tool config |
| `src/cellgemma_kit/constants.py` | `DEFAULT_REPO`, `DEFAULT_REVISION`, `PREAMBLE`, `PREAMBLE_SHA256`, `TOP_K`, `CONTEXT_TOKENS`, chat-wrapper pieces, `TASK_MEAN_GLOBAL_RESIDUAL` |
| `src/cellgemma_kit/errors.py` | Exception hierarchy (design §2.3) and `CellGemmaKitWarning` |
| `src/cellgemma_kit/genes.py` | `GeneIndex`, `normalize_symbol` |
| `src/cellgemma_kit/perturbations.py` | The six perturbation types, `Modality`, `modalities_of` |
| `src/cellgemma_kit/registry.py` | `DecoderSpec`, `DECODERS` (13), `get_decoder`, `decoders_for` |
| `src/cellgemma_kit/assets/__init__.py` | `AssetSource` protocol, `default_source`, `warm` |
| `src/cellgemma_kit/assets/hub.py` | `HubSource` |
| `src/cellgemma_kit/assets/local.py` | `LocalDirSource` |
| `src/cellgemma_kit/assets/cache.py` | Derived-artifact cache dir, locking, manifest |
| `src/cellgemma_kit/assets/kg.py` | `KGStore` (sqlite transcode + lookup) |
| `src/cellgemma_kit/assets/controls.py` | `ControlStore` (`.npy` + `genes.txt` transcode) |
| `src/cellgemma_kit/profile.py` | `CellProfile` |
| `src/cellgemma_kit/decoder.py` | `DecoderConfig`, `ExpressionDecoder` (NumPy), `featurize`, `decode` |
| `src/cellgemma_kit/context.py` | `DecoderContext`, `load_context` |
| `src/cellgemma_kit/prompt.py` | `Prompt`, `build_prompt`, `render_perturbation`, `ranked_gene_sentence`, `wrap_chat` |
| `src/cellgemma_kit/parse.py` | `GeneCall`, `ParseReport`, `RankedResponse`, `parse_response` |
| `src/cellgemma_kit/prediction.py` | `Prediction`, `Provenance` |
| `src/cellgemma_kit/runners/__init__.py` | `Runner` protocol, `GenerationConfig`, `RawGeneration` |
| `src/cellgemma_kit/runners/fake.py` | `FakeRunner` |
| `src/cellgemma_kit/runners/http.py` | `OpenAICompatRunner` |
| `src/cellgemma_kit/runners/transformers.py` | `TransformersRunner` |
| `src/cellgemma_kit/pipeline.py` | `CellGemma`, `PredictionRequest`, `PredictionFailure` |
| `src/cellgemma_kit/anndata.py` | `profile_from_anndata`, `predictions_to_anndata` |
| `scripts/capture_fixtures.py` | Throwaway-ish capture tool; regenerates goldens when `DEFAULT_REVISION` moves |
| `tests/fixtures/mini_repo/` | Synthetic repo-shaped directory for offline tests |

---

## Task 0: Verification spike and fixture capture

Not TDD-shaped — this is the investigation the design's §10 calls for. Everything after it depends on facts this task pins down. It needs network and a CPU `torch` install in a throwaway venv (not a project dependency).

**Files:**
- Create: `scripts/capture_fixtures.py`
- Create: `docs/verification-2026-12-01.md`
- Create: `tests/fixtures/golden/` (prompts, decoder parity arrays)

- [ ] **Step 1: Resolve and record the full revision SHA**

Run: `curl -sS https://huggingface.co/api/models/google/cellgemma-e4b | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])"`
Expected: a 40-character hex string beginning `6212145`. Record it in `docs/verification-2026-12-01.md`. This becomes `DEFAULT_REVISION` in Task 1.

- [ ] **Step 2: Confirm §10 row 3 — controls keys**

Download `controls_sample.json` and assert its top-level keys are exactly the 13 decoder names: `dong, emeraldbay, hepg2, jurkat, k562, l1000, norman, parse, rpe1, sciplex, tahoe, tisch, vcc`. Record per dataset: gene count, cell count, min/max expression, and whether `len(cell["expression"]) == len(genes)` for every cell.
Expected: 13 keys. **If a key is missing, stop and report** — `registry.py` and §4.1 change.

- [ ] **Step 3: Confirm §10 row 14 — decoder configs**

Download all 13 `decoders/<name>/config.json` and record `input_dim` and `hidden_dims` for each. Also record the state-dict key names from one `model.safetensors`.
Expected: `input_dim == 12` and `hidden_dims == [32, 32, 32]` for all 13. Any deviation is a finding, not a blocker — `DecoderConfig` already carries both.

- [ ] **Step 4: Record `mean_delta_global` coverage per decoder**

For each decoder, compute the fraction of that dataset's genes present in `mean_delta_global.json`.
Expected: 1.0 for all. Below 1.0 anywhere, record the value — it decides whether Task 10's 0.99 coverage floor is right, and it is the live case behind deviation (c) in §9 question 5.

- [ ] **Step 5: Capture prompt goldens**

In a throwaway venv, run the model card's own prompt-building code (copied into `scripts/capture_fixtures.py`, **not** into the package) for: `k562` + MYC knockdown, `tahoe` + the card's Panobinostat example, both at `cell_idx=0`; plus `tahoe` + Panobinostat at `cell_idx=1`. Write each prompt body to `tests/fixtures/golden/prompt_<case>.txt` verbatim.
Expected: three files. These are the single most valuable artifact in the project — Task 11 must reproduce them byte-for-byte.

- [ ] **Step 6: Capture decoder parity goldens**

With CPU torch and the real `k562` weights, run the card's `ExpressionDecoder` over three fixed synthetic ranked lists (10, 200 and 0 genes) and save inputs and outputs as `.npy` in `tests/fixtures/golden/`. Vendor the 12 kB `decoders/k562/model.safetensors` into the fixtures with an Apache 2.0 attribution note so Task 9 runs offline.

- [ ] **Step 7: Attempt to settle rows 7–10**

Search the preprint (`https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf`) and the `gemma.ai` model card for a worked cytokine, clinical or combination prompt, and for any CRISPR-activation label used with `norman`.
Expected: likely nothing. Record what was searched and what was found, so the renderer assumptions in Task 11 are documented as assumptions rather than rediscovered later.

- [ ] **Step 8: Write up and commit**

`docs/verification-2026-12-01.md` records every row of design §10 with its outcome. Any row that contradicts the design gets flagged in the write-up for Sam before the affected task starts.

```bash
git add scripts/capture_fixtures.py docs/verification-2026-12-01.md tests/fixtures/golden
git commit -m "chore: verify model card facts and capture goldens"
```

---

## Task 1: Package scaffold, errors, constants

**Files:**
- Create: `pyproject.toml`, `src/cellgemma_kit/__init__.py`, `src/cellgemma_kit/py.typed`, `src/cellgemma_kit/errors.py`, `src/cellgemma_kit/constants.py`
- Test: `tests/test_constants.py`, `tests/test_import_weight.py`

**Interfaces:**
- Consumes: the SHA from Task 0 Step 1.
- Produces: the full exception hierarchy of design §2.3; `DEFAULT_REPO: str`, `DEFAULT_REVISION: str`, `PREAMBLE: str`, `PREAMBLE_SHA256: str`, `TOP_K: int = 1000`, `CONTEXT_TOKENS: int = 16384`, `TURN_PREFIX: str`, `TURN_SUFFIX: str`, `TASK_MEAN_GLOBAL_RESIDUAL: tuple[float, ...]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_constants.py
def test_preamble_hash_pins_exact_bytes():
    assert hashlib.sha256(PREAMBLE.encode()).hexdigest() == PREAMBLE_SHA256

def test_preamble_opens_with_card_wording():
    assert PREAMBLE.startswith("Examine how the single-cell sample, captured in 'Source:', responds")

def test_default_revision_is_a_full_sha():
    assert len(DEFAULT_REVISION) == 40 and all(c in "0123456789abcdef" for c in DEFAULT_REVISION)

def test_task_one_hot_is_seven_zeros_then_one():
    assert TASK_MEAN_GLOBAL_RESIDUAL == (0.0,) * 7 + (1.0,)

# tests/test_import_weight.py
def test_importing_package_pulls_no_heavy_dependency():
    code = "import sys, cellgemma_kit; print([m for m in ('torch','transformers','httpx2','anndata') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/ -v`
Expected: FAIL — `cellgemma_kit` not importable.

- [ ] **Step 3: Write `pyproject.toml`**

Hatchling backend, `src/` layout, `requires-python = ">=3.11"`, the exact base dependencies and extras from Global Constraints, `[tool.ruff]` and `[tool.pyright]` in strict mode, `[tool.pytest.ini_options]` registering the `network` and `gpu` markers.

- [ ] **Step 4: Write `errors.py`**

The hierarchy exactly as design §2.3 draws it, rooted at `CellGemmaKitError`. Plus `CellGemmaKitWarning(UserWarning)`. `GenerationError` carries `retryable: bool`. `MissingExtraError(extra: str)` renders a message naming the `pip install 'cellgemma-kit[<extra>]'` command.

**Added by Task 0 ruling R2:** `AssetError` gains a sibling `NoBundledControlsError`, raised when a caller asks for a bundled control cell from one of the eleven decoders that ship none.

- [ ] **Step 5: Write `constants.py`**

`PREAMBLE` copied byte-for-byte from design §2.2. `PREAMBLE_SHA256` is the hash of that string — compute it once and paste it; do not compute it at import time, or the test proves nothing. `DEFAULT_REVISION` from Task 0.

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/ -v && ruff check . && pyright`
Expected: PASS, clean.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml src tests
git commit -m "feat: package scaffold, error hierarchy, pinned constants"
```

---

## Task 2: `GeneIndex`

**Files:**
- Create: `src/cellgemma_kit/genes.py`
- Test: `tests/test_genes.py`

**Interfaces:**
- Produces: `normalize_symbol(symbol: str) -> str`; `GeneIndex` frozen dataclass with `symbols: tuple[str, ...]`, `__len__`, `__contains__`, `get(symbol) -> int | None`, `position(symbol) -> int`, `fingerprint: str`, and `GeneIndex.from_symbols(symbols: Iterable[str]) -> GeneIndex`.

- [ ] **Step 1: Write the failing tests**

```python
def test_normalize_strips_and_uppercases():
    assert normalize_symbol("  myc\n") == "MYC"

def test_position_round_trips_and_get_returns_none_for_unknown():
    idx = GeneIndex.from_symbols(["TP53", "MYC"])
    assert idx.position("myc") == 1 and idx.get("NOPE") is None

def test_position_raises_for_unknown():
    with pytest.raises(UnknownGeneError):
        GeneIndex.from_symbols(["TP53"]).position("MYC")

def test_from_symbols_rejects_duplicates_after_normalisation():
    with pytest.raises(ValidationError, match="MYC"):
        GeneIndex.from_symbols(["MYC", "Myc"])

def test_fingerprint_is_order_sensitive_and_stable():
    a, b = GeneIndex.from_symbols(["A", "B"]), GeneIndex.from_symbols(["B", "A"])
    assert a.fingerprint != b.fingerprint
    assert a.fingerprint == GeneIndex.from_symbols(["a", "b"]).fingerprint
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_genes.py -v`
Expected: FAIL — `genes` module not found.

- [ ] **Step 3: Implement `genes.py`**

`fingerprint` is `sha256("\n".join(symbols))[:16]`, computed once in `__post_init__` and stored, since it is read on every prompt build and decode. Lookup is backed by a `dict[str, int]` built in `__post_init__`, not a linear scan.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_genes.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/genes.py tests/test_genes.py
git commit -m "feat: GeneIndex with stable fingerprint"
```

---

## Task 3: Perturbation types

**Files:**
- Create: `src/cellgemma_kit/perturbations.py`
- Test: `tests/test_perturbations.py`

**Interfaces:**
- Produces: `Modality = Literal["small_molecule", "genetic", "cytokine", "clinical"]`; frozen dataclasses `SmallMolecule(name, smiles, concentration, unit="uM")`, `GeneKnockdown(gene)`, `GeneActivation(gene)`, `Cytokine(gene)`, `Clinical(treatment)`, `Combination(parts)`, `RawPerturbation(text, modality)`; the `Perturbation` union; `modalities_of(p: Perturbation) -> frozenset[Modality]`.

**`GeneActivation` added by Task 0 ruling R4.** Task 0 settled design §10 row 10 from the preprint: the `norman` decoder's dataset is CRISPR *activation* and uses the label `Gene activation:`. `GeneActivation` is shaped exactly like `GeneKnockdown` — one normalised gene symbol, modality `genetic`, KG sentence resolved at render time — and differs only in the label Task 11 renders. Add a test that `modalities_of(GeneActivation("MYC")) == frozenset({"genetic"})`.

Field-level validation lives in `__post_init__` (fail at construction). Modality-versus-decoder and KG-sentence checks belong to `build_prompt` (Task 11), because they need a context.

- [ ] **Step 1: Write the failing tests**

```python
def test_small_molecule_rejects_float_concentration():          # Review Focus 1
    with pytest.raises(TypeError, match="Decimal"):
        SmallMolecule("Panobinostat", smiles="CC", concentration=0.5)

def test_small_molecule_accepts_decimal_and_str():
    assert SmallMolecule("P", smiles="CC", concentration=Decimal("0.5")).concentration == Decimal("0.5")

@pytest.mark.parametrize("field", ["name", "smiles"])
def test_newline_in_any_field_is_rejected(field):
    with pytest.raises(PerturbationFormatError):
        SmallMolecule(**{"name": "P", "smiles": "CC", "concentration": "0.5", field: "a\nb"})

@pytest.mark.parametrize("bad", ["Source:", "Target:", "Mean Global prediction:", "<bos>", "<turn|>"])
def test_reserved_markers_are_rejected_anywhere_in_a_field(bad):
    with pytest.raises(PerturbationFormatError):
        Clinical(treatment=f"pembrolizumab {bad}")

def test_non_ascii_names_are_allowed_unchanged():               # Review Focus 2
    assert Clinical(treatment="IFN-γ therapy").treatment == "IFN-γ therapy"
    assert SmallMolecule("TGF-β inhibitor", smiles="CC", concentration="1").name == "TGF-β inhibitor"

def test_smiles_must_have_balanced_brackets_and_no_whitespace():
    with pytest.raises(PerturbationFormatError):
        SmallMolecule("P", smiles="C(C", concentration="1")

def test_unit_outside_allowlist_is_rejected():
    with pytest.raises(PerturbationFormatError, match="uM"):
        SmallMolecule("P", smiles="CC", concentration="1", unit="molar")

def test_combination_requires_two_parts_and_forbids_nesting():
    with pytest.raises(PerturbationFormatError):
        Combination((GeneKnockdown("MYC"),))

def test_modalities_of_combination_is_the_union():              # Review Focus 5 input
    combo = Combination((GeneKnockdown("MYC"), SmallMolecule("P", smiles="CC", concentration="1")))
    assert modalities_of(combo) == frozenset({"genetic", "small_molecule"})
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_perturbations.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `perturbations.py`**

The reserved-marker and newline checks are one shared helper applied to every free-text field. SMILES validation is syntactic only — non-empty, no whitespace, balanced `()` and `[]` — and the docstring says the kit makes no claim about chemical validity. The unit allowlist is the module-level `ALLOWED_UNITS = frozenset({"uM"})`, with a comment that this is the only unit the card demonstrates (design §10 row 18). Gene symbols are stored normalised via `normalize_symbol`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_perturbations.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/perturbations.py tests/test_perturbations.py
git commit -m "feat: perturbation types with construction-time validation"
```

---

## Task 4: Decoder registry

**Files:**
- Create: `src/cellgemma_kit/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: `Modality`, `Perturbation`, `modalities_of` from Task 3.
- Produces: `DecoderSpec(name, modalities, keyed_by, card_alias, description, has_bundled_controls, genetic_label)`; `DECODERS: Mapping[str, DecoderSpec]`; `get_decoder(name) -> DecoderSpec`; `decoders_for(perturbation) -> tuple[DecoderSpec, ...]`.

**Two fields added by Task 0 rulings**, both verified against the real repo:
- `has_bundled_controls: bool` — **true for `k562` and `tahoe` only.** `controls_sample.json` ships 100 control cells for those two datasets and nothing for the other eleven (ruling R2).
- `genetic_label: Literal["knockdown", "activation"] | None` — `"activation"` for `norman`, `"knockdown"` for `hepg2`, `jurkat`, `k562`, `rpe1`, `vcc`, `None` for the seven non-genetic decoders (ruling R4).

Add tests: exactly `{"k562", "tahoe"}` have `has_bundled_controls`; `norman` is the only decoder with `genetic_label == "activation"`; every decoder whose modalities include `genetic` has a non-`None` `genetic_label`, and no other decoder does.

- [ ] **Step 1: Write the failing tests**

```python
def test_registry_has_the_thirteen_decoders():
    assert set(DECODERS) == {"dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000",
                             "norman", "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc"}

def test_cell_line_decoders_carry_the_card_alias():
    for name in ("hepg2", "jurkat", "k562", "rpe1"):
        assert DECODERS[name].keyed_by == "cell_line" and DECODERS[name].card_alias == "nadig/replogle"

def test_cytokine_and_clinical_split():
    assert DECODERS["parse"].modalities == DECODERS["dong"].modalities == frozenset({"cytokine"})
    assert DECODERS["tisch"].modalities == frozenset({"clinical"})

def test_unknown_decoder_error_suggests_close_matches():
    with pytest.raises(UnknownDecoderError, match="k562"):
        get_decoder("k526")

def test_decoders_for_genetic_returns_all_six_and_never_auto_picks():
    names = {s.name for s in decoders_for(GeneKnockdown("MYC"))}
    assert names == {"hepg2", "jurkat", "k562", "rpe1", "vcc", "norman"}

def test_decoders_for_mixed_combination_is_empty():              # Review Focus 5
    combo = Combination((GeneKnockdown("MYC"), SmallMolecule("P", smiles="CC", concentration="1")))
    assert decoders_for(combo) == ()
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_registry.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `registry.py`**

Contents exactly as the table in design §2.2. `get_decoder` uses `difflib.get_close_matches` for the suggestion. `decoders_for` returns every spec whose `modalities` is a superset of `modalities_of(perturbation)` — which is what makes a mixed `Combination` return `()` rather than an arbitrary pick.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_registry.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/registry.py tests/test_registry.py
git commit -m "feat: decoder registry with modality gating"
```

---

## Task 5: Asset sources and the mini repo fixture

**Files:**
- Create: `src/cellgemma_kit/assets/__init__.py`, `src/cellgemma_kit/assets/hub.py`, `src/cellgemma_kit/assets/local.py`
- Create: `tests/fixtures/mini_repo/` and `tests/conftest.py`
- Test: `tests/test_assets_source.py`

**Interfaces:**
- Produces: `AssetSource` protocol with `repo: str`, `revision: str`, `path(filename: str) -> Path`; `HubSource(repo=DEFAULT_REPO, revision=DEFAULT_REVISION)`; `LocalDirSource(path: Path, revision: str = "local")`; `default_source() -> AssetSource`. A `mini_source` pytest fixture every later test uses.

The mini repo mirrors the real layout. **Built in Task 5; its actual shape, which later tasks must use, is:**

| Decoder | Modality | Controls | `mean_delta` keys | Gene panel |
|---|---|---|---|---|
| `k562` | genetic | 3 cells | 30, all uppercase | `MINI_GENES` (30) |
| `tahoe` | small molecule | 3 cells | 30, all mixed-case | `MINI_GENES` (30) |
| `sciplex` | small molecule | **none** | 24, all mixed-case | a reversed 24-gene subset |

Real registry names are used rather than invented ones, because the registry rejects
unknown decoders and `has_bundled_controls` must agree with it — and it does: `k562` and
`tahoe` have controls in both, `sciplex` in neither.

Three deliberate asymmetries, each making a later requirement testable that a uniform
fixture would hide: `sciplex` has **no controls** (so Task 10's `NoBundledControlsError`
has something to fire on); `tahoe` and `sciplex` have **mixed-case** `mean_delta` keys
while `k562` does not (Task 10 must uppercase, and a naive implementation passes if every
fixture decoder is already uppercase); and `sciplex`'s **panel differs** from the others,
so any task assuming one global gene list breaks loudly. Use
`MINI_DECODER_GENES[decoder]`, never `MINI_GENES`, for per-decoder work.

Constants exported from `tests/mini_repo.py`: `MINI_DECODERS`, `MINI_DATASETS`,
`MINI_GENES`, `MINI_DECODER_GENES`, `MINI_MIXED_CASE_DECODERS`,
`MINI_DECODERS_WITHOUT_CONTROLS`. `corrupt_mini_repo(tmp_path, kind)` ships 13 kinds,
raises `ValueError` on an unknown kind and `RuntimeError` if a kind changes nothing.

- [ ] **Step 1: Write the failing tests**

```python
def test_local_source_resolves_a_known_file(mini_source):
    assert mini_source.path("controls_sample.json").is_file()

def test_local_source_raises_asset_not_found_naming_the_file(mini_source):
    with pytest.raises(AssetNotFoundError, match="nope.json"):
        mini_source.path("nope.json")

def test_local_source_refuses_traversal(mini_source):
    with pytest.raises(AssetNotFoundError):
        mini_source.path("../../etc/passwd")

def test_default_source_honours_env_overrides(monkeypatch):
    monkeypatch.setenv("CELLGEMMA_KIT_REVISION", "0" * 40)
    assert default_source().revision == "0" * 40

def test_hub_source_warns_on_non_default_revision(recwarn):
    HubSource(revision="1" * 40)
    assert any(issubclass(w.category, CellGemmaKitWarning) for w in recwarn)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_assets_source.py -v`
Expected: FAIL.

- [ ] **Step 3: Build the mini repo fixture**

A generator script under `tests/fixtures/` writes it deterministically from a fixed seed, and the generated tree is committed so tests need no generation step. Record the gene list and dataset names in a module-level constant the tests import, so no test hardcodes them twice.

- [ ] **Step 4: Implement the three source modules**

`HubSource.path` calls `hf_hub_download(self.repo, filename, revision=self.revision)` and translates `EntryNotFoundError` and `LocalEntryNotFoundError` into `AssetNotFoundError` naming the filename. It never calls `snapshot_download`. `LocalDirSource.path` resolves against its root and raises if the result escapes it. `default_source` reads `CELLGEMMA_KIT_REPO` and `CELLGEMMA_KIT_REVISION`, and the non-default-revision warning fires once per process.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_assets_source.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/cellgemma_kit/assets tests/fixtures tests/conftest.py tests/test_assets_source.py
git commit -m "feat: asset sources and offline mini-repo fixture"
```

---

## Task 6: Derived-artifact cache and the KG store

**Files:**
- Create: `src/cellgemma_kit/assets/cache.py`, `src/cellgemma_kit/assets/kg.py`
- Test: `tests/test_assets_cache.py`, `tests/test_kg_store.py`

**Interfaces:**
- Consumes: `AssetSource` from Task 5.
- Produces: `cache_dir(source: AssetSource) -> Path`; `build_once(target: Path, build: Callable[[Path], None]) -> Path`; `KGStore.open(source) -> KGStore` with `sentence(gene) -> str`, `__contains__`, `symbols() -> Iterator[str]`; `SCHEMA: int`.

Cache layout and invalidation exactly as design §4.3.

- [ ] **Step 1: Write the failing tests**

```python
def test_cache_path_is_keyed_by_repo_revision_and_schema(mini_source):
    p = cache_dir(mini_source)
    assert mini_source.revision in p.parts and f"v{SCHEMA}" in p.parts

def test_build_once_is_atomic_and_leaves_no_temp_dir(tmp_path):
    def build(d): (d / "x").write_text("ok")
    out = build_once(tmp_path / "target", build)
    assert (out / "x").read_text() == "ok"
    assert not list(tmp_path.glob("*.tmp*"))

def test_build_once_runs_the_builder_exactly_once_under_concurrency(tmp_path):
    calls = []
    def build(d): calls.append(1); (d / "x").write_text("ok")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: build_once(tmp_path / "t", build), range(8)))
    assert len(calls) == 1

def test_failed_build_leaves_no_partial_cache(tmp_path):
    def build(d): (d / "x").write_text("half"); raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        build_once(tmp_path / "t", build)
    assert not (tmp_path / "t").exists()

def test_kg_lookup_round_trips(mini_source):
    assert "MYC" in (kg := KGStore.open(mini_source))
    assert kg.sentence("myc").startswith("MYC")

def test_kg_missing_sentence_raises_and_never_falls_back_to_the_symbol(mini_source):
    with pytest.raises(MissingKGSentenceError, match="ZZZ1"):
        KGStore.open(mini_source).sentence("ZZZ1")

def test_kg_transcode_happens_once(mini_source):
    KGStore.open(mini_source)
    db = cache_dir(mini_source) / "kg.sqlite"
    before = db.stat().st_mtime_ns
    KGStore.open(mini_source)
    assert db.stat().st_mtime_ns == before
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_assets_cache.py tests/test_kg_store.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `cache.py`**

`build_once` builds into a sibling `*.tmp-<pid>` directory, `os.replace`s it into place, and holds a `filelock.FileLock` (already transitive via `huggingface_hub`) for the duration. On exception it removes the temp directory and re-raises. Root is `${CELLGEMMA_KIT_CACHE:-${XDG_CACHE_HOME:-~/.cache}/cellgemma-kit}`. Writes `manifest.json` with source file sizes, schema version and kit version.

- [ ] **Step 4: Implement `kg.py`**

Transcode parses `kg_sentences.json` with stdlib `json` and inserts into `kg(symbol TEXT PRIMARY KEY, sentence TEXT NOT NULL) WITHOUT ROWID` inside one transaction. Reads open the file with `mode=ro&immutable=1` via a URI connection. `sentence` normalises its argument before lookup.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_assets_cache.py tests/test_kg_store.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/cellgemma_kit/assets/cache.py src/cellgemma_kit/assets/kg.py tests
git commit -m "feat: atomic derived-artifact cache and sqlite KG store"
```

---

## Task 7: Controls store

**Files:**
- Create: `src/cellgemma_kit/assets/controls.py`
- Test: `tests/test_controls_store.py`

**Interfaces:**
- Consumes: `cache.build_once`, `AssetSource`, `GeneIndex`.
- Produces: `ControlStore.open(source) -> ControlStore` with `datasets() -> tuple[str, ...]`, `genes(dataset) -> GeneIndex`, `n_cells(dataset) -> int`, `cell(dataset, index) -> NDArray[np.float32]`, `prompt_sentence(dataset, index) -> str`.

**Scope corrected by Task 0 rulings R1, R2 and R6.** The original plan assumed this store was the gene-list source for all 13 decoders. It is not:

- `controls_sample.json` contains **only `k562` and `tahoe`**, 100 control cells each, so `datasets()` returns exactly those two. This store is about *control cells*, not gene lists.
- **The gene list for every decoder comes from `decoders/<name>/mean_delta_global.json` key order** — that belongs to Task 10, not here. Verified: for both k562 and tahoe the mean_delta key set *and order* match this file's `genes` array exactly.
- `genes(dataset)` therefore survives only for the two bundled datasets, and exists so Task 10 can **cross-validate** that the mean_delta key order agrees with it. That check is the only evidence we have that ruling R1 holds, so it must not be dropped.
- Each cell carries a third field, `prompt_sentence` — a precomputed `Source:` string. Expose it via `prompt_sentence(dataset, index)`; Task 11 asserts `ranked_gene_sentence` reproduces it for all 200 cells.
- This file is now an **optional** asset: it is fetched only when a bundled control cell or its gene list is actually requested. A caller supplying their own `CellProfile` never downloads 65 MB.

Adjust the tests accordingly: `datasets()` is `("k562", "tahoe")` against the real file, the mini-repo fixture keeps two datasets so the offline tests are unchanged in shape, and add a test that `prompt_sentence` round-trips as a non-empty space-separated symbol string.

- [ ] **Step 1: Write the failing tests**

```python
def test_datasets_and_gene_index(mini_source):
    cs = ControlStore.open(mini_source)
    assert set(cs.datasets()) == set(MINI_DATASETS)
    assert len(cs.genes("k562")) == len(MINI_GENES)

def test_cell_vector_is_aligned_and_float32(mini_source):
    cs = ControlStore.open(mini_source)
    assert cs.cell("k562", 0).shape == (len(cs.genes("k562")),)
    assert cs.cell("k562", 0).dtype == np.float32

def test_out_of_range_cell_index_raises(mini_source):
    with pytest.raises(IndexError):
        ControlStore.open(mini_source).cell("k562", 999)

def test_cells_are_memory_mapped_not_loaded(mini_source):
    assert isinstance(ControlStore.open(mini_source).cell("k562", 0).base, np.memmap)

@pytest.mark.parametrize("corruption", ["missing_genes_key", "ragged_expression", "duplicate_symbol", "negative_value"])
def test_corrupt_controls_raise_asset_schema_error_naming_the_dataset(tmp_path, corruption):
    with pytest.raises(AssetSchemaError, match="k562"):
        ControlStore.open(corrupt_mini_repo(tmp_path, corruption))
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_controls_store.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `controls.py`**

Transcode writes `controls/<dataset>/genes.txt` (one uppercase symbol per line, dataset order) and `controls/<dataset>/cells.npy` (float32, shape `(n_cells, n_genes)`). Validation at transcode time, each failure raising `AssetSchemaError` naming the dataset and key: `genes` and `cells` present; every cell's `expression` length equals the gene count; symbols unique after uppercasing; all values finite and non-negative. Reads use `np.load(..., mmap_mode="r")`, cached per dataset on the instance.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_controls_store.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/assets/controls.py tests/test_controls_store.py
git commit -m "feat: controls store with mmapped per-dataset arrays"
```

---

## Task 8: `CellProfile`

**Files:**
- Create: `src/cellgemma_kit/profile.py`
- Test: `tests/test_profile.py`

**Interfaces:**
- Consumes: `GeneIndex`.
- Produces: `CellProfile(genes, expression, origin, coverage, label=None)` with `from_mapping(values, genes, *, min_coverage=0.8, label=None)` and `from_vector(expression, symbols, genes, *, min_coverage=0.8, label=None)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_from_mapping_aligns_to_the_index_and_zero_fills(small_index):
    p = CellProfile.from_mapping({"MYC": 2.0}, small_index, min_coverage=0.0)
    assert p.expression[small_index.position("MYC")] == 2.0 and p.expression.sum() == 2.0

def test_from_mapping_rejects_case_colliding_duplicates(small_index):      # Review Focus 3
    with pytest.raises(ProfileError, match="MYC"):
        CellProfile.from_mapping({"Myc": 1.0, "MYC": 5.0}, small_index)

def test_coverage_below_threshold_raises_naming_the_fraction(big_index):
    with pytest.raises(ProfileError, match="0.8"):
        CellProfile.from_mapping({"MYC": 1.0}, big_index, min_coverage=0.8)

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_non_finite_or_negative_values_raise(small_index, bad):
    with pytest.raises(ProfileError):
        CellProfile.from_mapping({"MYC": bad}, small_index, min_coverage=0.0)

def test_values_that_look_like_raw_counts_raise(big_index):
    counts = {g: float(i * 7 % 500) for i, g in enumerate(big_index.symbols)}
    with pytest.raises(ProfileError, match="counts"):
        CellProfile.from_mapping(counts, big_index)

def test_too_few_expressed_genes_raises(big_index):
    with pytest.raises(ProfileError, match="200"):
        CellProfile.from_mapping({g: 1.0 for g in big_index.symbols[:5]}, big_index, min_coverage=0.0)

def test_bundled_origin_skips_the_user_warning(recwarn, small_index):
    CellProfile(small_index, np.ones(len(small_index), np.float32), "bundled_control", 1.0)
    assert not recwarn.list
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_profile.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `profile.py`**

Raw-count heuristic: every value integral **and** max above 20. `coverage` is the fraction of `genes.symbols` the caller supplied a value for, computed before zero-filling. The "fewer than 200 genes above zero" floor is a module constant `MIN_EXPRESSED_GENES = 200`. `origin="user"` emits a `CellGemmaKitWarning` reminding that normalisation must match the decoder's dataset.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_profile.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/profile.py tests/test_profile.py
git commit -m "feat: CellProfile with alignment and normalisation guards"
```

---

## Task 9: `ExpressionDecoder` — NumPy port

**Files:**
- Create: `src/cellgemma_kit/decoder.py` (partial — `DecoderConfig` and `ExpressionDecoder` only)
- Test: `tests/test_expression_decoder.py`

**Interfaces:**
- Consumes: Task 0's parity goldens and the vendored `k562` weights.
- Produces: `DecoderConfig(input_dim, hidden_dims)`; `ExpressionDecoder(config, weights)` with `from_files(config_path, weights_path)` and `__call__(features: NDArray[np.float32], control: NDArray[np.float32]) -> NDArray[np.float32]`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("case", ["n10", "n200", "n0"])
def test_numpy_port_matches_torch_reference(case):
    feats, ctrl, expected = (np.load(GOLDEN / f"decoder_{case}_{n}.npy") for n in ("feats", "ctrl", "out"))
    dec = ExpressionDecoder.from_files(GOLDEN / "k562_config.json", GOLDEN / "k562_model.safetensors")
    np.testing.assert_allclose(dec(feats, ctrl), expected, rtol=0, atol=1e-5)

def test_empty_input_returns_empty_without_error():
    dec = ExpressionDecoder.from_files(GOLDEN / "k562_config.json", GOLDEN / "k562_model.safetensors")
    assert dec(np.zeros((0, 12), np.float32), np.zeros((0,), np.float32)).shape == (0,)

def test_feature_width_mismatch_raises():
    dec = ExpressionDecoder.from_files(GOLDEN / "k562_config.json", GOLDEN / "k562_model.safetensors")
    with pytest.raises(ValidationError, match="12"):
        dec(np.zeros((3, 11), np.float32), np.zeros((3,), np.float32))

def test_large_negative_logit_does_not_overflow():
    dec = ExpressionDecoder.from_files(GOLDEN / "k562_config.json", GOLDEN / "k562_model.safetensors")
    out = dec(np.full((1, 12), -1e6, np.float32), np.array([1e-9], np.float32))
    assert np.isfinite(out).all()
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_expression_decoder.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the port**

Weights load through `safetensors.numpy.load_file` — no torch. Layer order from design §2.2: `BatchNorm1d(input_dim + 1)` first, then `Linear → ReLU` per hidden dim, then a final `Linear(_, 1)`. BatchNorm is eval-mode affine over `running_mean`, `running_var`, `weight`, `bias`, `eps`. The output transform is the one thing the signature does not determine:

```python
eps = 1e-6
ctrl_safe = np.where(x >= 0, control - eps, control + eps)
exp_term = np.minimum(x / ctrl_safe, 88.0)
neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
return np.where(x > 0, x, neg_delta) + eps
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_expression_decoder.py -v`
Expected: PASS, parity within 1e-5.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/decoder.py tests/test_expression_decoder.py
git commit -m "feat: NumPy ExpressionDecoder with torch parity"
```

---

## Task 10: `DecoderContext`

**Files:**
- Create: `src/cellgemma_kit/context.py`
- Test: `tests/test_context.py`

**Interfaces:**
- Consumes: `registry`, `ControlStore`, `ExpressionDecoder`, `CellProfile`, `GeneIndex`.
- Produces: `DecoderContext(spec, repo, revision, genes, mean_delta, decoder, n_controls)` with `control(index=0) -> CellProfile` and `baseline(cell: CellProfile) -> NDArray[np.float32]`; `load_context(decoder: str, *, source: AssetSource | None = None) -> DecoderContext`.

**Reshaped by Task 0 rulings R1, R2, R3 and R5.** Three changes to what this task builds:

1. **`genes` is built from `mean_delta_global.json` key order**, uppercased (R5 — seven of thirteen decoders have mixed-case keys). Not from `controls_sample.json`. One file now yields both the gene index and the mean-shift vector, which is why they cannot disagree.
2. **`mean_delta_coverage` is deleted, along with the `MIN_MEAN_DELTA_COVERAGE` floor** (R3). If the gene list *is* the key list, a gene cannot be missing from it. Design §10 row 15 and approved deviation (c) dissolve with it; the other two deviations stand.
3. **`control(index)` raises `NoBundledControlsError` for the eleven decoders without bundled cells** (R2), naming the decoder and pointing the caller at `CellProfile.from_mapping` and `profile_from_anndata`. `n_controls` is 100 for `k562` and `tahoe`, 0 otherwise.

`load_context` must also **cross-validate where it can**: for a decoder with bundled controls, assert the mean_delta key order equals `ControlStore.genes(dataset)` and raise `AssetSchemaError` if not. This is the only runtime evidence that R1 holds for the other eleven decoders, where no independent gene list exists.

Replace the three coverage tests with: `genes` matches mean_delta key order; mixed-case keys are uppercased; `control(0)` raises `NoBundledControlsError` on a no-controls decoder and returns a `bundled_control` profile on `k562`; the cross-validation raises when a corrupted fixture's two orders disagree.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_context_assembles_genes_mean_delta_and_decoder(mini_source):
    ctx = load_context("k562", source=mini_source)
    assert len(ctx.genes) == len(ctx.mean_delta) and ctx.spec.name == "k562"

def test_baseline_is_clipped_at_zero(mini_source):
    ctx = load_context("k562", source=mini_source)
    assert (ctx.baseline(ctx.control(0)) >= 0).all()

def test_baseline_rejects_a_profile_from_another_dataset(mini_source):
    a, b = load_context("k562", source=mini_source), load_context("tahoe", source=mini_source)
    with pytest.raises(ContextMismatchError):
        a.baseline(b.control(0))

def test_control_returns_a_bundled_origin_profile(mini_source):
    assert load_context("k562", source=mini_source).control(0).origin == "bundled_control"

def test_missing_mean_delta_entries_are_zero_and_recorded(mini_source_sparse_delta):
    ctx = load_context("k562", source=mini_source_sparse_delta)
    assert 0.99 <= ctx.mean_delta_coverage < 1.0

def test_coverage_below_floor_raises(mini_source_very_sparse_delta):
    with pytest.raises(AssetSchemaError, match="coverage"):
        load_context("k562", source=mini_source_very_sparse_delta)

def test_decoder_absent_from_controls_raises(mini_source_missing_controls_key):
    with pytest.raises(AssetSchemaError, match="k562"):
        load_context("k562", source=mini_source_missing_controls_key)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_context.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `context.py`**

`load_context` resolves the spec, opens the `ControlStore`, reads `decoders/<name>/mean_delta_global.json` (no transcode — 590 kB parses in milliseconds) and aligns it to the gene index, uppercasing its keys first. Genes with no entry get 0.0; `mean_delta_coverage` records the fraction present and anything below `MIN_MEAN_DELTA_COVERAGE = 0.99` raises. It also asserts the decoder name exists both as a `decoders/<name>/` directory and as a key in the controls file. `baseline` compares `cell.genes.fingerprint` with its own and raises `ContextMismatchError` on a mismatch.

> **Deviation (c) from design §9 question 5 lives here.** The card does `mean_deltas[g] for g in genes` and raises `KeyError` on the first missing gene. Task 0 Step 4 measures whether this case occurs at all; if coverage is 1.0 everywhere, this branch is dead code that only guards against a future repo change.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_context.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/context.py tests/test_context.py
git commit -m "feat: DecoderContext as the unit of dataset coupling"
```

---

## Task 11: Prompt construction

**Files:**
- Create: `src/cellgemma_kit/prompt.py`
- Test: `tests/test_prompt.py`, `tests/test_prompt_golden.py`

**Interfaces:**
- Consumes: `DecoderContext`, `CellProfile`, `Perturbation`, `KGStore`, constants.
- Produces: `Prompt` (fields per design §2.2); `render_perturbation(p, *, kg) -> str`; `ranked_gene_sentence(values, genes, *, k=TOP_K) -> tuple[str, int]`; `wrap_chat(body) -> str`; `build_prompt(cell, perturbation, ctx, *, kg=None, strict=True) -> Prompt`.

- [ ] **Step 1: Write the failing structural tests**

```python
def test_body_section_order_and_separators(mini_ctx):
    body = build_prompt(mini_ctx.control(0), GeneKnockdown("MYC"), mini_ctx).body
    assert body.startswith(PREAMBLE + "\n\n")
    assert "\n\nSource: " in body and "\n\nMean Global prediction: " in body
    assert body.endswith("\nTarget: ")
    assert body.count("Source:") == 1 and body.count("Target:") == 1

def test_ranked_sentence_is_descending_positive_and_capped():
    v = np.array([0.0, 5.0, 3.0, 9.0], np.float32)
    idx = GeneIndex.from_symbols(["A", "B", "C", "D"])
    assert ranked_gene_sentence(v, idx, k=2) == ("D B", 2)

def test_ranked_sentence_breaks_ties_by_gene_index():
    v = np.array([1.0, 1.0, 1.0], np.float32)
    assert ranked_gene_sentence(v, GeneIndex.from_symbols(["C", "A", "B"]))[0] == "C A B"

def test_source_uses_control_and_mean_global_uses_baseline(mini_ctx):
    p = build_prompt(mini_ctx.control(0), GeneKnockdown("MYC"), mini_ctx)
    src = p.body.split("Source: ")[1].split("\n")[0]
    mgp = p.body.split("Mean Global prediction: ")[1].split("\n")[0]
    assert src != mgp

def test_knockdown_renders_the_kg_sentence_not_the_symbol(mini_ctx):
    body = build_prompt(mini_ctx.control(0), GeneKnockdown("MYC"), mini_ctx).body
    assert body.count("Gene knockdown: ") == 1 and "Gene knockdown: MYC\n" not in body

def test_missing_kg_sentence_refuses_rather_than_falling_back(mini_ctx):
    with pytest.raises(MissingKGSentenceError):
        build_prompt(mini_ctx.control(0), GeneKnockdown("ZZZ1"), mini_ctx)

def test_modality_mismatch_names_both_sides_and_suggests_decoders(mini_ctx_sm):
    with pytest.raises(DecoderModalityError, match="genetic"):
        build_prompt(mini_ctx_sm.control(0), GeneKnockdown("MYC"), mini_ctx_sm)

def test_mixed_combination_is_rejected_with_an_explanation(mini_ctx):   # Review Focus 5
    combo = Combination((GeneKnockdown("MYC"), SmallMolecule("P", smiles="CC", concentration="1")))
    with pytest.raises(DecoderModalityError, match="no decoder"):
        build_prompt(mini_ctx.control(0), combo, mini_ctx)

def test_non_ascii_survives_assembly_byte_for_byte(mini_ctx_clinical):  # Review Focus 2
    body = build_prompt(mini_ctx_clinical.control(0), Clinical("IFN-γ therapy"), mini_ctx_clinical).body
    assert "IFN-γ therapy" in body

def test_raw_perturbation_marks_the_prompt_unvalidated(mini_ctx):
    assert build_prompt(mini_ctx.control(0), RawPerturbation("anything", "genetic"), mini_ctx).validated is False

def test_wrap_chat_matches_the_card_wrapper():
    assert wrap_chat("X") == "<bos><|turn>user\nX<turn|>\n<|turn>model\n"

def test_small_molecule_work_never_opens_the_kg_store(mini_ctx_sm, monkeypatch):
    monkeypatch.setattr(KGStore, "open", lambda *a, **k: pytest.fail("KG opened"))
    build_prompt(mini_ctx_sm.control(0), SmallMolecule("P", smiles="CC", concentration=Decimal("0.5")), mini_ctx_sm)
```

- [ ] **Step 2: Write the golden test**

```python
# tests/test_prompt_golden.py — needs the real ~97 MB assets, marked `network`
@pytest.mark.network
@pytest.mark.parametrize("case", ["k562_myc", "tahoe_panobinostat_cell0", "tahoe_panobinostat_cell1"])
def test_build_prompt_reproduces_the_captured_golden(case):
    assert build_prompt(*golden_inputs(case)).body == (GOLDEN / f"prompt_{case}.txt").read_text()
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/test_prompt.py -v`
Expected: FAIL — module not found.

- [ ] **Step 4: Implement `prompt.py`**

Assembly is the f-string from design §2.2, exactly. `ranked_gene_sentence` sorts descending on value with ties broken by ascending gene index (deviation (a)), filters to strictly positive, then truncates to `k`; it returns the sentence and the count. `render_perturbation` dispatches on type: small molecule emits the three labelled lines; knockdown emits `Gene knockdown: ` plus the KG sentence; **activation emits `Gene activation: ` plus the KG sentence (ruling R4)**; cytokine emits the symbol then its KG sentence; clinical emits the bare treatment name; combination joins rendered parts with `\n`.

**Two additions from Task 0:**

- **Label must agree with the decoder (R4).** `build_prompt` raises `DecoderModalityError` when a `GeneActivation` is paired with a decoder whose `genetic_label` is `"knockdown"`, or a `GeneKnockdown` with `norman`. Both are genetic, so the modality check alone will not catch it. Test both directions.
- **The `prompt_sentence` golden (R6).** Bundled control cells ship a precomputed `Source:` string, and Task 0 confirmed it equals the card's `top_genes()` output. Add a `network`-marked test asserting `ranked_gene_sentence(cell_expression, ctx.genes)[0] == ctx.controls.prompt_sentence(dataset, i)` for **all 200 bundled cells** across `k562` and `tahoe`. This is a much wider net than the three captured prompt goldens and costs nothing — if tie-breaking deviation (a) ever changes a real Source string, 200 cells will find it where 3 might not. `build_prompt` checks modality against `ctx.spec.modalities` before touching the KG store, so a mismatch never pays for a 30 MB download. Afterwards it re-parses its own output and asserts the structural invariants in design §6.2, raising `ValidationError` if any fails.

> Renderer separators for cytokine, clinical and combination are **assumptions** — design §10 rows 7–9, which Task 0 Step 7 tried and likely failed to settle. Each one gets a comment naming the row.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_prompt.py -v` then `pytest tests/test_prompt_golden.py -v -m network`
Expected: PASS. **A golden mismatch blocks the task** — it means the kit and the card disagree about the prompt, which is the exact failure this library exists to prevent.

- [ ] **Step 6: Commit**

```bash
git add src/cellgemma_kit/prompt.py tests/test_prompt.py tests/test_prompt_golden.py
git commit -m "feat: prompt construction with byte-exact goldens"
```

---

## Task 12: Response parsing

**Files:**
- Create: `src/cellgemma_kit/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Consumes: `GeneIndex`.
- Produces: `FinishReason`; `GeneCall(symbol, index, direction, rank)`; `ParseReport` (fields per design §2.2, plus `kept_fraction`); `RankedResponse(raw_text, calls, report)` with `up` and `down`; `parse_response(text, genes, *, finish_reason="stop", strict=True) -> RankedResponse`.

- [ ] **Step 1: Write the failing tests**

```python
def test_signs_split_and_ranks_are_zero_based_within_direction(small_index):
    r = parse_response("+MYC -TP53 +EGFR", small_index)
    assert [(c.symbol, c.direction, c.rank) for c in r.calls] == [("MYC", 1, 0), ("TP53", -1, 0), ("EGFR", 1, 1)]

def test_ranks_are_assigned_after_unknown_genes_are_filtered(small_index):
    r = parse_response("+MYC +NOTAGENE +EGFR", small_index)
    assert [c.rank for c in r.up] == [0, 1] and r.report.unknown == ("NOTAGENE",)

def test_duplicates_keep_the_first_occurrence(small_index):
    r = parse_response("+MYC +MYC", small_index)
    assert len(r.up) == 1 and r.report.duplicates == ("MYC",)

def test_sign_conflict_keeps_the_first_and_records_it(small_index):
    r = parse_response("+MYC -MYC", small_index)
    assert len(r.calls) == 1 and r.calls[0].direction == 1 and r.report.sign_conflicts == ("MYC",)

def test_malformed_tokens_are_recorded_not_dropped_silently(small_index):
    assert parse_response("MYC +TP53", small_index).report.malformed == ("MYC",)

def test_report_counts_always_sum_to_n_tokens(small_index):
    r = parse_response("+MYC MYC +NOTAGENE +MYC", small_index, strict=False)
    rep = r.report
    assert rep.n_calls + len(rep.unknown) + len(rep.malformed) + len(rep.duplicates) == rep.n_tokens

def test_truncated_output_raises_in_strict_mode(small_index):
    with pytest.raises(TruncatedOutputError):
        parse_response("+MYC", small_index, finish_reason="length")

def test_empty_output_raises_suspicious(small_index):
    with pytest.raises(SuspiciousOutputError):
        parse_response("   ", small_index)

def test_low_kept_fraction_raises_suspicious(small_index):
    with pytest.raises(SuspiciousOutputError, match="kept"):
        parse_response("+X1 +X2 +X3 +MYC", small_index)

def test_non_strict_downgrades_every_raise_to_a_warning(small_index, recwarn):
    r = parse_response("+MYC", small_index, finish_reason="length", strict=False)
    assert r.report.truncated and recwarn.list

@given(st.text())
def test_parsing_never_raises_in_non_strict_mode(text, small_index):
    parse_response(text, small_index, strict=False)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_parse.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `parse.py`**

Split on whitespace; classify each token as malformed (no leading `+`/`-`), unknown (well-formed but not in the index), duplicate, sign-conflict, or a kept call. **Filter before enumerating ranks** — this is the ordering subtlety from design §2.2, and the second test above is the one that catches getting it wrong. `kept_fraction` is `n_calls / n_tokens`, zero for empty input. `SUSPICIOUS_KEPT_FRACTION = 0.5`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_parse.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/parse.py tests/test_parse.py
git commit -m "feat: response parsing that reports rather than discards"
```

---

## Task 13: `featurize`, `decode`, `Prediction`

**Files:**
- Modify: `src/cellgemma_kit/decoder.py` (add `featurize`, `decode`)
- Create: `src/cellgemma_kit/prediction.py`
- Test: `tests/test_decode.py`

**Interfaces:**
- Consumes: `RankedResponse`, `Prompt`, `DecoderContext`, `ExpressionDecoder`, `TASK_MEAN_GLOBAL_RESIDUAL`.
- Produces: `featurize(response) -> NDArray[np.float32]`; `decode(response, prompt, ctx) -> Prediction`; `Provenance` and `Prediction` with `top(n=20, *, by="lfc")` and `to_dict(*, arrays=True)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_feature_row_layout_is_is_up_rank_nup_ndown_then_task_one_hot(small_index):
    r = parse_response("+MYC -TP53", small_index, finish_reason="stop")
    f = featurize(r)
    assert f.shape == (2, 12)
    assert list(f[0]) == [1.0, 0.0, 1.0, 1.0] + list(TASK_MEAN_GLOBAL_RESIDUAL)

def test_featurize_passes_the_card_rows_through_where_len_up_and_n_up_differ(small_index):
    # Mandatory parity test. The card emits 3 rows here (MYC@0, MYC@1, EGFR@2) and the
    # kit 2 (MYC@0, EGFR@2), and n_up is 3 in both -- len(r.up) is 2 and is NOT the
    # count the decoder is given. Parity against the card's own loop is already pinned
    # at the decoder_features level in tests/test_parse.py; what this pins is that
    # featurize passes those rows through unchanged and only appends the one-hot.
    r = parse_response("+MYC +MYC +EGFR", small_index, finish_reason="stop")
    assert len(r.up) == 2 and r.report.decoder_n_up == 3
    f = featurize(r)
    assert f.shape == (2, 12) and f.dtype == np.float32
    np.testing.assert_allclose(f[:, :4], [[1.0, 0.0, 3.0, 0.0], [1.0, 2.0, 3.0, 0.0]])
    np.testing.assert_allclose(f[0, 4:], TASK_MEAN_GLOBAL_RESIDUAL)

def test_decode_uses_the_baseline_not_the_raw_control_as_decoder_input(mini_ctx, monkeypatch):
    seen = {}
    monkeypatch.setattr(mini_ctx.decoder, "__call__", lambda f, c: seen.setdefault("ctrl", c) * 0)
    decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx)
    np.testing.assert_allclose(seen["ctrl"], mini_ctx.baseline(mini_ctx.control(0))[[mini_ctx.genes.position("MYC")]])

def test_unlisted_genes_get_zero_residual_so_expression_equals_baseline(mini_ctx):
    pred = decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx)
    others = [i for i in range(len(mini_ctx.genes)) if i != mini_ctx.genes.position("MYC")]
    np.testing.assert_allclose(pred.expression[others], pred.baseline[others])

def test_residual_lands_on_the_called_gene_not_on_the_rows_position(mini_ctx):
    # The kit's matrix is shorter than the card's, so row index != call index in general.
    r = parse_response("+MYC +MYC -TP53", mini_ctx.genes, finish_reason="stop")
    pred = decode(r, a_prompt(mini_ctx), mini_ctx)
    changed = {i for i in range(len(mini_ctx.genes)) if pred.expression[i] != pred.baseline[i]}
    assert changed <= {mini_ctx.genes.position("MYC"), mini_ctx.genes.position("TP53")}

def test_lfc_is_expression_minus_control(mini_ctx):
    pred = decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx)
    np.testing.assert_allclose(pred.lfc, pred.expression - pred.control)

def test_decode_refuses_a_prompt_built_for_another_decoder(mini_ctx, mini_ctx_sm):
    with pytest.raises(ContextMismatchError):
        decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx_sm), mini_ctx)

def test_decode_refuses_a_truncated_response_even_after_a_non_strict_parse(mini_ctx):
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="length", strict=False)
    with pytest.raises(TruncatedGenerationError):
        decode(r, a_prompt(mini_ctx), mini_ctx)

def test_to_dict_round_trips_through_json(mini_ctx):
    pred = decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx)
    assert json.loads(json.dumps(pred.to_dict()))["provenance"]["decoder"] == mini_ctx.spec.name

def test_top_by_lfc_is_sorted_descending_by_absolute_change(mini_ctx):
    pred = decode(parse_response("+MYC -TP53", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx)
    assert [abs(v) for _, v in pred.top(2)] == sorted((abs(v) for _, v in pred.top(2)), reverse=True)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_decode.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `featurize`, `decode` and `prediction.py`**

`featurize` is a thin adapter over `RankedResponse.decoder_features()`, which already emits `(is_up, rank, n_up, n_down)` per kept call in the card's up-then-down order with the card's counts: build the `float32` array from it and append `TASK_MEAN_GLOBAL_RESIDUAL` to every row. It must **not** recompute the counts — `len(response.up)` is not `n_up`, and the whole point of `decoder_features()` is that no consumer picks the wrong one.

`decode` checks `prompt.decoder == ctx.spec.name` and `prompt.genes_fingerprint == ctx.genes.fingerprint` first, then refuses `response.report.truncated` (a non-strict parse lets a truncated response through, and a truncated ranking decodes every value wrongly). It scatters the decoder's output into a zero residual vector **at each call's own gene index**: row `i` of the feature matrix belongs to element `i` of `(*response.up, *response.down)`, so take that call's index. Never assume the matrix is `n_up + n_down` rows long — duplicates are dropped, so it is shorter than the card's whenever the model repeats a gene. Then build `Prediction` with `expression = prompt.baseline + residual` and `lfc = expression - prompt.cell.expression`. `to_dict(arrays=True)` emits lists; `arrays=False` omits the vectors and keeps the report and provenance, for queue payloads.

`decode` takes a keyword-only `provenance: Provenance | None = None` (ruling F4): `None` builds one with `runner="unspecified"` and a default `GenerationConfig`; `CellGemma` passes the real one in Task 15.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_decode.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/decoder.py src/cellgemma_kit/prediction.py tests/test_decode.py
git commit -m "feat: featurize, decode and the Prediction result type"
```

---

## Task 14: Runner protocol and `FakeRunner`

**Files:**
- Create: `src/cellgemma_kit/runners/__init__.py`, `src/cellgemma_kit/runners/fake.py`
- Test: `tests/test_fake_runner.py`

**Interfaces:**
- Produces: `GenerationConfig(max_new_tokens=8192, do_sample=True, temperature=0.7, seed=None)`; `RawGeneration(text, finish_reason, prompt_tokens, completion_tokens)`; `Runner` protocol with `name: str` and `generate(wrapped_prompts, config) -> list[RawGeneration]`; `FakeRunner(responder)` with a `calls` list.

- [ ] **Step 1: Write the failing tests**

```python
def test_generation_config_defaults_match_the_card():
    c = GenerationConfig()
    assert (c.max_new_tokens, c.do_sample, c.temperature) == (8192, True, 0.7)

def test_fake_runner_returns_scripted_responses_in_order():
    r = FakeRunner([RawGeneration("+A", "stop", 1, 1), RawGeneration("+B", "stop", 1, 1)])
    assert [g.text for g in r.generate(["p1", "p2"], GenerationConfig())] == ["+A", "+B"]

def test_fake_runner_records_every_call():
    r = FakeRunner(lambda p: RawGeneration("+A", "stop", 1, 1))
    r.generate(["p1"], GenerationConfig(seed=7))
    assert r.calls == [("p1", GenerationConfig(seed=7))]

def test_fake_runner_raises_when_the_script_runs_out():
    with pytest.raises(IndexError):
        FakeRunner([RawGeneration("+A", "stop", 1, 1)]).generate(["p1", "p2"], GenerationConfig())
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_fake_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement both modules**

`Runner` is a `typing.Protocol` with `runtime_checkable`. `FakeRunner` accepts either a callable or a sequence and is exported from the base install so downstream projects can test against the full pipeline.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fake_runner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/runners tests/test_fake_runner.py
git commit -m "feat: runner protocol and FakeRunner"
```

---

## Task 15: `CellGemma` pipeline

**Files:**
- Create: `src/cellgemma_kit/pipeline.py`
- Modify: `src/cellgemma_kit/__init__.py` (public re-exports per design §2.2)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything from Tasks 2–14.
- Produces: `PredictionRequest(perturbation, decoder, cell=None, control_index=0, tag=None)`; `PredictionFailure(request, error)`; `CellGemma(runner, *, source=None, strict=True)` with `context`, `predict`, `predict_many`.

- [ ] **Step 1: Write the failing tests**

```python
def test_predict_end_to_end_with_a_fake_runner(mini_source):
    cg = CellGemma(FakeRunner([RawGeneration("+MYC", "stop", 1, 1)]), source=mini_source)
    assert cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance.decoder == "k562"

def test_context_is_cached_per_instance(mini_source):
    cg = CellGemma(FakeRunner([]), source=mini_source)
    assert cg.context("k562") is cg.context("k562")

def test_predict_many_validates_every_request_before_generating(mini_source):
    runner = FakeRunner(lambda p: RawGeneration("+MYC", "stop", 1, 1))
    cg = CellGemma(runner, source=mini_source)
    good = PredictionRequest(GeneKnockdown("MYC"), "k562")
    bad = PredictionRequest(GeneKnockdown("ZZZ1"), "k562")
    with pytest.raises(MissingKGSentenceError):
        cg.predict_many([good] * 900 + [bad])
    assert runner.calls == []

def test_predict_many_preserves_input_order(mini_source):
    cg = CellGemma(FakeRunner([RawGeneration(f"+{g}", "stop", 1, 1) for g in ("MYC", "TP53")]), source=mini_source)
    out = cg.predict_many([PredictionRequest(GeneKnockdown(g), "k562", tag=g) for g in ("MYC", "TP53")])
    assert [p.prompt.perturbation.gene for p in out] == ["MYC", "TP53"]

def test_predict_many_with_no_requests_returns_empty_and_never_calls_the_runner(mini_source):   # Review Focus 4
    runner = FakeRunner([])
    assert CellGemma(runner, source=mini_source).predict_many([]) == []
    assert runner.calls == []

def test_on_error_return_yields_failures_not_exceptions(mini_source):                            # Review Focus 4
    cg = CellGemma(FakeRunner([]), source=mini_source)
    out = cg.predict_many([PredictionRequest(GeneKnockdown("ZZZ1"), "k562")], on_error="return")
    assert isinstance(out[0], PredictionFailure) and isinstance(out[0].error, MissingKGSentenceError)

def test_provenance_records_runner_revision_and_validation_state(mini_source):
    cg = CellGemma(FakeRunner([RawGeneration("+MYC", "stop", 1, 1)]), source=mini_source)
    prov = cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance
    assert prov.runner and prov.revision == mini_source.revision and prov.prompt_validated is True
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `pipeline.py` and the public re-exports**

`predict_many` builds and validates every prompt first, then issues one `generate` call with all wrapped prompts, then parses and decodes each. With `on_error="return"` a per-request failure becomes a `PredictionFailure` in the output slot; validation failures are still collected before any generation. `predict` is `predict_many` with one request, unwrapped. The `__init__.py` re-export list is exactly design §2.2 — runners and the AnnData adapter are **not** re-exported.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/ -v && pyright`
Expected: PASS, clean.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/pipeline.py src/cellgemma_kit/__init__.py tests/test_pipeline.py
git commit -m "feat: CellGemma pipeline with validate-all-before-generate"
```

---

## Task 16: `OpenAICompatRunner`

**Files:**
- Create: `src/cellgemma_kit/runners/http.py`
- Test: `tests/test_http_runner.py`

**Interfaces:**
- Produces: `OpenAICompatRunner(base_url, *, model, api_key=None, max_concurrency=8, timeout_s=600.0, max_retries=2, preflight=True)` with `generate` and `agenerate`.

- [ ] **Step 1: Write the failing tests**

Using `httpx2.MockTransport`, no network.

```python
def test_posts_to_completions_never_chat_completions(mock_server):
    runner(mock_server).generate(["<bos>x"], GenerationConfig())
    assert mock_server.last.url.path == "/v1/completions"

def test_request_body_carries_stop_and_add_special_tokens_false(mock_server):
    runner(mock_server).generate(["<bos>x"], GenerationConfig(seed=3))
    body = json.loads(mock_server.last.content)
    assert body["stop"] == ["<turn|>"] and body["add_special_tokens"] is False and body["seed"] == 3

def test_do_sample_false_sends_temperature_zero(mock_server):
    runner(mock_server).generate(["<bos>x"], GenerationConfig(do_sample=False))
    assert json.loads(mock_server.last.content)["temperature"] == 0

def test_finish_reason_length_is_surfaced_not_hidden(mock_server_length):
    assert runner(mock_server_length).generate(["<bos>x"], GenerationConfig())[0].finish_reason == "length"

def test_preflight_fails_when_the_served_model_id_differs(mock_server_wrong_model):
    with pytest.raises(RunnerPreflightError, match="model"):
        OpenAICompatRunner("http://x/v1", model="google/cellgemma-e4b", transport=mock_server_wrong_model)

def test_preflight_fails_closed_without_a_tokenize_endpoint(mock_server_no_tokenize):
    with pytest.raises(RunnerPreflightError):
        OpenAICompatRunner("http://x/v1", model="m", transport=mock_server_no_tokenize)

def test_preflight_disabled_is_allowed_but_marks_prompts_unvalidated(mock_server_no_tokenize):
    assert OpenAICompatRunner("http://x/v1", model="m", preflight=False, transport=mock_server_no_tokenize).validated is False

def test_context_overflow_is_refused_before_the_request(mock_server):
    with pytest.raises(ContextOverflowError):
        runner(mock_server).generate(["x" * 10], GenerationConfig(max_new_tokens=16_385))

def test_retries_on_5xx_but_not_on_a_200(mock_server_flaky):
    runner(mock_server_flaky).generate(["<bos>x"], GenerationConfig())
    assert mock_server_flaky.attempts == 2

def test_concurrency_is_bounded(mock_server_counting):
    runner(mock_server_counting, max_concurrency=2).generate(["<bos>x"] * 10, GenerationConfig())
    assert mock_server_counting.peak_concurrent <= 2
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_http_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `http.py`**

`httpx2` is imported inside the module and absence raises `MissingExtraError("http")`. A `transport` keyword exists for tests only and is documented as such. Preflight calls `/v1/models` and the server's tokenize endpoint to prove design §5.1 guarantees 1–3; failure raises unless `preflight=False`, which sets `validated = False` so `Provenance.prompt_validated` records it. One request per prompt under an `asyncio.Semaphore`; retries only on connection errors and 5xx.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_http_runner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/runners/http.py tests/test_http_runner.py
git commit -m "feat: OpenAI-compatible runner against a stock completion server"
```

---

## Task 17: `TransformersRunner`

**Files:**
- Create: `src/cellgemma_kit/runners/transformers.py`
- Test: `tests/test_transformers_runner.py`

**Interfaces:**
- Produces: `TransformersRunner(repo=DEFAULT_REPO, *, revision=DEFAULT_REVISION, device_map="auto", dtype="bfloat16", batch_size=1)`.

- [ ] **Step 1: Write the failing tests**

With `torch`/`transformers` replaced by stubs — no weights, no GPU.

```python
def test_tokenises_with_add_special_tokens_false(stub_transformers):
    TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert stub_transformers.tokenizer_kwargs["add_special_tokens"] is False

def test_both_stop_ids_are_passed(stub_transformers):
    TransformersRunner().generate(["<bos>x"], GenerationConfig())
    assert stub_transformers.generate_kwargs["eos_token_id"] == [stub_transformers.eos_id, stub_transformers.turn_id]

def test_prompt_tokens_are_stripped_from_the_decoded_output(stub_transformers):
    assert TransformersRunner().generate(["<bos>x"], GenerationConfig())[0].text == "+MYC"

def test_batching_uses_left_padding(stub_transformers):
    TransformersRunner(batch_size=2).generate(["<bos>a", "<bos>b"], GenerationConfig())
    assert stub_transformers.tokenizer.padding_side == "left"

def test_finish_reason_is_length_when_the_cap_is_hit(stub_transformers_maxed):
    assert TransformersRunner().generate(["<bos>x"], GenerationConfig(max_new_tokens=4))[0].finish_reason == "length"

def test_missing_torch_raises_a_named_extra_error(no_torch):
    with pytest.raises(MissingExtraError, match=r"cellgemma-kit\[torch\]"):
        TransformersRunner()
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_transformers_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `transformers.py`**

Follows the card: `AutoModelForCausalLM.from_pretrained(repo, revision=..., device_map=..., dtype=torch.bfloat16).eval()`, tokenise with `add_special_tokens=False`, `eos_token_id=[eos, convert_tokens_to_ids("<turn|>")]`, `pad_token_id=tokenizer.pad_token_id`. Seeding calls `transformers.set_seed` — document that this is process-global, which is why `seed` lives on `GenerationConfig` rather than per request. **No MPS special-casing** (design §5.2).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_transformers_runner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cellgemma_kit/runners/transformers.py tests/test_transformers_runner.py
git commit -m "feat: local transformers runner"
```

---

## Task 18: AnnData adapter, docs, release readiness

**Files:**
- Create: `src/cellgemma_kit/anndata.py`, `README.md`, `docs/support-matrix.md`
- Test: `tests/test_anndata.py`

**Interfaces:**
- Produces: `profile_from_anndata(adata, ctx, *, mask=None, layer=None, gene_symbols=None, counts, min_coverage=0.8, label=None) -> CellProfile`; `predictions_to_anndata(predictions) -> AnnData`.

- [ ] **Step 1: Write the failing tests**

```python
def test_counts_has_no_default():
    with pytest.raises(TypeError):
        profile_from_anndata(an_adata(), a_ctx())

def test_counts_true_sums_normalises_and_log1ps(tiny_adata, mini_ctx):
    p = profile_from_anndata(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    assert p.expression.max() < 20 and p.origin == "user"

def test_mask_selects_the_pseudobulk_population(tiny_adata, mini_ctx):
    a = profile_from_anndata(tiny_adata, mini_ctx, counts=True, min_coverage=0.0)
    b = profile_from_anndata(tiny_adata, mini_ctx, mask=np.array([True, False, False]), counts=True, min_coverage=0.0)
    assert not np.allclose(a.expression, b.expression)

def test_gene_symbols_column_is_honoured(tiny_adata_with_ids, mini_ctx):
    assert profile_from_anndata(tiny_adata_with_ids, mini_ctx, gene_symbols="symbol", counts=True,
                                min_coverage=0.0).coverage > 0

def test_predictions_to_anndata_returns_a_new_object_with_the_expected_layers(two_predictions):
    out = predictions_to_anndata(two_predictions)
    assert out.n_obs == 2 and set(out.layers) == {"lfc", "baseline", "control"}
    assert out.uns["cellgemma_kit"]["decoder"]

def test_predictions_spanning_two_gene_fingerprints_raise(mixed_predictions):
    with pytest.raises(ContextMismatchError):
        predictions_to_anndata(mixed_predictions)

def test_missing_anndata_raises_a_named_extra_error(no_anndata):
    with pytest.raises(MissingExtraError, match=r"cellgemma-kit\[anndata\]"):
        profile_from_anndata(None, None, counts=True)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_anndata.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `anndata.py`**

`counts` is keyword-only with no default (design §2.2). `counts=True` sums the masked cells, library-size normalises and `log1p`s; `counts=False` takes the mean and relies on `CellProfile`'s range checks. `predictions_to_anndata` builds a new `AnnData` with one obs per prediction, `var` = dataset genes, `X` = expression, the three layers, obs columns for decoder / perturbation text / tag / `kept_fraction` / `truncated`, and provenance in `uns`.

- [ ] **Step 4: Write `README.md` and `docs/support-matrix.md`**

README: what it is, the two-stage model in three sentences, install matrix, a remote-GPU quickstart and a local quickstart, the research-use-only statement, Apache 2.0 attribution, and an explicit "unofficial, not affiliated with Google" line. `docs/support-matrix.md` is a stub with the fields Task 19's GPU run fills in.

- [ ] **Step 5: Run the full suite**

Run: `pytest tests/ -v && pytest tests/ -v -m network && ruff check . && pyright`
Expected: PASS, clean.

- [ ] **Step 6: Commit**

```bash
git add src/cellgemma_kit/anndata.py README.md docs tests/test_anndata.py
git commit -m "feat: AnnData boundary adapter and project docs"
```

---

## Task 19: GPU smoke run (manual, gated on hardware)

Cannot run on Sam's Mac. Roughly an hour of rented GPU time. This is the gate before the served path may be described as supported, and it is the experiment that answers design §10 row 19.

**Files:**
- Create: `scripts/gpu_smoke.py`
- Modify: `docs/support-matrix.md`

- [ ] **Step 1: Reference parity**

Run the card's reference `predict` and the kit's `TransformersRunner` path on the same prompt with `do_sample=False`. Expected: identical generated text; expression within 1e-5.

- [ ] **Step 2: Does vLLM load the model at all**

Run: `vllm serve google/cellgemma-e4b --revision <DEFAULT_REVISION>`
Expected: the server starts. **If it does not, stop and report** — design §5.3's stock-server property fails and the served path needs redesigning. This is the single most consequential unknown in the project.

- [ ] **Step 3: Served parity and preflight**

Point `OpenAICompatRunner` at the live server and repeat Step 1. Confirm the tokenize endpoint exists, that `add_special_tokens: false` is honoured, and that exactly one BOS lands at position 0.

- [ ] **Step 4: Record the support matrix**

Peak memory, tokens/sec, the vLLM version tested, and whether SGLang was tried. Write it into `docs/support-matrix.md` as the kit's stated support claims.

- [ ] **Step 5: Commit**

```bash
git add scripts/gpu_smoke.py docs/support-matrix.md
git commit -m "test: GPU smoke results and support matrix"
```

---

## Self-Review

**1. Spec coverage.** Design §1 → Tasks 1–18 collectively. §2 module layout → one task per module, all 24 files mapped. §2.3 errors → Task 1. §3 dependencies → Task 1 plus the import-weight test enforced throughout. §4 assets → Tasks 5–7. §5 runners → Tasks 14, 16, 17, 19. §6 validation → distributed across Tasks 3, 8, 10, 11, 12, 16 at the point each check lives. §7 testing → tiers 1–2 are the default run from Task 2 onward; tier 3 is the `network` marker in Task 11; tier 4 is Task 19. §8 non-goals → nothing in the plan builds them. §10 verification → Task 0. **Gap found and closed:** design §4.2's `warm()` had no task; it belongs to Task 5's `assets/__init__.py` and is listed in that task's Interfaces.

**2. Step scan.** Every implement step carries a signature and a file. Three code blocks survive as bodies: the ExpressionDecoder output transform (Task 9 — not determined by the signature), and the two assembly f-strings referenced into design §2.2 rather than repeated. No "handle edge cases" lines remain.

**3. Type consistency.** `GeneIndex.position`/`get` used consistently from Tasks 8, 11, 12, 13. `RawGeneration.finish_reason` feeds `parse_response(finish_reason=...)` with the same `FinishReason` literal in Tasks 12, 14, 16, 17. `DecoderContext.baseline` is the decoder input in Tasks 10 and 13. `ControlStore.genes` returns `GeneIndex`, matching `DecoderContext.genes`. `validated` on the runner (Task 16) maps to `Prompt.validated` and `Provenance.prompt_validated` (Tasks 11, 13, 15) — three names for one idea, kept deliberately because they live on different objects, and the Task 15 provenance test pins the mapping.

**4. Review Focus.** All five have owning tasks with named tests: float concentration (Task 3), non-ASCII (Tasks 3 and 11), case-colliding duplicates (Task 8), degenerate batches (Task 15), mixed-modality combination (Tasks 4 and 11).

**5. Proportion.** The plan is about the same length as the design doc it implements, and code blocks are test assertions rather than implementation bodies.

---

## Open items carried from the design

Sam approved the design with its stated defaults. Recording them here so an executor does not reopen them:

- **Q2 — user-supplied profiles ship in v1**, validated heuristically, warned on, stamped `control_origin="user"` (Tasks 8, 18).
- **Q3 — `TransformersRunner` first, `OpenAICompatRunner` second**, GPU smoke as a gate rather than a prerequisite (Tasks 16, 17, 19).
- **Q4 — private repo, built to be publishable.** Task 18's README carries the unofficial-project wording either way.
- **Q5 — all three deviations accepted**: stable tie-breaking (Task 11), first-occurrence-wins on duplicates (Task 12), missing mean-delta treated as zero with a 0.99 floor (Task 10).

Still genuinely unresolved and **not** blocking the plan: the `norman` CRISPR-activation label (design §10 row 10), the cytokine/clinical/combination literal separators (rows 7–9), and vLLM support (row 19, Task 19).

**Where this repo lives is still undecided.** The plan assumes a git repository with this file at `docs/superpowers/plans/`. Task 0 Step 1 is the first thing that writes anything, so the folder decision is needed before then and nothing earlier depends on it.
