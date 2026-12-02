# Verification spike, 2026-12-01 (Task 0)

Source: `google/cellgemma-e4b` at revision **`6212145e0131d3744171739ea5232afc6aaa7c76`** (resolved from the
model API `sha` field; this is the value for `DEFAULT_REVISION`). All files were fetched per-file at that revision;
no LM weights were downloaded. Reproduce with `scratch/venv/bin/python -I scripts/capture_fixtures.py` (throwaway venv with torch, numpy, safetensors, huggingface_hub). The script first asserts that its 6 VERBATIM blocks are exact substrings of the README at the pinned revision (README sha256 `e78ea820...489663`); every figure in this document that is not marked otherwise is computed or asserted by that script (bn0/mlp.0 equality by value, safetensors sha256 and size, key-case counts, KG key count, `prompt_sentence` cross-check, per-decoder entry counts, and binary-fixture shape/dtype/non-zero checks).

## Headline findings (read first)

1. **Row 3 FAILED. `controls_sample.json` has only two keys: `k562` and `tahoe`.** The other 11 decoders
   (`dong, emeraldbay, hepg2, jurkat, l1000, norman, parse, rpe1, sciplex, vcc, tisch`) have **no control cells and no
   dataset gene list** in the repo. Design rows 2 and 16 (gene list from `controls_sample.json[<dataset>]["genes"]`) cannot
   hold for them. `registry.py` and design section 4.1 must change: 11 of 13 datasets cannot be run from published assets
   alone without the user supplying baseline expression and a gene list. This needs Sam's decision before Task 2+.
2. Row 14 held. All 13 decoders have `input_dim == 12`, `hidden_dims == [32, 32, 32]`.
3. Row 4 resolved (SHA above).
4. The card's `ExpressionDecoder` code, copied verbatim from the README, **does not parse**: its docstring opener is indented
   3 spaces against a 4-space body (IndentationError). The capture script changes whitespace on that one line only.
5. Row 10 is answered by the preprint: Norman CRISPRa prompts use **`Gene activation: <GENE>`**.
6. `tahoe` + `k562` `mean_delta_global.json` cover 100% of the dataset genes (rows 4/15 for those two only).

## Step 2: controls keys (row 3)

Top-level keys: `['k562', 'tahoe']`. Expected 13. Missing: dong, emeraldbay, hepg2, jurkat, l1000, norman, parse, rpe1, sciplex, tisch, vcc.

| dataset | cell_line | genes | cells | expr min | expr max | len(expr)==len(genes) all cells |
|---|---|---|---|---|---|---|
| k562 | K562 (CVCL_0004) | 18238 | 100 | 0.0 | 6.656024 | yes |
| tahoe | A549 (CVCL_0023) | 19720 | 100 | 0.0 | 3.339763 | yes |

Each dataset entry has keys `cell_line, cell_line_id, cells, genes`; each cell has `cell_id, expression, prompt_sentence`.
Bonus: `cell["prompt_sentence"]` is exactly the `Source:` string (`top_genes(ctrl_expr, genes)`, top 1000) for cells 0 and 1 of both datasets, a free cross-check of the
card's ranking (including argsort tie behaviour). Genes in both are unique after uppercasing.

## Step 3: decoder configs (row 14)

| decoder | input_dim | hidden_dims |
|---|---|---|
| dong, emeraldbay, hepg2, jurkat, k562, l1000, norman, parse, rpe1, sciplex, tahoe, tisch, vcc | 12 | [32, 32, 32] |

All 13 identical. `k562/model.safetensors` state-dict keys (shapes): `bn0.{weight,bias,running_mean,running_var}` [13],
`bn0.num_batches_tracked` [] (int64), `mlp.0.{weight,bias,running_mean,running_var}` [13] (same values as `bn0.*`; `bn0` is
aliased as `mlp[0]`, so both key sets are present), `mlp.0.num_batches_tracked`, `mlp.1.{weight [32,13], bias [32]}`,
`mlp.3.{weight [32,32], bias}`, `mlp.5.{weight [32,32], bias}`, `mlp.7.{weight [1,32], bias [1]}`. Linear layers are at
`mlp.1/3/5/7`, ReLU between. A NumPy port may read either `bn0.*` or `mlp.0.*`.

## Step 4: mean_delta_global coverage

| decoder | entries in mean_delta_global.json | coverage of dataset genes |
|---|---|---|
| k562 | 18238 | 1.0 (18238/18238) |
| tahoe | 19720 | 1.0 (19720/19720) |
| other 11 | dong 14985, emeraldbay 19860, hepg2 18238, jurkat 18238, l1000 11923, norman 18149, parse 18330, rpe1 18238, sciplex 18947, tisch 18542, vcc 18080 | **not computable**: no dataset gene list is published for them (see finding 1) |

Casing: `mean_delta_global.json` keys are not all uppercase in several decoders (non-uppercase key counts: dong 157, emeraldbay 231,
l1000 42, parse 215, sciplex 257, tisch 210, vcc 297; the other six, including k562 and tahoe, are all uppercase). The card uppercases keys
before lookup, so Task 10 must too; a case-sensitive match would lose genes. `kg_sentences.json` has 19881 keys; `IFNG` is present.
The Task 10 0.99 floor is untested beyond k562/tahoe.

## Step 5: prompt goldens

`tests/fixtures/golden/prompt_k562_myc.txt` (14374 bytes), `prompt_tahoe_panobinostat_cell0.txt` (12900), `prompt_tahoe_panobinostat_cell1.txt`
(12842). Body = `build_prompt(...)` output only (no turn wrapper), written with no newline translation. The file ends with `Target: ` (trailing
space, no newline). K562 perturbation text is `"Gene knockdown: " + kg["MYC"].strip()` (the KG sentence is multi-line:
`MYC\nMYC functional EP300\n...`). Tahoe text is the card's Panobinostat example verbatim.

## Step 6: decoder parity goldens

Card `ExpressionDecoder` (CPU torch 2.15.0, eval mode) with real k562 weights. Features laid out exactly as `reconstruct()`
builds them (60% up first, then down; `[is_up, rank, n_up, n_down] + [0]*7 + [1]`), controls from `default_rng(seed).uniform(0.1, 5.0)`
float32, seeds 10/200/0. Files: `decoder_{n10,n200,n0}_{feats,ctrl,out}.npy`. Shapes: n10 (10,12)/(10,)/(10,), n200 (200,12)/(200,)/(200,),
n0 (0,12)/(0,)/(0,). **n0 ran without error** in the card's decoder (BatchNorm1d accepts a zero batch in eval), so n0 outputs are real, not
fabricated. The card's `reconstruct("")` also returns the baseline unchanged (decoder not called), and a non-empty list changes it.
Vendored: `k562_config.json`, `k562_model.safetensors` (12100 bytes, sha256 `1e1b1eb0...791b67`), plus `ATTRIBUTION.md`.
Note: the decoder is fed per-gene rows, so gene identity never reaches it; ranks and counts do.

## Step 7: rows 7-10 (preprint `cellgemma-report.pdf`, 92 pages, text-extracted and searched)

Searched: cytokine, clinical, combinator*, CRISPRa/activation/overexpress, "Gene activation", "Drug name", Table M.1-M.3, "Treatment".
- Row 10 **settled**: Table M.3 (Norman, BCL2L11 in K562) uses `Gene activation: BCL2L11` followed by the KG/STRING lines, then `Gene description:`, `Cell name:`, `Cell line description:`.
- Rows 7, 8, 9: **no worked cytokine, clinical or combination prompt anywhere in the preprint.** Only prose: cytokine ligands are mapped to HGNC symbols
  (IFN-beta -> IFNB1), and the same STRING-triple representation is used for genetic and cytokine perturbations. Renderer assumptions for these stay assumptions.
- Caveat: the preprint's example prompts (Tables M.1, M.3) are richer than the card's: they use different task-instruction wordings per baseline regime
  and add `Drug description:`, `Cell name:`, `Cell line description:`, `Gene description:` fields, which the card's inference preamble/format omits. The card's
  `Mean Global` preamble matches the preprint's Mean Global variant (Table M.2 item 4) only loosely (the preprint wording is "Using the details below, predict the gene
  expression changes..."; the card's is "Examine how..."). The kit follows the card; this is a documented divergence, not a bug.
- Row 18 hint: the preprint writes concentration as `0.05 μM`; the card writes `uM`.

## Design section 10, row by row

| # | Outcome |
|---|---|
| 1 | Held (13 decoder dirs in the tree API). |
| 2 | Held for k562 and tahoe only (genes index-aligned to expression); **unsupportable for the other 11** because their genes are not published. |
| 3 | **FAILED**: only `k562`, `tahoe` present. |
| 4 | Resolved: `6212145e0131d3744171739ea5232afc6aaa7c76`. |
| 5 | Not independently confirmed: the golden prompts come from the card's own `build_prompt`, so they contain the card's preamble by construction. The preprint words the Mean Global instruction differently (see Step 7). |
| 6 | Restates what the card's `build_prompt` does (`\n\n` x3 then `\n`, ends `Target: `); the goldens record that behaviour, they do not independently confirm it. |
| 7 | Still open: no worked example (preprint searched). |
| 8 | Still open: no worked example. |
| 9 | Still open: no worked example, separator assumed. |
| 10 | **Settled by preprint**: `Gene activation:` (card documents only knockdown). |
| 11 | Not rechecked (design marks verified). |
| 12 | Held, non-circularly: the script captures the decoder inputs from inside the card's own `reconstruct()` (forward pre-hook) for the n10 and n200 cases and asserts they equal the `synthetic_case()` feats and ctrl arrays; for n0 it asserts the card never calls the decoder. |
| 13 | Held; state-dict confirms `bn0` aliased as `mlp.0`, Linear at `mlp.1/3/5/7`, ReLU hidden. |
| 14 | **Held**: 13/13 `input_dim 12`, `[32,32,32]`. |
| 15 | k562/tahoe coverage 1.0 so the card's `KeyError` path is not triggered; other 11 unknown. Casing of keys differs (uppercase needed). |
| 16 | k562 and tahoe: 100 control cells each, stored already normalised (max 6.66 / 3.34). Others: none. |
| 17 | Unchanged (not published). |
| 18 | `uM` in card, `μM` in preprint; no other units seen. |
| 19 | Not tested (needs GPU). |
| 20 | Not tested offline; per-file `hf_hub_download(revision=<full sha>)` works online. |
| 21 | Not tested (no GPU/LM load; out of scope). |
