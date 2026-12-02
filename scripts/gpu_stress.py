#!/usr/bin/env python3
"""Provider-agnostic GPU stress & parity harness for cellgemma-kit (plan Task 19).

Runs in two phases so vLLM/SGLang and TransformersRunner never compete for GPU memory:

  Phase 1 (--phase served):
    Gate 1  Live preflight against OpenAICompatRunner (all 5 checks on real server).
    Gate 2  Greedy baseline on the 3 canonical golden prompts (k562 MYC; tahoe Panobinostat 0 & 1).
    Gate 3  Live truncation guard check (tight max_new_tokens=32 must raise TruncatedOutputError).
    Gate 4  Concurrency & chaos sweep across real k562/tahoe controls + mixed failures.
    Gate 5  All 13 decoders empirical sanity check (unknown rate & kept_fraction per decoder).

  Phase 2 (--phase parity):
    Runs TransformersRunner(device_map="cuda", dtype="bfloat16") on the exact same 3 greedy
    prompts (plus a batch_size=2 smoke check), diffs raw text and decoded LFCs against Phase 1,
    and prints a filled-in markdown table ready for docs/support-matrix.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_kit import (
    DECODERS,
    CellGemma,
    CellProfile,
    Clinical,
    Cytokine,
    GeneActivation,
    GeneKnockdown,
    GenerationConfig,
    Prediction,
    PredictionFailure,
    PredictionRequest,
    SmallMolecule,
    build_prompt,
    decode,
    parse_response,
)
from cellgemma_kit.assets import default_source, warm
from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    DecoderModalityError,
    MissingKGSentenceError,
    RunnerPreflightError,
    TruncatedOutputError,
    ValidationError,
)
from cellgemma_kit.runners.http import OpenAICompatRunner
from cellgemma_kit.runners.transformers import TransformersRunner

PANOBINOSTAT = SmallMolecule(
    "Panobinostat",
    smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    concentration="0.5",
)


def log(msg: str) -> None:
    print(msg, flush=True)


def _nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0]
        name, driver, total_mib, used_mib = [p.strip() for p in first.split(",")]
        return {
            "gpu": name,
            "driver": driver,
            "memory_total_mib": int(total_mib),
            "memory_used_mib": int(used_mib),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "not-installed"


def _canonical_requests() -> list[tuple[str, PredictionRequest]]:
    return [
        ("k562_myc_c0", PredictionRequest(GeneKnockdown("MYC"), decoder="k562", control_index=0, tag="k562_myc_c0")),
        ("tahoe_pano_c0", PredictionRequest(PANOBINOSTAT, decoder="tahoe", control_index=0, tag="tahoe_pano_c0")),
        ("tahoe_pano_c1", PredictionRequest(PANOBINOSTAT, decoder="tahoe", control_index=1, tag="tahoe_pano_c1")),
    ]


def _run_raw_diagnostic(
    runner: Any,
    cg: CellGemma,
    req: PredictionRequest,
    gen_cfg: GenerationConfig,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Run one prompt without letting truncation abort inspection; decode if complete."""
    ctx = cg.context(req.decoder)
    cell = req.cell if req.cell is not None else ctx.control(req.control_index)
    prompt = build_prompt(cell, req.perturbation, ctx, kg=cg._kg)  # noqa: SLF001

    t0 = time.perf_counter()
    [raw] = runner.generate([prompt.wrapped], gen_cfg)
    wall_s = time.perf_counter() - t0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellGemmaKitWarning)
        parsed = parse_response(
            raw.text,
            ctx.genes,
            finish_reason=raw.finish_reason,
            strict=False,
        )

    r = parsed.report
    lfc: np.ndarray | None = None
    top_10: list[list[Any]] = []
    if not r.truncated:
        pred = decode(
            parsed,
            prompt,
            ctx,
            runner=runner.name,
            generation=gen_cfg,
            runner_validated=getattr(runner, "validated", True),
            tag=req.tag,
        )
        lfc = pred.lfc.copy()
        top_10 = [[g, round(v, 5)] for g, v in pred.top(10, by="lfc")]

    summary: dict[str, Any] = {
        "decoder": req.decoder,
        "tag": req.tag,
        "wall_s": round(wall_s, 2),
        "finish_reason": raw.finish_reason,
        "prompt_tokens": raw.prompt_tokens,
        "completion_tokens": raw.completion_tokens,
        "raw_text": raw.text,
        "n_tokens": r.n_tokens,
        "n_calls": r.n_calls,
        "kept_fraction": round(r.kept_fraction, 4),
        "unknown_count": len(r.unknown),
        "unknown_sample": list(r.unknown[:10]),
        "malformed_count": len(r.malformed),
        "duplicate_count": len(r.duplicates),
        "sign_conflict_count": len(r.sign_conflicts),
        "truncated": r.truncated,
        "decoder_n_up": r.decoder_n_up,
        "decoder_n_down": r.decoder_n_down,
        "len_up": len(parsed.up),
        "len_down": len(parsed.down),
        "top_10_lfc": top_10,
    }
    return summary, lfc


def _synthetic_baseline(ctx: Any, seed: int) -> CellProfile:
    """Deterministic log1p-scale profile for decoders without bundled controls."""
    rng = np.random.default_rng(seed)
    n = len(ctx.genes)
    expr = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
    expr[expr < 2.2] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellGemmaKitWarning)
        return CellProfile(ctx.genes, expr, "user", 1.0, label=f"synthetic-{ctx.spec.name}")


def _sample_perturbation_for(decoder: str) -> Any:
    spec = DECODERS[decoder]
    if "genetic" in spec.modalities:
        return GeneActivation("MYC") if spec.genetic_label == "activation" else GeneKnockdown("MYC")
    if "small_molecule" in spec.modalities:
        return PANOBINOSTAT
    if "cytokine" in spec.modalities:
        return Cytokine("IFNG")
    return Clinical("anti-PD-1")


def run_served_phase(
    *,
    base_url: str,
    model: str,
    n_requests: int,
    concurrencies: list[int],
    all_decoders: bool,
    parity_max_tokens: int,
    server_label: str,
    out_path: Path,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lfc_path = out_path.with_suffix(".served_lfcs.npz")

    report: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "repo": DEFAULT_REPO,
        "revision": DEFAULT_REVISION,
        "server_label": server_label,
        "versions": {
            "vllm": _pkg_version("vllm"),
            "sglang": _pkg_version("sglang"),
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "httpx2": _pkg_version("httpx2"),
        },
        "gpu_before": _nvidia_smi(),
    }

    log(f"=== Warming small kit assets (all_decoders={all_decoders}) ===")
    warm(None if all_decoders else ["k562", "tahoe"], kg=True)

    # --- Gate 1: Live preflight ---
    log(f"\n=== Gate 1: Live OpenAICompatRunner preflight ({base_url}) ===")
    t0 = time.perf_counter()
    try:
        runner = OpenAICompatRunner(base_url, model=model, max_concurrency=1, preflight=True)
    except RunnerPreflightError as exc:
        report["gate1_preflight"] = {"passed": False, "error": str(exc)}
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"[FAIL] Gate 1 preflight failed: {exc}")
        sys.exit(1)
    preflight_ms = (time.perf_counter() - t0) * 1000.0
    report["gate1_preflight"] = {
        "passed": True,
        "validated": runner.validated,
        "elapsed_ms": round(preflight_ms, 1),
    }
    log(f"[PASS] Preflight passed in {preflight_ms:.1f} ms")

    # --- Gate 2: Served greedy baseline ---
    log(f"\n=== Gate 2: Served greedy baseline (3 canonical prompts, k562=8192, tahoe={parity_max_tokens}) ===")
    cg = CellGemma(runner)
    greedy_results: dict[str, Any] = {}
    saved_lfcs: dict[str, np.ndarray] = {}
    for key, req in _canonical_requests():
        cap = 8192 if req.decoder == "k562" else parity_max_tokens
        greedy = GenerationConfig(do_sample=False, max_new_tokens=cap)
        summary, lfc = _run_raw_diagnostic(runner, cg, req, greedy)
        summary["max_new_tokens"] = cap
        greedy_results[key] = summary
        if lfc is not None:
            saved_lfcs[key] = lfc
        top_str = str(summary["top_10_lfc"][0]) if summary["top_10_lfc"] else "TRUNCATED"
        log(
            f"  {key:15s} | {summary['wall_s']:6.2f}s | finish={summary['finish_reason']:6s} | "
            f"toks={summary['completion_tokens']} | calls={summary['n_calls']:4d} | "
            f"kept={summary['kept_fraction']:.3f} | unk={summary['unknown_count']} | "
            f"dups={summary['duplicate_count']} | top={top_str}"
        )
    np.savez_compressed(lfc_path, **saved_lfcs)
    report["gate2_served_greedy"] = greedy_results
    report["served_lfcs_path"] = str(lfc_path)

    # --- Gate 3: Live truncation guard ---
    log("\n=== Gate 3: Live truncation guard (max_new_tokens=32) ===")
    try:
        cg.predict(
            GeneKnockdown("MYC"),
            decoder="k562",
            control_index=0,
            generation=GenerationConfig(do_sample=False, max_new_tokens=32),
        )
    except TruncatedOutputError as exc:
        report["gate3_truncation_guard"] = {"passed": True, "error": str(exc)}
        log(f"[PASS] Truncation guard fired on live output: {exc}")
    else:
        report["gate3_truncation_guard"] = {
            "passed": False,
            "error": "Model stopped in <= 32 tokens; truncation guard did not trigger",
        }
        log("[WARN] Model finished in <= 32 tokens; truncation guard did not trigger")

    # --- Gate 4: Concurrency & chaos sweep ---
    log(f"\n=== Gate 4: Concurrency sweep ({n_requests} requests, levels={concurrencies}) ===")
    source = default_source()
    kg = KGStore.open(source)
    kg_symbols = set(kg.symbols())
    k562_ctx = cg.context("k562")
    shared_genes = [g for g in k562_ctx.genes.symbols if g in kg_symbols][: min(n_requests, 200)]
    if not shared_genes:
        shared_genes = ["MYC"]

    stress_requests: list[PredictionRequest] = []
    for i in range(n_requests):
        if i % 3 == 0:
            stress_requests.append(
                PredictionRequest(
                    PANOBINOSTAT,
                    decoder="tahoe",
                    control_index=i % 100,
                    tag=f"tahoe-{i}",
                )
            )
        else:
            gene = shared_genes[i % len(shared_genes)]
            stress_requests.append(
                PredictionRequest(
                    GeneKnockdown(gene),
                    decoder="k562",
                    control_index=i % 100,
                    tag=f"k562-{i}-{gene}",
                )
            )

    sweep_reports: list[dict[str, Any]] = []
    gen_cfg = GenerationConfig(do_sample=True, max_new_tokens=8192, seed=42)
    for idx, conc in enumerate(concurrencies):
        sweep_runner = OpenAICompatRunner(
            base_url,
            model=model,
            max_concurrency=conc,
            preflight=False,  # already proven in Gate 1
        )
        sweep_cg = CellGemma(sweep_runner, strict=False)

        # On the final (highest) concurrency sweep, scatter intentional failures to test slot alignment.
        batch = list(stress_requests)
        injected_slots: dict[int, type[Exception]] = {}
        if idx == len(concurrencies) - 1 and len(batch) >= 10:
            batch[0] = PredictionRequest(PANOBINOSTAT, decoder="k562", tag="bad-modality-0")
            injected_slots[0] = DecoderModalityError
            mid = len(batch) // 2
            batch[mid] = PredictionRequest(GeneKnockdown("NOT_A_REAL_KG_GENE"), decoder="k562", tag=f"bad-kg-{mid}")
            injected_slots[mid] = MissingKGSentenceError
            batch[-1] = PredictionRequest(GeneKnockdown("MYC"), decoder="k562", control_index=999, tag="bad-idx-end")
            injected_slots[len(batch) - 1] = ValidationError

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CellGemmaKitWarning)
            outcomes = sweep_cg.predict_many(batch, generation=gen_cfg, on_error="return")
        wall_s = time.perf_counter() - t0
        gpu_snap = _nvidia_smi()

        succeeded: list[Prediction] = []
        truncated_failures = 0
        unexpected_failures: list[str] = []
        slot_alignment_ok = True
        for slot, out in enumerate(outcomes):
            if slot in injected_slots:
                if not isinstance(out, PredictionFailure) or not isinstance(out.error, injected_slots[slot]):
                    slot_alignment_ok = False
                    unexpected_failures.append(f"slot {slot}: expected {injected_slots[slot].__name__}, got {out!r}")
            elif isinstance(out, Prediction):
                if out.tag != batch[slot].tag:
                    slot_alignment_ok = False
                succeeded.append(out)
            elif isinstance(out.error, TruncatedOutputError):
                truncated_failures += 1
            else:
                unexpected_failures.append(f"slot {slot} ({batch[slot].tag}): {out.error}")

        total_words = sum(p.response.report.n_tokens for p in succeeded)
        kept_vals = [p.response.report.kept_fraction for p in succeeded]
        unknown_total = sum(len(p.response.report.unknown) for p in succeeded)
        dup_total = sum(len(p.response.report.duplicates) for p in succeeded)
        conflict_total = sum(len(p.response.report.sign_conflicts) for p in succeeded)

        row = {
            "max_concurrency": conc,
            "n_requests": len(batch),
            "n_succeeded": len(succeeded),
            "n_truncated": truncated_failures,
            "n_injected_failures": len(injected_slots),
            "n_unexpected_failures": len(unexpected_failures),
            "slot_alignment_ok": slot_alignment_ok,
            "wall_s": round(wall_s, 2),
            "req_per_s": round((len(succeeded) + truncated_failures) / wall_s, 2) if wall_s > 0 else 0.0,
            "approx_gene_calls_per_s": round(total_words / wall_s, 1) if wall_s > 0 else 0.0,
            "kept_fraction_min": round(min(kept_vals), 4) if kept_vals else 0.0,
            "kept_fraction_mean": round(sum(kept_vals) / len(kept_vals), 4) if kept_vals else 0.0,
            "unknown_total": unknown_total,
            "duplicates_total": dup_total,
            "sign_conflicts_total": conflict_total,
            "gpu_memory_used_mib": gpu_snap.get("memory_used_mib"),
            "unexpected_failures_sample": unexpected_failures[:5],
        }
        sweep_reports.append(row)
        log(
            f"  conc={conc:2d} | {wall_s:6.2f}s | {row['req_per_s']:5.2f} req/s | "
            f"ok={row['n_succeeded']:3d} trunc={truncated_failures:2d} err={row['n_unexpected_failures']} | "
            f"kept_min={row['kept_fraction_min']:.3f} | unk={unknown_total} | "
            f"dups={dup_total} | aligned={slot_alignment_ok}"
        )
    report["gate4_concurrency_sweep"] = sweep_reports

    # --- Gate 5: All 13 decoders empirical sanity check ---
    if all_decoders:
        log("\n=== Gate 5: All 13 decoders empirical sanity check (1 parallel wave, conc=13) ===")
        dec_runner = OpenAICompatRunner(base_url, model=model, max_concurrency=13, preflight=False)
        dec_cg = CellGemma(dec_runner, strict=False)
        dec_reqs: list[PredictionRequest] = []
        dec_prompts = []
        for idx, name in enumerate(sorted(DECODERS)):
            ctx = dec_cg.context(name)
            pert = _sample_perturbation_for(name)
            cell = ctx.control(0) if ctx.spec.has_bundled_controls else _synthetic_baseline(ctx, seed=100 + idx)
            req = PredictionRequest(pert, decoder=name, cell=cell, tag=name)
            dec_reqs.append(req)
            dec_prompts.append((name, ctx, build_prompt(cell, pert, ctx, kg=dec_cg._kg)))  # noqa: SLF001

        t0 = time.perf_counter()
        raws = dec_runner.generate(
            [p.wrapped for _, _, p in dec_prompts],
            GenerationConfig(do_sample=True, max_new_tokens=8192, seed=42),
        )
        dec_wall = time.perf_counter() - t0
        dec_rows: list[dict[str, Any]] = []
        for (name, ctx, _prompt), raw in zip(dec_prompts, raws, strict=True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", CellGemmaKitWarning)
                parsed = parse_response(raw.text, ctx.genes, finish_reason=raw.finish_reason, strict=False)
            r = parsed.report
            dec_rows.append(
                {
                    "decoder": name,
                    "bundled_controls": DECODERS[name].has_bundled_controls,
                    "finish_reason": raw.finish_reason,
                    "completion_tokens": raw.completion_tokens,
                    "n_calls": r.n_calls,
                    "kept_fraction": round(r.kept_fraction, 4),
                    "unknown_count": len(r.unknown),
                    "unknown_sample": list(r.unknown[:5]),
                    "duplicate_count": len(r.duplicates),
                    "sign_conflict_count": len(r.sign_conflicts),
                    "truncated": r.truncated,
                }
            )
            log(
                f"  {name:12s} | finish={raw.finish_reason:6s} | toks={str(raw.completion_tokens):>4s} | "
                f"calls={r.n_calls:4d} | kept={r.kept_fraction:.3f} | "
                f"unk={len(r.unknown):3d} | dups={len(r.duplicates):3d} | "
                f"unk_sample={list(r.unknown[:3])}"
            )
        report["gate5_all_13_decoders"] = {"wall_s": round(dec_wall, 2), "decoders": dec_rows}

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"\nSaved served phase report to {out_path}")
    return report


def run_parity_phase(*, served_json: Path, out_path: Path) -> dict[str, Any]:
    served = json.loads(served_json.read_text(encoding="utf-8"))
    served_lfcs_path = Path(served["served_lfcs_path"])
    served_lfcs = np.load(served_lfcs_path) if served_lfcs_path.is_file() else {}

    log("\n=== Phase 2: Local TransformersRunner (CUDA bf16) greedy parity & batching ===")
    t0 = time.perf_counter()
    runner = TransformersRunner(device_map="cuda", dtype="bfloat16", batch_size=1)
    load_s = time.perf_counter() - t0
    log(f"[PASS] TransformersRunner loaded on CUDA in {load_s:.1f}s")

    cg = CellGemma(runner)
    parity_rows: dict[str, Any] = {}
    all_text_identical = True
    max_lfc_diff_overall = 0.0

    for key, req in _canonical_requests():
        served_sum = served["gate2_served_greedy"][key]
        cap = int(served_sum.get("max_new_tokens", 8192))
        greedy = GenerationConfig(do_sample=False, max_new_tokens=cap)
        local_sum, local_lfc = _run_raw_diagnostic(runner, cg, req, greedy)
        exact_text = local_sum["raw_text"] == served_sum["raw_text"]
        if not exact_text:
            all_text_identical = False
        # Compute prefix agreement length so we can see *where* any divergence begins.
        a, b = local_sum["raw_text"], served_sum["raw_text"]
        prefix_match = 0
        for ca, cb in zip(a, b, strict=False):
            if ca != cb:
                break
            prefix_match += 1
        max_diff: float | None = None
        if local_lfc is not None and key in served_lfcs:
            max_diff = float(np.max(np.abs(local_lfc - served_lfcs[key])))
            max_lfc_diff_overall = max(max_lfc_diff_overall, max_diff)
        parity_rows[key] = {
            "wall_s": local_sum["wall_s"],
            "local_finish": local_sum["finish_reason"],
            "served_finish": served_sum["finish_reason"],
            "exact_text_match": exact_text,
            "common_prefix_chars": prefix_match,
            "local_text_chars": len(a),
            "served_text_chars": len(b),
            "max_abs_lfc_diff": max_diff,
            "local_calls": local_sum["n_calls"],
            "served_calls": served_sum["n_calls"],
            "local_unknown": local_sum["unknown_count"],
            "local_kept_fraction": local_sum["kept_fraction"],
        }
        log(
            f"  {key:15s} | {local_sum['wall_s']:6.2f}s | finish local={local_sum['finish_reason']} "
            f"served={served_sum['finish_reason']} | exact_text={exact_text} "
            f"(prefix {prefix_match}/{len(a)} chars) | max_lfc_diff={max_diff} | "
            f"calls local={local_sum['n_calls']} served={served_sum['n_calls']}"
        )

    # Test batch_size=2 on real weights (closes support-matrix.md item 3).
    log("\n=== TransformersRunner batch_size=2 smoke check ===")
    runner._batch_size = 2  # noqa: SLF001 - reuse loaded weights to avoid double load
    t0 = time.perf_counter()
    batch_out = CellGemma(runner).predict_many(
        [
            PredictionRequest(GeneKnockdown("MYC"), decoder="k562", control_index=0, tag="b0"),
            PredictionRequest(GeneKnockdown("TP53"), decoder="k562", control_index=1, tag="b1"),
        ],
        generation=GenerationConfig(do_sample=False, max_new_tokens=2048),
        on_error="return",
    )
    batch_wall = time.perf_counter() - t0
    batch_summary = [
        {
            "tag": o.tag if isinstance(o, Prediction) else o.request.tag,
            "ok": isinstance(o, Prediction),
            "calls": o.response.report.n_calls if isinstance(o, Prediction) else None,
            "unknown": len(o.response.report.unknown) if isinstance(o, Prediction) else None,
            "error": None if isinstance(o, Prediction) else str(o.error),
        }
        for o in batch_out
    ]
    batch_ok = all(item["ok"] for item in batch_summary)
    log(f"[{'PASS' if batch_ok else 'WARN'}] batch_size=2 completed in {batch_wall:.2f}s: {batch_summary}")

    served["phase2_local_parity"] = {
        "load_s": round(load_s, 2),
        "all_exact_text_match": all_text_identical,
        "max_abs_lfc_diff": max_lfc_diff_overall,
        "prompts": parity_rows,
        "batch_size_2": {
            "passed": batch_ok,
            "wall_s": round(batch_wall, 2),
            "rows": batch_summary,
        },
        "gpu_after": _nvidia_smi(),
    }

    gpu = served["gpu_before"]
    ver = served["versions"]
    matrix_md = "\n".join(
        [
            "| Field | Value |",
            "|---|---|",
            f"| Date | {dt.date.today().isoformat()} |",
            f"| Hardware / driver | {gpu.get('gpu', '?')} ({gpu.get('memory_total_mib', '?')} MiB) / driver {gpu.get('driver', '?')} |",
            f"| `transformers` / `torch` versions | {ver['transformers']} / {ver['torch']} |",
            f"| Server and version | {served['server_label']} (vllm={ver['vllm']}, sglang={ver['sglang']}) |",
            "| Local runner start-up check passes | yes |",
            f"| Served runner start-up check passes | {'yes' if served['gate1_preflight']['passed'] else 'NO'} |",
            f"| Greedy output, local vs served: identical? | {'yes' if all_text_identical else f'no (max LFC diff {max_lfc_diff_overall:.6g})'} |",
        ]
    )
    served["support_matrix_markdown"] = matrix_md

    out_path.write_text(json.dumps(served, indent=2), encoding="utf-8")
    log("\n=== Support matrix summary (paste into docs/support-matrix.md) ===")
    log(matrix_md)
    log(f"\nSaved combined report to {out_path}")
    return served


def run_batch_check(*, max_new_tokens: int, out_path: Path) -> dict[str, Any]:
    """Controlled batch_size=1 vs batch_size=2 greedy comparison on real weights (no vLLM)."""
    log("=== Controlled TransformersRunner batch_size=1 vs batch_size=2 check (CUDA bf16) ===")
    warm(["k562"], kg=True)

    t0 = time.perf_counter()
    runner = TransformersRunner(device_map="cuda", dtype="bfloat16", batch_size=1)
    load_s = time.perf_counter() - t0
    log(f"[PASS] Loaded TransformersRunner on CUDA in {load_s:.1f}s")

    cg = CellGemma(runner)
    ctx = cg.context("k562")
    reqs = [
        ("k562_myc_c0", PredictionRequest(GeneKnockdown("MYC"), decoder="k562", control_index=0, tag="b0")),
        ("k562_tp53_c1", PredictionRequest(GeneKnockdown("TP53"), decoder="k562", control_index=1, tag="b1")),
    ]
    prompts = [
        (key, req, build_prompt(ctx.control(req.control_index), req.perturbation, ctx, kg=cg._kg))  # noqa: SLF001
        for key, req in reqs
    ]
    greedy = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)

    results_by_bs: dict[int, list[dict[str, Any]]] = {}
    for bs in (1, 2):
        runner._batch_size = bs  # noqa: SLF001
        t0 = time.perf_counter()
        raws = runner.generate([p.wrapped for _, _, p in prompts], greedy)
        wall_s = time.perf_counter() - t0
        log(f"\n--- batch_size={bs} (wall={wall_s:.2f}s) ---")
        rows: list[dict[str, Any]] = []
        for (key, _req, _prompt), raw in zip(prompts, raws, strict=True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", CellGemmaKitWarning)
                parsed = parse_response(raw.text, ctx.genes, finish_reason=raw.finish_reason, strict=False)
            r = parsed.report
            row = {
                "key": key,
                "prompt_tokens": raw.prompt_tokens,
                "completion_tokens": raw.completion_tokens,
                "finish_reason": raw.finish_reason,
                "n_calls": r.n_calls,
                "kept_fraction": round(r.kept_fraction, 4),
                "unknown_count": len(r.unknown),
                "duplicate_count": len(r.duplicates),
                "sign_conflict_count": len(r.sign_conflicts),
                "raw_text": raw.text,
            }
            rows.append(row)
            log(
                f"  {key:14s} | p_toks={raw.prompt_tokens} | c_toks={raw.completion_tokens} | "
                f"finish={raw.finish_reason:6s} | calls={r.n_calls:4d} | kept={r.kept_fraction:.3f} | "
                f"unk={len(r.unknown):3d} | dups={len(r.duplicates):3d} | head={raw.text[:50]!r}"
            )
        results_by_bs[bs] = rows

    # Compare bs=1 vs bs=2 row-by-row.
    p_toks = [r["prompt_tokens"] for r in results_by_bs[1]]
    padding_exercised = len(set(p_toks)) > 1
    log(f"\n=== Comparison (left-padding exercised={padding_exercised}, prompt_tokens={p_toks}) ===")
    comparisons: list[dict[str, Any]] = []
    for r1, r2 in zip(results_by_bs[1], results_by_bs[2], strict=True):
        a, b = r1["raw_text"], r2["raw_text"]
        prefix = 0
        for ca, cb in zip(a, b, strict=False):
            if ca != cb:
                break
            prefix += 1
        comp = {
            "key": r1["key"],
            "exact_text_match": a == b,
            "common_prefix_chars": prefix,
            "bs1_chars": len(a),
            "bs2_chars": len(b),
            "bs1_finish": r1["finish_reason"],
            "bs2_finish": r2["finish_reason"],
            "bs1_calls": r1["n_calls"],
            "bs2_calls": r2["n_calls"],
            "bs1_unknown": r1["unknown_count"],
            "bs2_unknown": r2["unknown_count"],
            "bs1_dups": r1["duplicate_count"],
            "bs2_dups": r2["duplicate_count"],
        }
        comparisons.append(comp)
        log(
            f"  {r1['key']:14s} | exact={a == b} | prefix={prefix}/{len(a)} | "
            f"finish bs1={r1['finish_reason']} bs2={r2['finish_reason']} | "
            f"calls bs1={r1['n_calls']} bs2={r2['n_calls']} | "
            f"unk bs1={r1['unknown_count']} bs2={r2['unknown_count']} | "
            f"dups bs1={r1['duplicate_count']} bs2={r2['duplicate_count']}"
        )

    report: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "load_s": round(load_s, 2),
        "max_new_tokens": max_new_tokens,
        "padding_exercised": padding_exercised,
        "prompt_tokens": p_toks,
        "gpu": _nvidia_smi(),
        "versions": {
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
        },
        "batch_size_1": results_by_bs[1],
        "batch_size_2": results_by_bs[2],
        "comparisons": comparisons,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"\nSaved batch-check report to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU stress and parity harness for cellgemma-kit")
    parser.add_argument("--phase", choices=["served", "parity", "batch-check"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=DEFAULT_REPO)
    parser.add_argument("--server-label", default="vllm")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrencies", default="8,16")
    parser.add_argument("--parity-max-tokens", type=int, default=2048)
    parser.add_argument("--all-decoders", action="store_true", default=False)
    parser.add_argument("--served-json", type=Path, default=Path("/tmp/served.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.phase == "served":
        concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        run_served_phase(
            base_url=args.base_url,
            model=args.model,
            n_requests=args.requests,
            concurrencies=concs,
            all_decoders=args.all_decoders,
            parity_max_tokens=args.parity_max_tokens,
            server_label=args.server_label,
            out_path=args.out,
        )
    elif args.phase == "parity":
        run_parity_phase(served_json=args.served_json, out_path=args.out)
    else:
        run_batch_check(max_new_tokens=args.parity_max_tokens, out_path=args.out)


if __name__ == "__main__":
    main()
