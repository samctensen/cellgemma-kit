#!/usr/bin/env python3
"""Local real-socket stress benchmark for cellgemma-kit (CPU only, zero GPU cost).

Spins up a real async TCP HTTP/1.1 server implementing the vLLM contract
(``GET /v1/models``, ``POST /tokenize``, ``POST /v1/completions``) with latency jitter,
transient 503 injection, and truncated-output injection, then drives full 18,238-gene
batches through ``CellGemma.predict_many`` + ``OpenAICompatRunner``.

What this proves locally before renting a GPU:
  1. Real socket concurrency actually reaches (and never exceeds) ``max_concurrency``.
  2. Out-of-order async completions stay 100% slot-aligned with mixed validation/parse failures.
  3. Transient 503 retries and backoff recover under concurrent load.
  4. Full-scale 18,238-gene prompt assembly, parsing, decoding, and AnnData packing stay fast
     and memory-bounded.

Run:
    .venv/bin/python scripts/local_stress.py
    .venv/bin/python scripts/local_stress.py --requests 400 --concurrencies 1,8,16,32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import statistics
import tempfile
import threading
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_kit import (
    CellGemma,
    GeneKnockdown,
    GenerationConfig,
    Prediction,
    PredictionFailure,
    PredictionRequest,
    SmallMolecule,
)
from cellgemma_kit.anndata import predictions_to_anndata
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.errors import (
    DecoderModalityError,
    MissingKGSentenceError,
    TruncatedOutputError,
    ValidationError,
)
from cellgemma_kit.runners.http import OpenAICompatRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden"

_N_GENES = 18_238
_N_CONTROLS = 10
_MODEL_ID = "google/cellgemma-e4b"
_SPECIALS = re.compile(r"(<bos>|<turn\|>|<\|turn>)")
_PERT_GENE = re.compile(r"Gene knockdown: (G\d+)\b")


def _build_full_scale_repo(root: Path) -> LocalDirSource:
    """Create a realistic 18,238-gene local repo using the real k562 decoder weights."""
    rng = np.random.default_rng(42)
    genes = [f"G{i:05d}" for i in range(_N_GENES)]
    mean_delta = {g: float(round(float(v), 5)) for g, v in zip(genes, rng.normal(0.0, 0.08, _N_GENES), strict=True)}

    dec_dir = root / "decoders" / "k562"
    dec_dir.mkdir(parents=True)
    shutil.copy2(GOLDEN / "k562_config.json", dec_dir / "config.json")
    shutil.copy2(GOLDEN / "k562_model.safetensors", dec_dir / "model.safetensors")
    (dec_dir / "mean_delta_global.json").write_text(json.dumps(mean_delta), encoding="utf-8")

    cells: list[dict[str, Any]] = []
    for c in range(_N_CONTROLS):
        expr = rng.uniform(0.0, 6.0, size=_N_GENES).astype(np.float32)
        expr[expr < 2.5] = 0.0  # ~58% sparse, realistic scRNA pseudobulk
        order = expr.argsort()[::-1]
        top = [genes[i] for i in order if expr[i] > 0][:1000]
        cells.append(
            {
                "cell_id": f"k562_synth_{c}",
                "expression": [round(float(x), 4) for x in expr.tolist()],
                "prompt_sentence": " ".join(top),
            }
        )
    (root / "controls_sample.json").write_text(
        json.dumps({"k562": {"genes": genes, "cells": cells}}),
        encoding="utf-8",
    )

    kg = {
        g: f"{g}\n{g} functional {genes[(i + 1) % _N_GENES]} {genes[(i + 2) % _N_GENES]}"
        for i, g in enumerate(genes[:1000])
    }
    (root / "kg_sentences.json").write_text(json.dumps(kg), encoding="utf-8")
    return LocalDirSource(root, revision="local-stress")


@dataclass
class ServerStats:
    tokenize_calls: int = 0
    completion_calls: int = 0
    injected_503s: int = 0
    in_flight: int = 0
    peak_in_flight: int = 0
    completion_latencies_ms: list[float] = field(default_factory=list)


class LocalVLLMServer:
    """Real TCP HTTP/1.1 mock vLLM server running on a background event loop thread."""

    def __init__(
        self,
        *,
        min_latency_ms: float = 12.0,
        max_latency_ms: float = 38.0,
        fail_503_rate: float = 0.0,
        truncate_genes: set[str] | None = None,
        seed: int = 123,
    ) -> None:
        self.min_latency_ms = min_latency_ms
        self.max_latency_ms = max_latency_ms
        self.fail_503_rate = fail_503_rate
        self.truncate_genes = truncate_genes or set()
        self._rng = random.Random(seed)
        self.stats = ServerStats()
        self._seen_503_keys: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server: asyncio.Server | None = None
        self.port: int = 0

    def reset_stats(
        self,
        *,
        fail_503_rate: float | None = None,
        truncate_genes: set[str] | None = None,
    ) -> None:
        self.stats = ServerStats()
        self._seen_503_keys.clear()
        if fail_503_rate is not None:
            self.fail_503_rate = fail_503_rate
        if truncate_genes is not None:
            self.truncate_genes = truncate_genes

    def start(self) -> str:
        ready = threading.Event()

        def _run() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            server = loop.run_until_complete(
                asyncio.start_server(self._handle_client, "127.0.0.1", 0, backlog=512)
            )
            self._server = server
            self.port = server.sockets[0].getsockname()[1]
            ready.set()
            try:
                loop.run_forever()
            finally:
                server.close()
                loop.run_until_complete(server.wait_closed())
                loop.close()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _tokenize(self, prompt: str) -> list[int]:
        if prompt == "+TP53 -MYC":
            return [10, 20, 30, 40]
        if prompt == "<bos>":
            return [2]
        if prompt == "<turn|>":
            return [106]
        ids: list[int] = []
        for piece in _SPECIALS.split(prompt):
            if not piece:
                continue
            if piece == "<bos>":
                ids.append(2)
            elif piece == "<turn|>":
                ids.append(106)
            elif piece == "<|turn>":
                ids.append(105)
            else:
                # Word-level proxy: ~1 token per space-delimited word, matching realistic ~2.1k length.
                ids.extend(range(500, 500 + max(1, len(piece.split()))))
        return ids

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                request_line = await reader.readline()
                if not request_line:
                    break
                parts = request_line.decode("latin-1").strip().split(" ")
                if len(parts) < 2:
                    break
                method, path = parts[0], parts[1]
                content_length = 0
                connection_close = False
                while True:
                    header_line = await reader.readline()
                    if not header_line or header_line in (b"\r\n", b"\n"):
                        break
                    name, _, value = header_line.decode("latin-1").partition(":")
                    lower = name.strip().lower()
                    if lower == "content-length":
                        content_length = int(value.strip())
                    elif lower == "connection" and value.strip().lower() == "close":
                        connection_close = True
                raw_body = await reader.readexactly(content_length) if content_length else b""
                status, payload = await self._dispatch(method, path, raw_body)
                encoded = json.dumps(payload).encode("utf-8")
                reason = "OK" if status == 200 else "Service Unavailable" if status == 503 else "Not Found"
                resp = (
                    f"HTTP/1.1 {status} {reason}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(encoded)}\r\n"
                    f"Connection: {'close' if connection_close else 'keep-alive'}\r\n"
                    "\r\n"
                ).encode("latin-1") + encoded
                writer.write(resp)
                await writer.drain()
                if connection_close:
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _dispatch(
        self, method: str, path: str, raw_body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/v1/models":
            return 200, {"data": [{"id": _MODEL_ID}]}

        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if method == "POST" and path == "/tokenize":
            self.stats.tokenize_calls += 1
            tokens = self._tokenize(body.get("prompt", ""))
            return 200, {"tokens": tokens}

        if method == "POST" and path == "/v1/completions":
            self.stats.completion_calls += 1
            prompt = body.get("prompt", "")
            prompt_tokens = len(self._tokenize(prompt))
            if body.get("max_tokens") == 1:
                return 200, {
                    "choices": [{"text": "+G00001", "finish_reason": "length"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
                }

            # Deterministic tag extraction so client can verify exact slot alignment.
            match = _PERT_GENE.search(prompt)
            gene = match.group(1) if match else "G00000"

            # Inject a transient 503 at most once per unique prompt so retries always succeed.
            if self.fail_503_rate > 0 and gene not in self._seen_503_keys:
                if self._rng.random() < self.fail_503_rate:
                    self._seen_503_keys.add(gene)
                    self.stats.injected_503s += 1
                    return 503, {"error": "transient overload"}

            t0 = time.perf_counter()
            self.stats.in_flight += 1
            if self.stats.in_flight > self.stats.peak_in_flight:
                self.stats.peak_in_flight = self.stats.in_flight
            try:
                delay_s = self._rng.uniform(self.min_latency_ms, self.max_latency_ms) / 1000.0
                await asyncio.sleep(delay_s)
            finally:
                self.stats.in_flight -= 1
            self.stats.completion_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            gene_num = int(gene[1:])
            up_genes = [f"+{gene}", f"+G{(gene_num + 10) % _N_GENES:05d}", f"+{gene}"]  # includes real duplicate
            down_genes = [f"-G{(gene_num + 20) % _N_GENES:05d}", f"-G{(gene_num + 30) % _N_GENES:05d}"]
            text = " ".join(up_genes + down_genes)
            finish_reason = "length" if gene in self.truncate_genes else "stop"
            return 200, {
                "choices": [{"text": text, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(up_genes) + len(down_genes)},
            }

        return 404, {"error": f"unknown route {method} {path}"}


def run_benchmark(n_requests: int, concurrencies: list[int], min_ms: float, max_ms: float) -> None:
    print(f"Building synthetic {_N_GENES:,}-gene repo with real k562 decoder weights...")
    with tempfile.TemporaryDirectory(prefix="cellgemma-stress-") as tmp:
        tmp_path = Path(tmp)
        import os

        os.environ["CELLGEMMA_KIT_CACHE"] = str(tmp_path / "cache")
        source = _build_full_scale_repo(tmp_path / "repo")

        server = LocalVLLMServer(min_latency_ms=min_ms, max_latency_ms=max_ms)
        base_url = server.start()
        print(f"Started local TCP mock server at {base_url}\n")

        try:
            # --- 1. Preflight over real TCP socket ---
            t0 = time.perf_counter()
            probe_runner = OpenAICompatRunner(base_url, model=_MODEL_ID, preflight=True)
            print(f"[PASS] Preflight over real TCP socket in {(time.perf_counter() - t0)*1000:.1f} ms "
                  f"(validated={probe_runner.validated})")

            # Warm decoder context + stores once before timing sweeps.
            cg_warm = CellGemma(probe_runner, source=source)
            cg_warm.context("k562").control(0)
            cg_warm.predict(GeneKnockdown("G00000"), decoder="k562")

            # --- 2. Concurrency sweep + out-of-order slot alignment ---
            print(f"\n=== Concurrency sweep ({n_requests} full-scale 18,238-gene requests each) ===")
            print(f"{'conc':>5} | {'wall_s':>7} | {'req/s':>7} | {'peak_in_flight':>14} | {'p50_ms':>7} | {'p95_ms':>7} | {'aligned':>7}")
            print("-" * 74)

            requests = [
                PredictionRequest(
                    GeneKnockdown(f"G{i:05d}"),
                    decoder="k562",
                    control_index=i % _N_CONTROLS,
                    tag=f"req-{i}",
                )
                for i in range(n_requests)
            ]

            for conc in concurrencies:
                server.reset_stats(fail_503_rate=0.0, truncate_genes=set())
                runner = OpenAICompatRunner(
                    base_url,
                    model=_MODEL_ID,
                    max_concurrency=conc,
                    preflight=True,
                )
                # Reset stats after preflight so counts reflect the batch only.
                server.reset_stats(fail_503_rate=0.0, truncate_genes=set())
                cg = CellGemma(runner, source=source)

                t0 = time.perf_counter()
                outcomes = cg.predict_many(requests, generation=GenerationConfig(do_sample=False))
                wall_s = time.perf_counter() - t0

                assert len(outcomes) == n_requests
                for i, out in enumerate(outcomes):
                    assert isinstance(out, Prediction), f"slot {i} failed unexpectedly: {out}"
                    assert out.tag == f"req-{i}"
                    expected_gene = f"G{i:05d}"
                    assert out.response.calls[0].symbol == expected_gene, (
                        f"SLOT MISALIGNMENT at {i}: expected {expected_gene}, got {out.response.calls[0].symbol}"
                    )
                    # Verify duplicate counting held (server emitted +Gxxxxx twice)
                    assert out.response.report.decoder_n_up == 3
                    assert len(out.response.up) == 2

                assert server.stats.peak_in_flight <= conc, (
                    f"concurrency exceeded bound: {server.stats.peak_in_flight} > {conc}"
                )
                if n_requests >= conc * 2:
                    assert server.stats.peak_in_flight >= max(1, int(conc * 0.75)), (
                        f"concurrency did not saturate: peak {server.stats.peak_in_flight} vs {conc}"
                    )

                lats = sorted(server.stats.completion_latencies_ms)
                p50 = statistics.median(lats)
                p95 = lats[int(0.95 * (len(lats) - 1))]
                print(
                    f"{conc:>5} | {wall_s:>7.2f} | {n_requests / wall_s:>7.1f} | "
                    f"{server.stats.peak_in_flight:>14} | {p50:>7.1f} | {p95:>7.1f} | {'100%':>7}"
                )

            # --- 3. Chaos test: retries (503) + mixed validation errors + truncations + AnnData ---
            print("\n=== Chaos test (10% transient 503s + mixed failures + truncations + AnnData) ===")
            truncate_set = {"G00007", "G00051", "G00099"}
            server.reset_stats(fail_503_rate=0.10, truncate_genes=truncate_set)
            chaos_runner = OpenAICompatRunner(
                base_url,
                model=_MODEL_ID,
                max_concurrency=16,
                max_retries=2,
                preflight=True,
            )
            # Speed up backoff slightly for local chaos run while still exercising retry path.
            chaos_runner._BACKOFF_S = 0.02  # noqa: SLF001
            server.reset_stats(fail_503_rate=0.10, truncate_genes=truncate_set)

            chaos_requests: list[PredictionRequest] = []
            expected_kinds: dict[int, type[Exception] | None] = {}
            for i in range(120):
                if i == 0:
                    # Non-prefix failure at slot 0: wrong modality
                    chaos_requests.append(
                        PredictionRequest(
                            SmallMolecule("DrugX", smiles="CC", concentration="1"),
                            decoder="k562",
                            tag=f"bad-mod-{i}",
                        )
                    )
                    expected_kinds[i] = DecoderModalityError
                elif i == 33:
                    chaos_requests.append(
                        PredictionRequest(GeneKnockdown("NOT_IN_KG"), decoder="k562", tag=f"bad-kg-{i}")
                    )
                    expected_kinds[i] = MissingKGSentenceError
                elif i == 67:
                    chaos_requests.append(
                        PredictionRequest(
                            GeneKnockdown("G00067"), decoder="k562", control_index=999, tag=f"bad-idx-{i}"
                        )
                    )
                    expected_kinds[i] = ValidationError
                else:
                    gene = f"G{i:05d}"
                    chaos_requests.append(
                        PredictionRequest(
                            GeneKnockdown(gene),
                            decoder="k562",
                            control_index=i % _N_CONTROLS,
                            tag=f"chaos-{i}",
                        )
                    )
                    expected_kinds[i] = TruncatedOutputError if gene in truncate_set else None

            tracemalloc.start()
            t0 = time.perf_counter()
            cg_chaos = CellGemma(chaos_runner, source=source)
            chaos_out = cg_chaos.predict_many(chaos_requests, on_error="return")
            chaos_wall = time.perf_counter() - t0

            valid_preds: list[Prediction] = []
            for i, out in enumerate(chaos_out):
                exp = expected_kinds[i]
                if exp is None:
                    assert isinstance(out, Prediction), f"slot {i} unexpectedly failed: {out}"
                    assert out.tag == f"chaos-{i}"
                    assert out.response.calls[0].symbol == f"G{i:05d}"
                    valid_preds.append(out)
                else:
                    assert isinstance(out, PredictionFailure), f"slot {i} should have failed with {exp}"
                    assert isinstance(out.error, exp), (
                        f"slot {i} raised {type(out.error).__name__}, expected {exp.__name__}"
                    )

            t_ad = time.perf_counter()
            adata = predictions_to_anndata(valid_preds)
            ad_ms = (time.perf_counter() - t_ad) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            assert adata.shape == (len(valid_preds), _N_GENES)
            print(
                f"[PASS] Chaos batch: {len(valid_preds)}/{len(chaos_requests)} succeeded, "
                f"{len(chaos_requests) - len(valid_preds)} expected failures in exact slots"
            )
            print(
                f"[PASS] Survived {server.stats.injected_503s} injected HTTP 503 retries "
                f"in {chaos_wall:.2f}s"
            )
            print(
                f"[PASS] predictions_to_anndata({adata.shape}) in {ad_ms:.1f} ms; "
                f"peak Python allocation {peak_bytes / (1024 * 1024):.1f} MiB"
            )
        finally:
            server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local real-socket stress test for cellgemma-kit")
    parser.add_argument("--requests", type=int, default=160, help="Requests per concurrency level")
    parser.add_argument(
        "--concurrencies",
        type=str,
        default="1,8,16,32",
        help="Comma-separated max_concurrency values to sweep",
    )
    parser.add_argument("--min-latency-ms", type=float, default=10.0)
    parser.add_argument("--max-latency-ms", type=float, default=35.0)
    args = parser.parse_args()
    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    run_benchmark(args.requests, concs, args.min_latency_ms, args.max_latency_ms)


if __name__ == "__main__":
    main()
