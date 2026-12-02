#!/usr/bin/env python3
"""Run cellgemma-kit GPU stress & parity harness on a Modal L40S GPU.

One-time setup on your Mac:
    pip install modal
    modal setup

Run (downloads weights once into a persistent Modal Volume, runs Gates 1-5 + parity,
writes the full JSON report back into scratch/ on your Mac, and auto-terminates):
    modal run scripts/gpu_stress_modal.py
    modal run scripts/gpu_stress_modal.py --requests 160 --concurrencies 1,8,16,32 --all-decoders

Quick smoke test first (fast, ~2 minutes once weights are cached):
    modal run scripts/gpu_stress_modal.py --requests 16 --concurrencies 1,8

Interactive debugging if vLLM fails to load Gemma-4:
    modal shell scripts/gpu_stress_modal.py::run_stress
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "google/cellgemma-e4b"
DEFAULT_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"

app = modal.App("cellgemma-kit-gpu-stress")

cache_vol = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)

# Heavy dependencies live in the cached base layer; local src/ and scripts/ are added last
# so editing code never invalidates the vLLM image build.
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .pip_install(
        "vllm",
        "accelerate",
        "httpx2",
        "anndata",
        "safetensors",
        "filelock",
        "hf-xet",
        "huggingface_hub",
        "numpy",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "CELLGEMMA_KIT_CACHE": "/cache/cellgemma-kit",
            "VLLM_CACHE_ROOT": "/cache/vllm",
            "PYTHONPATH": "/app/src",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src"), "/app/src")
    .add_local_dir(str(REPO_ROOT / "scripts"), "/app/scripts")
)


def _wait_for_server(proc: subprocess.Popen[str], url: str, timeout_s: float = 600.0) -> None:
    """Poll /v1/models until the server answers 200 or the subprocess exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Inference server exited early with code {rc} (see logs above)")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Inference server did not become ready at {url} within {timeout_s:.0f}s")


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    print("\nShutting down inference server to free GPU memory...")
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=30.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10.0)
    time.sleep(3.0)  # allow CUDA driver to reclaim VRAM


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/cache": cache_vol},
    timeout=60 * 45,
)
def run_stress(
    *,
    requests: int = 16,
    concurrencies: str = "8,16",
    parity_max_tokens: int = 2048,
    all_decoders: bool = True,
    skip_parity: bool = False,
    only_batch_check: bool = False,
    hf_token: str | None = None,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.90,
) -> dict[str, object]:
    env = os.environ.copy()
    # Avoid FlashInfer JIT nvcc flag mismatch on CUDA 12.4 (--compress-mode=size needs CUDA 12.8+);
    # falls back cleanly to vLLM's native PyTorch top-k/top-p sampler with zero JIT delay.
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if hf_token:
        env["HF_TOKEN"] = hf_token

    if only_batch_check:
        batch_json = Path("/tmp/batch_check.json")
        subprocess.run(
            [
                sys.executable,
                "/app/scripts/gpu_stress.py",
                "--phase",
                "batch-check",
                "--parity-max-tokens",
                str(parity_max_tokens),
                "--out",
                str(batch_json),
            ],
            env=env,
            check=True,
        )
        cache_vol.commit()
        return json.loads(batch_json.read_text(encoding="utf-8"))

    served_json = Path("/tmp/served.json")
    final_json = Path("/tmp/report.json")
    base_url = "http://127.0.0.1:8000/v1"

    cmd = [
        "vllm",
        "serve",
        DEFAULT_REPO,
        "--revision",
        DEFAULT_REVISION,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    print(f"Launching vLLM: {' '.join(cmd)}", flush=True)
    # Stream directly to stdout/stderr so any Gemma-4 architecture or tokenizer error is visible live.
    server = subprocess.Popen(cmd, env=env, text=True)

    try:
        _wait_for_server(server, f"{base_url}/models", timeout_s=600.0)
        print("vLLM is ready; committing downloaded weights to persistent Volume...", flush=True)
        cache_vol.commit()

        served_cmd = [
            sys.executable,
            "/app/scripts/gpu_stress.py",
            "--phase",
            "served",
            "--base-url",
            base_url,
            "--model",
            DEFAULT_REPO,
            "--server-label",
            "vllm",
            "--requests",
            str(requests),
            "--concurrencies",
            concurrencies,
            "--parity-max-tokens",
            str(parity_max_tokens),
            "--out",
            str(served_json),
        ]
        if all_decoders:
            served_cmd.append("--all-decoders")
        subprocess.run(served_cmd, env=env, check=True)
    finally:
        _stop_server(server)
        cache_vol.commit()

    if skip_parity:
        return json.loads(served_json.read_text(encoding="utf-8"))

    parity_cmd = [
        sys.executable,
        "/app/scripts/gpu_stress.py",
        "--phase",
        "parity",
        "--served-json",
        str(served_json),
        "--out",
        str(final_json),
    ]
    subprocess.run(parity_cmd, env=env, check=True)
    cache_vol.commit()
    return json.loads(final_json.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    requests: int = 16,
    concurrencies: str = "8,16",
    parity_max_tokens: int = 2048,
    all_decoders: bool = True,
    skip_parity: bool = False,
    only_batch_check: bool = False,
) -> None:
    hf_token = os.environ.get("HF_TOKEN")
    report = run_stress.remote(
        requests=requests,
        concurrencies=concurrencies,
        parity_max_tokens=parity_max_tokens,
        all_decoders=all_decoders,
        skip_parity=skip_parity,
        only_batch_check=only_batch_check,
        hf_token=hf_token,
    )

    out_dir = REPO_ROOT / "scratch"
    out_dir.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = "gpu-batch-check" if only_batch_check else "gpu-stress"
    out_file = out_dir / f"{prefix}-{stamp}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote local report to {out_file}")
    md = report.get("support_matrix_markdown")
    if isinstance(md, str):
        print("\n" + md)
