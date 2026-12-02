import subprocess
import sys

# Which names bite depends on the environment. In the dev venv anndata, httpx2 and
# huggingface_hub are installed, so those three are live assertions; torch, transformers and
# httpx (the old name of the http extra's package) are not, so for them an eager import would
# still fail this test, but as a subprocess.CalledProcessError under check=True (the
# ModuleNotFoundError is in the subprocess stderr), not as a non-empty list. (An earlier
# version listed names that nothing here installs and read as if it could fail; anndata was
# one of them until it joined the dev group.) Keep the full list for CI and users with the
# extras installed.
_HEAVY = ("torch", "transformers", "httpx", "httpx2", "anndata", "huggingface_hub")


def _run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_importing_package_pulls_no_heavy_dependency() -> None:
    code = f"import sys, cellgemma_kit; print([m for m in {_HEAVY!r} if m in sys.modules])"
    assert _run(code) == "[]"


def test_the_hub_source_is_still_importable_from_assets_but_only_on_demand() -> None:
    code = (
        "import sys; import cellgemma_kit.assets as a; "
        "before = 'huggingface_hub' in sys.modules; "
        "print(before, a.HubSource.__name__, 'huggingface_hub' in sys.modules)"
    )
    assert _run(code) == "False HubSource True"
