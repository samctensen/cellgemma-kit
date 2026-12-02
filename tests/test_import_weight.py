import subprocess
import sys


def test_importing_package_pulls_no_heavy_dependency() -> None:
    code = (
        "import sys, cellgemma_kit; "
        "print([m for m in ('torch','transformers','httpx','anndata') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
