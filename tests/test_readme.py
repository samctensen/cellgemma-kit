"""The README's code must at least name things that exist."""

import ast
import importlib
import re
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"
_BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_the_readme_has_python_examples() -> None:
    assert len(_BLOCKS) >= 3


@pytest.mark.parametrize("block", _BLOCKS)
def test_every_name_a_readme_example_imports_exists(block: str) -> None:
    for node in ast.parse(block).body:
        if isinstance(node, ast.ImportFrom) and node.module:
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module} has no {alias.name}"
