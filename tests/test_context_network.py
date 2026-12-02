"""Integration tier: the real pinned model repo. Run with ``pytest -m network``."""

import json

import pytest

from cellgemma_kit.assets import default_source
from cellgemma_kit.context import load_context

pytestmark = pytest.mark.network


@pytest.mark.parametrize("decoder", ["k562", "tahoe"])
def test_real_contexts_cross_validate_and_have_uppercase_keys(decoder: str) -> None:
    source = default_source()
    ctx = load_context(decoder, source=source)
    keys = list(json.loads(source.path(f"decoders/{decoder}/mean_delta_global.json").read_text()))
    # Pinned fact: the controls store uppercases at transcode, so a case-only disagreement with
    # the mean-delta keys would be invisible to the cross-check. Uppercase keys make it unreachable.
    assert all(k == k.upper() for k in keys)
    assert ctx.genes.symbols == tuple(keys)
    profile = ctx.control(0)  # forces the cross-validation against controls_sample.json
    assert profile.genes.fingerprint == ctx.genes.fingerprint
    assert ctx.n_controls == 100
    assert profile.label
