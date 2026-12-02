"""Integration tier: the real pinned model repo. Run with ``pytest -m network``."""

import json

import numpy as np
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


def test_the_measured_library_sizes_named_in_the_error_are_the_real_ones() -> None:
    # The sizes quoted by ProfileTargetUnknownError were measured once by hand. This ties the
    # words to the data: the real controls must still sum to them, for every cell.
    from cellgemma_kit.errors import ProfileTargetUnknownError  # noqa: PLC0415

    message = str(ProfileTargetUnknownError("x"))
    source = default_source()
    for decoder in ("k562", "tahoe"):
        ctx = load_context(decoder, source=source)
        sizes = {
            round(float(np.expm1(ctx.control(i).expression.astype(np.float64)).sum()))
            for i in range(ctx.n_controls)
        }
        assert len(sizes) == 1, f"{decoder} controls no longer share one library size: {sizes}"
        assert f"{sizes.pop()} for {decoder}" in message
