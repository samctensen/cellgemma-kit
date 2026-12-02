"""Integration tier: the real pinned model repo. Run with ``pytest -m network``."""

import json

import huggingface_hub
import numpy as np
import pytest

from cellgemma_kit.assets import default_source
from cellgemma_kit.context import load_context
from cellgemma_kit.decoder import DecoderConfig
from cellgemma_kit.errors import AssetNotFoundError
from cellgemma_kit.registry import DECODERS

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
    # The sizes quoted by profile_from_anndata(counts=True) on a control-less decoder were
    # measured once by hand. This ties the words to the data: the real controls must still sum
    # to them, for every cell.
    from cellgemma_kit.anndata import _library_target  # noqa: PLC0415  # pyright: ignore[reportPrivateUsage]
    from cellgemma_kit.errors import ProfileError  # noqa: PLC0415

    source = default_source()
    bare = load_context("sciplex", source=source)
    with pytest.raises(ProfileError) as exc:
        _library_target(bare, None, [])
    message = str(exc.value)
    for decoder in ("k562", "tahoe"):
        ctx = load_context(decoder, source=source)
        sizes = {
            round(float(np.expm1(ctx.control(i).expression.astype(np.float64)).sum()))
            for i in range(ctx.n_controls)
        }
        assert len(sizes) == 1, f"{decoder} controls no longer share one library size: {sizes}"
        assert f"{sizes.pop()} for {decoder}" in message


@pytest.mark.parametrize("decoder", sorted(DECODERS))
def test_every_registered_decoder_loads_from_the_real_repo(decoder: str) -> None:
    # A registry typo, a repo-side change, or a case collision in a mixed-case key file would
    # otherwise first be found by a user.
    ctx = load_context(decoder, source=default_source())
    assert ctx.decoder.config == DecoderConfig(12, (32, 32, 32))
    assert ctx.decoder.dataset == decoder
    assert len(ctx.genes) == len(ctx.mean_delta)


def test_a_warm_cache_loads_a_context_with_the_hub_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    source = default_source()
    online = load_context("k562", source=source)  # warms the cache
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # huggingface_hub reads the variable once at import, so set its constant too, then prove
    # offline mode is really in force: a file that was never cached cannot be fetched.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(AssetNotFoundError) as refused:
        default_source().path("never-cached-file.json")
    offline_errors = (
        huggingface_hub.errors.LocalEntryNotFoundError,
        huggingface_hub.errors.OfflineModeIsEnabled,
    )
    assert isinstance(refused.value.__cause__, offline_errors)
    offline = load_context("k562", source=default_source())
    assert offline.genes.fingerprint == online.genes.fingerprint
