import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from cellgemma_kit.decoder import DecoderConfig, ExpressionDecoder, load_file
from cellgemma_kit.errors import (
    AssetSchemaError,
    DecoderInputValueError,
    DecoderNumericError,
    DecoderShapeError,
    DecoderWeightValueError,
    ValidationError,
)

GOLDEN = Path(__file__).parent / "fixtures" / "golden"
CONFIG = GOLDEN / "k562_config.json"
WEIGHTS = GOLDEN / "k562_model.safetensors"

# Private on purpose: only __call__ validates inputs, so tests drive the bare transform here.
_output_transform = ExpressionDecoder._output_transform  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(scope="module")
def decoder() -> ExpressionDecoder:
    return ExpressionDecoder.from_files(CONFIG, WEIGHTS)


@pytest.mark.parametrize("case", ["n10", "n200", "n0"])
def test_numpy_port_matches_torch_reference(decoder: ExpressionDecoder, case: str) -> None:
    feats, ctrl, expected = (
        np.load(GOLDEN / f"decoder_{case}_{n}.npy") for n in ("feats", "ctrl", "out")
    )
    got = decoder(feats, ctrl)
    assert got.shape == expected.shape
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)


def test_parity_goldens_exercise_both_output_branches(decoder: ExpressionDecoder) -> None:
    # Guard against a parity test that passes because every row takes the same branch.
    feats, ctrl = (np.load(GOLDEN / f"decoder_n200_{n}.npy") for n in ("feats", "ctrl"))
    out = decoder(feats, ctrl)
    assert out.std() > 1e-4  # not a constant output
    assert (out > 1e-3).any()
    assert (out < 0).any()  # the negative branch, not just a small positive logit


def test_config_matches_the_checkpoint() -> None:
    assert DecoderConfig.from_file(CONFIG) == DecoderConfig(12, (32, 32, 32))


def test_bn0_and_mlp0_alias_each_other_in_the_checkpoint() -> None:
    weights = load_file(WEIGHTS)
    for field in ("weight", "bias", "running_mean", "running_var"):
        np.testing.assert_array_equal(weights[f"bn0.{field}"], weights[f"mlp.0.{field}"])


def test_empty_input_returns_empty_without_error(decoder: ExpressionDecoder) -> None:
    out = decoder(np.zeros((0, 12), np.float32), np.zeros((0,), np.float32))
    assert out.shape == (0,)
    assert out.dtype == np.float32


def test_feature_width_mismatch_raises(decoder: ExpressionDecoder) -> None:
    with pytest.raises(DecoderShapeError, match="12") as info:
        decoder(np.zeros((3, 11), np.float32), np.zeros((3,), np.float32))
    assert isinstance(info.value, ValidationError)
    assert info.value.actual == (3, 11)


def test_control_length_mismatch_raises(decoder: ExpressionDecoder) -> None:
    with pytest.raises(DecoderShapeError, match="control"):
        decoder(np.zeros((3, 12), np.float32), np.zeros((2,), np.float32))


def test_non_finite_inputs_raise(decoder: ExpressionDecoder) -> None:
    feats = np.zeros((2, 12), np.float32)
    ctrl = np.zeros((2,), np.float32)
    feats[1, 3] = np.nan
    with pytest.raises(DecoderInputValueError, match="features"):
        decoder(feats, ctrl)
    ctrl[0] = np.inf
    with pytest.raises(DecoderInputValueError, match="control"):
        decoder(np.zeros((2, 12), np.float32), ctrl)


def test_float64_beyond_float32_range_is_refused_not_overflowed(
    decoder: ExpressionDecoder,
) -> None:
    feats = np.zeros((1, 12), np.float64)
    feats[0, 0] = 1e300
    with pytest.raises(DecoderInputValueError, match="features"):
        decoder(feats, np.zeros((1,), np.float64))  # pyright: ignore[reportArgumentType]


def test_large_negative_logit_does_not_overflow(decoder: ExpressionDecoder) -> None:
    out = decoder(np.full((1, 12), -1e6, np.float32), np.array([1e-9], np.float32))
    assert np.isfinite(out).all()


def test_large_positive_logit_with_large_control_does_not_overflow(
    decoder: ExpressionDecoder,
) -> None:
    out = decoder(np.full((1, 12), 1e6, np.float32), np.array([12.0], np.float32))
    assert np.isfinite(out).all()


def test_delta_never_takes_expression_below_zero(
    decoder: ExpressionDecoder,
) -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(0, 5, (500, 12)).astype(np.float32)
    ctrl = rng.uniform(0, 8, 500).astype(np.float32)
    # The output is a delta on the control: baseline + delta stays non-negative.
    assert (ctrl + decoder(feats, ctrl) >= -1e-5).all()


def test_missing_tensor_is_a_schema_error() -> None:
    weights = load_file(WEIGHTS)
    del weights["mlp.3.weight"]
    with pytest.raises(AssetSchemaError, match=r"mlp\.3\.weight"):
        ExpressionDecoder(DecoderConfig(12, (32, 32, 32)), weights)


def test_wrong_tensor_shape_is_a_schema_error() -> None:
    with pytest.raises(AssetSchemaError, match="shape"):
        ExpressionDecoder(DecoderConfig(11, (32, 32, 32)), load_file(WEIGHTS))


def test_diverging_bn_aliases_are_a_schema_error() -> None:
    weights = load_file(WEIGHTS)
    weights["bn0.bias"] = weights["bn0.bias"] + np.float32(1.0)
    with pytest.raises(AssetSchemaError, match=r"bn0\.bias"):
        ExpressionDecoder(DecoderConfig(12, (32, 32, 32)), weights)


def test_bad_config_is_a_schema_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"input_dim": "12", "hidden_dims": [32]}')
    with pytest.raises(AssetSchemaError, match="input_dim"):
        DecoderConfig.from_file(path)


def _card_transform(x: float, control: float) -> float:
    """The model card's output transform in float64 scalars, written independently of the port."""
    eps = 1e-6
    ctrl_safe = control - eps if x >= 0 else control + eps
    exp_term = min(x / ctrl_safe, 88.0)
    neg_delta = ctrl_safe * (math.exp(exp_term) - 1.0)
    return (x if x > 0 else neg_delta) + eps


_TRANSFORM_GRID = [
    (x, c) for x in (-3.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 3.0) for c in (0.0, 1e-4, 0.3, 2.0, 9.0)
]


@pytest.mark.parametrize(("x", "control"), _TRANSFORM_GRID)
def test_output_transform_matches_the_card_formula(x: float, control: float) -> None:
    # Tighter than the 1e-5 golden parity, which cannot see the 1e-6 epsilons; 3e-7 is the float32
    # floor of exp(x) - 1 for small x.
    got = _output_transform(np.array([x], np.float32), np.array([control], np.float32))
    np.testing.assert_allclose(got, [_card_transform(x, control)], rtol=2e-6, atol=3e-7)


def test_unexpressed_baseline_with_negative_logit_predicts_zero_not_a_blowup() -> None:
    # control == 0 is the common case (a gene off in the baseline). The control must be pushed
    # to +eps for negative logits, or the exponential argument flips sign and explodes.
    got = _output_transform(np.array([-0.5], np.float32), np.zeros(1, np.float32))
    np.testing.assert_allclose(got, [0.0], atol=1e-9)


def test_exponent_clamp_matches_the_card() -> None:
    # A negative control makes x / ctrl_safe positive and large; the card clamps it at 88.
    x, control = -1.0, -0.01
    got = _output_transform(np.array([x], np.float32), np.array([control], np.float32))
    np.testing.assert_allclose(got, [_card_transform(x, control)], rtol=1e-5)


def test_large_positive_logit_with_large_control_returns_the_logit() -> None:
    # x / c clamps to 88 and exp(88) * 5 exceeds float32; the positive branch returns x untouched.
    got = _output_transform(np.array([500.0], np.float32), np.array([5.0], np.float32))
    np.testing.assert_allclose(got, [500.0 + 1e-6], rtol=1e-6)


def test_non_finite_result_raises_instead_of_returning_garbage() -> None:
    # Only reachable with a negative control, which no log1p expression has; the guard exists so
    # that if it ever happens the caller hears about it.
    with pytest.raises(DecoderNumericError, match="output"):
        _output_transform(np.array([-500.0], np.float32), np.array([-5.0], np.float32))


def test_decoder_call_emits_no_numpy_warnings_on_extreme_inputs(decoder: ExpressionDecoder) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (-1e30, 1e30):
            decoder(np.full((2, 12), value, np.float32), np.array([0.0, 15.0], np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_logit_raises_rather_than_collapsing_to_epsilon(bad: float) -> None:
    # NaN fails x>0, x>=0 and x<=0 alike; without the guard it comes out as exactly 1e-6.
    with pytest.raises(DecoderNumericError, match="logits"):
        _output_transform(np.array([bad], np.float32), np.ones(1, np.float32))


def test_negative_control_is_refused(decoder: ExpressionDecoder) -> None:
    with pytest.raises(DecoderInputValueError, match="negative") as info:
        decoder(np.zeros((2, 12), np.float32), np.array([1.0, -0.01], np.float32))
    assert info.value.what == "control"
    assert info.value.count == 1


def test_overflow_from_huge_finite_features_is_a_library_error(decoder: ExpressionDecoder) -> None:
    with pytest.raises(DecoderNumericError):
        decoder(np.full((1, 12), 3e38, np.float32), np.ones(1, np.float32))


@pytest.mark.parametrize("tensor", ["mlp.1.weight", "mlp.7.bias", "mlp.0.running_mean"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_weights_are_refused_at_load(tensor: str, bad: float) -> None:
    weights = load_file(WEIGHTS)
    weights[tensor] = weights[tensor].copy()
    weights[tensor].flat[0] = bad
    with pytest.raises(DecoderWeightValueError, match=r"not finite"):
        ExpressionDecoder(DecoderConfig(12, (32, 32, 32)), weights)


def test_negative_running_variance_is_refused_at_load() -> None:
    weights = load_file(WEIGHTS)
    weights["mlp.0.running_var"] = weights["mlp.0.running_var"].copy()
    weights["mlp.0.running_var"][2] = -1.0
    with pytest.raises(DecoderWeightValueError, match="negative"):
        ExpressionDecoder(DecoderConfig(12, (32, 32, 32)), weights)
