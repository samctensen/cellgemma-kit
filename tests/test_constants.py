import hashlib

from cellgemma_kit.constants import (
    DEFAULT_REVISION,
    PREAMBLE,
    PREAMBLE_SHA256,
    TASK_MEAN_GLOBAL_RESIDUAL,
)


def test_preamble_hash_pins_exact_bytes() -> None:
    assert hashlib.sha256(PREAMBLE.encode()).hexdigest() == PREAMBLE_SHA256


def test_preamble_opens_with_card_wording() -> None:
    assert PREAMBLE.startswith(
        "Examine how the single-cell sample, captured in 'Source:', responds"
    )


def test_default_revision_is_a_full_sha() -> None:
    assert len(DEFAULT_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in DEFAULT_REVISION)


def test_task_one_hot_is_seven_zeros_then_one() -> None:
    assert TASK_MEAN_GLOBAL_RESIDUAL == (0.0,) * 7 + (1.0,)
