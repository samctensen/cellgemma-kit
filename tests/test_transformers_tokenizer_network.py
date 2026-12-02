"""The real tokenizer, against the production start-up check.

Marked ``network`` because it downloads the pinned tokenizer, and skipped where
``transformers`` is absent — which includes this project's own dev environment, since
``import cellgemma_kit`` must not pull it in. A visible skip is honest; a vacuous pass is not.
Run it where the ``[torch]`` extra is installed:

    pytest -m network tests/test_transformers_tokenizer_network.py

It calls ``_prove_tokenizer`` directly, which is the point: that function *is* the start-up
check, and reaching it through ``TransformersRunner()`` would load 15 GB of weights to test
something that needs only the tokenizer.
"""
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from typing import Any

import pytest

from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION, TURN_PREFIX, TURN_SUFFIX
from cellgemma_kit.runners.base import CANARY, CANARY_TOKENS, STOP_TOKEN
from cellgemma_kit.runners.transformers import _encode, _prove_tokenizer

pytestmark = pytest.mark.network

transformers = pytest.importorskip("transformers", reason="needs the [torch] extra")

_PAIR = (f"{TURN_PREFIX}+MYC{TURN_SUFFIX}", f"{TURN_PREFIX}+TP53 -MYC -BRCA1{TURN_SUFFIX}")


@pytest.fixture(scope="module")
def real_tokenizer() -> Any:  # noqa: ANN401 - a transformers tokenizer, untyped upstream
    tok = transformers.AutoTokenizer.from_pretrained(DEFAULT_REPO, revision=DEFAULT_REVISION)
    tok.padding_side = "left"
    return tok


def test_the_production_check_passes_against_the_real_tokenizer(real_tokenizer: Any) -> None:  # noqa: ANN401
    """Guarantees 1-3 of design section 5.1, proved by the code the runner actually runs."""
    (eos, turn), pad = _prove_tokenizer(real_tokenizer)
    assert eos != turn
    assert pad is not None


def test_the_canary_takes_exactly_four_tokens_in_the_real_tokenizer(real_tokenizer: Any) -> None:  # noqa: ANN401
    """CANARY_TOKENS is measured from this tokenizer, not from a JSON file beside it."""
    ids = _encode(real_tokenizer, CANARY)
    assert len(ids) == CANARY_TOKENS
    assert list(real_tokenizer.convert_ids_to_tokens(ids)) == ["+", "TP53", "▁-", "MYC"]


def test_the_stop_token_is_one_token_and_an_unknown_one_is_handled(real_tokenizer: Any) -> None:  # noqa: ANN401
    assert isinstance(real_tokenizer.convert_tokens_to_ids(STOP_TOKEN), int)
    unknown = real_tokenizer.convert_tokens_to_ids("<not-a-token-zzz>")
    assert unknown is None or unknown == real_tokenizer.unk_token_id


def test_a_real_batch_carries_only_the_keywords_generate_accepts(real_tokenizer: Any) -> None:  # noqa: ANN401
    """A tokenizer also emitting e.g. token_type_ids would break ``generate(**batch)``."""
    batch = real_tokenizer(list(_PAIR), add_special_tokens=False, padding=True, return_tensors="pt")
    assert set(batch.keys()) == {"input_ids", "attention_mask"}
    assert hasattr(batch, "to")


def test_padding_is_applied_on_the_left(real_tokenizer: Any) -> None:  # noqa: ANN401
    """Right padding would put pad ids before real tokens in the shorter row."""
    batch = real_tokenizer(list(_PAIR), add_special_tokens=False, padding=True, return_tensors="pt")
    mask = [int(v) for v in batch["attention_mask"][0].tolist()]
    assert mask == sorted(mask), f"padding is not on the left: {mask}"
    assert mask[0] == 0, "the shorter row should have been padded at all"
