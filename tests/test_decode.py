import copy
import importlib.metadata
import json
import pickle
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from cellgemma_kit import prediction as prediction_module
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.constants import TASK_MEAN_GLOBAL_RESIDUAL
from cellgemma_kit.context import DecoderContext, load_context
from cellgemma_kit.decoder import ExpressionDecoder, Float32Array, decode, featurize
from cellgemma_kit.errors import CellGemmaKitWarning, ContextMismatchError, TruncatedOutputError
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.parse import parse_response
from cellgemma_kit.perturbations import GeneKnockdown, RawPerturbation
from cellgemma_kit.prediction import Prediction
from cellgemma_kit.profile import CellProfile
from cellgemma_kit.prompt import Prompt, build_prompt
from cellgemma_kit.runners import GenerationConfig
from mini_repo import MINI_REPO_DIR

APrompt = Callable[[DecoderContext], Prompt]


def test_feature_row_layout_is_is_up_rank_nup_ndown_then_task_one_hot(
    small_index: GeneIndex,
) -> None:
    r = parse_response("+MYC -TP53", small_index, finish_reason="stop")
    f = featurize(r)
    assert f.shape == (2, 12)
    assert list(f[0]) == [1.0, 0.0, 1.0, 1.0, *TASK_MEAN_GLOBAL_RESIDUAL]
    assert list(f[1]) == [0.0, 0.0, 1.0, 1.0, *TASK_MEAN_GLOBAL_RESIDUAL]


def test_featurize_passes_the_card_rows_through_where_len_up_and_n_up_differ(
    small_index: GeneIndex,
) -> None:
    # Mandatory parity test. The card emits 3 rows here (MYC@0, MYC@1, EGFR@2) and the
    # kit 2 (MYC@0, EGFR@2), and n_up is 3 in both -- len(r.up) is 2 and is NOT the
    # count the decoder is given. Parity against the card's own loop is already pinned
    # at the decoder_features level in tests/test_parse.py; what this pins is that
    # featurize passes those rows through unchanged and only appends the one-hot.
    r = parse_response("+MYC +MYC +EGFR", small_index, finish_reason="stop")
    assert len(r.up) == 2
    assert r.report.decoder_n_up == 3
    f = featurize(r)
    assert f.shape == (2, 12)
    assert f.dtype == np.float32
    np.testing.assert_allclose(f[:, :4], [[1.0, 0.0, 3.0, 0.0], [1.0, 2.0, 3.0, 0.0]])
    np.testing.assert_allclose(f[0, 4:], TASK_MEAN_GLOBAL_RESIDUAL)


def test_featurize_of_an_empty_response_is_an_empty_12_wide_matrix(small_index: GeneIndex) -> None:
    with pytest.warns(CellGemmaKitWarning):
        r = parse_response("", small_index, finish_reason="stop", strict=False)
    assert featurize(r).shape == (0, 12)


def test_decode_uses_the_baseline_not_the_raw_control_as_decoder_input(
    mini_ctx: DecoderContext, a_prompt: APrompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Float32Array] = {}

    def spy(
        _self: ExpressionDecoder, features: Float32Array, control: Float32Array
    ) -> Float32Array:
        seen["ctrl"] = control
        return np.zeros(len(features), dtype=np.float32)

    # __call__ is looked up on the type, so the instance cannot be patched.
    monkeypatch.setattr(ExpressionDecoder, "__call__", spy)
    prompt = a_prompt(mini_ctx)
    decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), prompt, mini_ctx)
    myc = mini_ctx.genes.symbols.index("MYC")
    np.testing.assert_allclose(seen["ctrl"], mini_ctx.baseline(mini_ctx.control(0))[[myc]])
    assert mini_ctx.baseline(mini_ctx.control(0))[myc] != mini_ctx.control(0).expression[myc]


def test_unlisted_genes_get_zero_residual_so_expression_equals_baseline(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    pred = decode(
        parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx
    )
    myc = mini_ctx.genes.symbols.index("MYC")
    others = [i for i in range(len(mini_ctx.genes)) if i != myc]
    np.testing.assert_array_equal(pred.expression[others], pred.baseline[others])
    assert pred.expression[myc] != pred.baseline[myc]


def test_residual_lands_on_the_called_gene_not_on_the_rows_position(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    # The kit's matrix is shorter than the card's, so row index != call index in general.
    r = parse_response("+MYC +MYC -TP53", mini_ctx.genes, finish_reason="stop")
    prompt = a_prompt(mini_ctx)
    pred = decode(r, prompt, mini_ctx)
    myc, tp53 = (mini_ctx.genes.symbols.index(g) for g in ("MYC", "TP53"))
    changed = {i for i in range(len(mini_ctx.genes)) if pred.expression[i] != pred.baseline[i]}
    assert changed == {myc, tp53}

    # And each lands its OWN row's value: the residual is what the decoder gave for that call.
    rows = featurize(r)
    expected = mini_ctx.decoder(rows, prompt.baseline[[myc, tp53]])
    got = pred.expression[[myc, tp53]] - pred.baseline[[myc, tp53]]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_a_repeated_gene_does_not_shift_later_values_onto_the_wrong_genes(
    mini_ctx: DecoderContext, a_prompt: APrompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Row i belongs to call i. With a decoder that returns its row number + 1, the row-position
    # mistake (index a card-shaped array, or pair rows with calls by n_up + n_down) shows as a
    # value on the wrong gene.
    def by_row(_self: ExpressionDecoder, features: Float32Array, _c: Float32Array) -> Float32Array:
        return np.arange(1, len(features) + 1, dtype=np.float32)

    monkeypatch.setattr(ExpressionDecoder, "__call__", by_row)
    r = parse_response("+MYC +MYC +EP300 -TP53", mini_ctx.genes, finish_reason="stop")
    pred = decode(r, a_prompt(mini_ctx), mini_ctx)
    pos = mini_ctx.genes.symbols.index
    delta = pred.expression - pred.baseline
    got = [float(delta[pos(g)]) for g in ("MYC", "EP300", "TP53")]
    np.testing.assert_allclose(got, [1.0, 2.0, 3.0], rtol=1e-5)


def test_lfc_is_expression_minus_control(mini_ctx: DecoderContext, a_prompt: APrompt) -> None:
    pred = decode(
        parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx
    )
    np.testing.assert_array_equal(pred.lfc, pred.expression - pred.control)
    np.testing.assert_array_equal(pred.control, mini_ctx.control(0).expression)
    assert pred.expression.dtype == pred.lfc.dtype == np.float32


def test_decode_refuses_a_prompt_built_for_another_decoder(
    mini_ctx: DecoderContext, mini_ctx_sm: DecoderContext, a_prompt: APrompt
) -> None:
    # tahoe and k562 share a gene list here, so only the decoder name tells them apart.
    assert mini_ctx.genes.fingerprint == mini_ctx_sm.genes.fingerprint
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    with pytest.raises(ContextMismatchError):
        decode(r, a_prompt(mini_ctx_sm), mini_ctx)


def test_decode_refuses_a_prompt_built_for_another_gene_list(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    other = GeneIndex.from_symbols(reversed(mini_ctx.genes.symbols))
    assert other.fingerprint != mini_ctx.genes.fingerprint
    ctx = DecoderContext(
        mini_ctx.spec, mini_ctx.source, other, mini_ctx.mean_delta, mini_ctx.decoder
    )
    # The response matches ctx, so only the prompt's own fingerprint can give this away.
    r = parse_response("+MYC", other, finish_reason="stop")
    with pytest.raises(ContextMismatchError) as exc:
        decode(r, a_prompt(mini_ctx), ctx)
    assert exc.value.what == "prompt gene fingerprint"


@pytest.mark.parametrize("route", ["copy", "deepcopy", "pickle", "replace"])
def test_the_mismatch_guard_holds_for_a_copied_prompt(
    route: str, mini_ctx: DecoderContext, mini_ctx_sm: DecoderContext, a_prompt: APrompt
) -> None:
    prompt = a_prompt(mini_ctx_sm)
    clone = {
        "copy": lambda: copy.copy(prompt),
        "deepcopy": lambda: copy.deepcopy(prompt),
        "pickle": lambda: pickle.loads(pickle.dumps(prompt)),  # noqa: S301
        "replace": lambda: replace(prompt),
    }[route]()
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    with pytest.raises(ContextMismatchError):
        decode(r, clone, mini_ctx)


def test_decode_refuses_a_truncated_response_even_after_a_non_strict_parse(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    with pytest.warns(CellGemmaKitWarning, match="length limit"):
        r = parse_response("+MYC", mini_ctx.genes, finish_reason="length", strict=False)
    assert r.report.truncated
    with pytest.raises(TruncatedOutputError):
        decode(r, a_prompt(mini_ctx), mini_ctx)


@pytest.mark.parametrize("route", ["copy", "deepcopy", "pickle", "replace"])
def test_the_truncation_guard_holds_for_a_copied_response(
    route: str, mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    with pytest.warns(CellGemmaKitWarning, match="length limit"):
        r = parse_response("+MYC", mini_ctx.genes, finish_reason="length", strict=False)
    clone = {
        "copy": lambda: copy.copy(r),
        "deepcopy": lambda: copy.deepcopy(r),
        "pickle": lambda: pickle.loads(pickle.dumps(r)),  # noqa: S301
        "replace": lambda: replace(r),
    }[route]()
    with pytest.raises(TruncatedOutputError):
        decode(clone, a_prompt(mini_ctx), mini_ctx)


def test_an_empty_non_strict_response_decodes_to_the_baseline(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    with pytest.warns(CellGemmaKitWarning):
        r = parse_response("", mini_ctx.genes, finish_reason="stop", strict=False)
    pred = decode(r, a_prompt(mini_ctx), mini_ctx)
    np.testing.assert_array_equal(pred.expression, pred.baseline)


def test_default_provenance_is_honest_about_what_it_does_not_know(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    pred = decode(
        parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx
    )
    p = pred.provenance
    assert (p.runner, p.generation) == ("unspecified", GenerationConfig())
    assert (p.control_origin, p.prompt_validated) == ("bundled_control", True)
    assert (p.repo, p.revision) == (mini_ctx.repo, mini_ctx.revision)
    assert p.genes_fingerprint == mini_ctx.genes.fingerprint
    assert p.kit_version == importlib.metadata.version("cellgemma-kit")


def test_the_recorded_kit_version_is_whatever_kit_version_reports(
    mini_ctx: DecoderContext, a_prompt: APrompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A constant equal to the installed version would pass the metadata assertion above.
    monkeypatch.setattr(prediction_module, "kit_version", lambda: "9.9.9-test")
    pred = decode(
        parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), a_prompt(mini_ctx), mini_ctx
    )
    assert pred.provenance.kit_version == "9.9.9-test"


class _StubKG:
    def sentence(self, gene: str) -> str:
        return f"{gene} is a gene."


def test_a_user_supplied_cell_is_recorded_as_a_user_origin(mini_ctx: DecoderContext) -> None:
    control = mini_ctx.control(0)
    with pytest.warns(CellGemmaKitWarning):
        cell = CellProfile.from_mapping(
            dict(zip(mini_ctx.genes.symbols, control.expression.tolist(), strict=True)),
            mini_ctx.genes,
        )
    assert cell.origin == "user"
    prompt = build_prompt(cell, GeneKnockdown("MYC"), mini_ctx, kg=_StubKG())
    pred = decode(parse_response("+MYC", mini_ctx.genes, finish_reason="stop"), prompt, mini_ctx)
    assert pred.provenance.control_origin == "user"


def test_the_caller_supplies_only_runner_generation_and_runner_validated(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    gen = GenerationConfig(seed=1)
    pred = decode(
        parse_response("+MYC", mini_ctx.genes, finish_reason="stop"),
        a_prompt(mini_ctx),
        mini_ctx,
        runner="fake",
        generation=gen,
    )
    p = pred.provenance
    assert (p.runner, p.generation) == ("fake", gen)
    # Everything else is derived, so there is no way to hand decode a different story.
    assert (p.decoder, p.genes_fingerprint) == (mini_ctx.spec.name, mini_ctx.genes.fingerprint)
    assert (p.repo, p.revision) == (mini_ctx.repo, mini_ctx.revision)
    assert (p.control_origin, p.prompt_validated) == ("bundled_control", True)
    with pytest.raises(TypeError, match="provenance"):
        decode(  # pyright: ignore[reportCallIssue]
            parse_response("+MYC", mini_ctx.genes, finish_reason="stop"),
            a_prompt(mini_ctx),
            mini_ctx,
            provenance=p,  # pyright: ignore[reportCallIssue]
        )


@pytest.mark.parametrize(
    ("raw_prompt", "runner_validated"),
    [(True, True), (False, False), (True, False)],
    ids=["prompt-only", "runner-only", "both"],
)
def test_prompt_validated_is_false_when_either_source_is_unverified(
    mini_ctx: DecoderContext,
    a_prompt: APrompt,
    *,
    raw_prompt: bool,
    runner_validated: bool,
) -> None:
    prompt = (
        build_prompt(
            mini_ctx.control(0), RawPerturbation("Gene knockdown: x", "genetic"), mini_ctx
        )
        if raw_prompt
        else a_prompt(mini_ctx)
    )
    assert prompt.validated is (not raw_prompt)
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    pred = decode(r, prompt, mini_ctx, runner_validated=runner_validated)
    assert pred.provenance.prompt_validated is False


def test_a_validated_prompt_and_runner_record_validated(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    assert decode(r, a_prompt(mini_ctx), mini_ctx).provenance.prompt_validated is True


def test_a_mismatch_error_names_the_quantity_and_both_values(
    mini_ctx: DecoderContext, mini_ctx_sm: DecoderContext, a_prompt: APrompt
) -> None:
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    with pytest.raises(ContextMismatchError) as exc:
        decode(r, a_prompt(mini_ctx_sm), mini_ctx)
    assert (exc.value.what, exc.value.expected, exc.value.actual) == (
        "prompt decoder",
        "k562",
        "tahoe",
    )
    later = load_context("k562", source=LocalDirSource(MINI_REPO_DIR, revision="later"))
    with pytest.raises(ContextMismatchError) as exc:
        decode(r, a_prompt(mini_ctx), later)
    assert (exc.value.what, exc.value.expected, exc.value.actual) == (
        "prompt asset revision",
        "later",
        mini_ctx.revision,
    )


def _pred(ctx: DecoderContext, a_prompt: APrompt, text: str) -> Prediction:
    return decode(parse_response(text, ctx.genes, finish_reason="stop"), a_prompt(ctx), ctx)


def test_to_dict_round_trips_through_json(mini_ctx: DecoderContext, a_prompt: APrompt) -> None:
    pred = _pred(mini_ctx, a_prompt, "+MYC")
    d = json.loads(json.dumps(pred.to_dict()))
    assert d["provenance"]["decoder"] == mini_ctx.spec.name
    assert d["expression"] == pred.expression.tolist()
    assert d["report"]["n_calls"] == 1


def test_to_dict_without_arrays_keeps_report_and_provenance_only(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    d = json.loads(json.dumps(_pred(mini_ctx, a_prompt, "+MYC").to_dict(arrays=False)))
    assert {"provenance", "report", "calls"} <= d.keys()
    assert not {"control", "baseline", "expression", "lfc", "genes"} & d.keys()


def test_top_by_lfc_is_sorted_descending_by_absolute_change(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    pred = _pred(mini_ctx, a_prompt, "+MYC -TP53")
    lfc = pred.lfc
    expected = sorted(range(len(lfc)), key=lambda i: (-abs(float(lfc[i])), i))[:5]
    top = pred.top(5)
    assert [s for s, _ in top] == [mini_ctx.genes.symbols[i] for i in expected]
    assert [v for _, v in top] == [float(lfc[i]) for i in expected]
    # The ordering is by magnitude, not by signed value: a negative change leads a positive one.
    assert any(v < 0 for _, v in top)
    assert any(v > 0 for _, v in top)
    assert [v for _, v in top] != sorted((v for _, v in top), reverse=True)


def test_top_by_rank_lists_only_called_genes_in_the_models_order(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    pred = _pred(mini_ctx, a_prompt, "-TP53 +MYC +EP300")
    assert [s for s, _ in pred.top(10, by="rank")] == ["MYC", "TP53", "EP300"]
    assert [s for s, _ in pred.top(2, by="rank")] == ["MYC", "TP53"]


def test_top_rejects_a_bad_argument(mini_ctx: DecoderContext, a_prompt: APrompt) -> None:
    pred = _pred(mini_ctx, a_prompt, "+MYC")
    with pytest.raises(ValueError, match="non-negative"):
        pred.top(-1)
    with pytest.raises(ValueError, match="by must be"):
        pred.top(1, by="nope")  # pyright: ignore[reportArgumentType]


def _other_genes_agreeing_on_myc(ctx: DecoderContext) -> GeneIndex:
    """A different gene list that still puts MYC at MYC's position (only the last two swap)."""
    symbols = list(ctx.genes.symbols)
    symbols[-1], symbols[-2] = symbols[-2], symbols[-1]
    other = GeneIndex.from_symbols(symbols)
    assert other.fingerprint != ctx.genes.fingerprint
    assert other.symbols.index("MYC") == ctx.genes.symbols.index("MYC")
    return other


def test_decode_refuses_a_response_parsed_against_another_gene_list(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    # The called gene sits at the same index in both lists, so checking called symbols per call
    # would pass; only comparing the whole list's fingerprint catches it.
    other = _other_genes_agreeing_on_myc(mini_ctx)
    r = parse_response("+MYC", other, finish_reason="stop")
    assert r.calls[0].index == mini_ctx.genes.symbols.index("MYC")
    prompt = a_prompt(mini_ctx)
    # The prompt agrees with ctx and the response does not, so the two fingerprints differ and a
    # raise that reported the prompt's instead of the response's would be visible.
    assert prompt.genes_fingerprint == mini_ctx.genes.fingerprint != r.genes_fingerprint
    with pytest.raises(ContextMismatchError) as exc:
        decode(r, prompt, mini_ctx)
    assert exc.value.what == "response gene fingerprint"
    assert exc.value.expected == mini_ctx.genes.fingerprint
    assert exc.value.actual == r.genes_fingerprint


@pytest.mark.parametrize("route", ["copy", "deepcopy", "pickle", "replace"])
def test_the_response_gene_list_guard_holds_for_a_copied_response(
    route: str, mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    r = parse_response("+MYC", _other_genes_agreeing_on_myc(mini_ctx), finish_reason="stop")
    clone = {
        "copy": lambda: copy.copy(r),
        "deepcopy": lambda: copy.deepcopy(r),
        "pickle": lambda: pickle.loads(pickle.dumps(r)),  # noqa: S301
        "replace": lambda: replace(r),
    }[route]()
    with pytest.raises(ContextMismatchError):
        decode(clone, a_prompt(mini_ctx), mini_ctx)


def test_decode_refuses_a_prompt_built_at_another_revision(
    mini_ctx: DecoderContext, a_prompt: APrompt
) -> None:
    later = load_context("k562", source=LocalDirSource(MINI_REPO_DIR, revision="later"))
    assert later.genes.fingerprint == mini_ctx.genes.fingerprint
    r = parse_response("+MYC", mini_ctx.genes, finish_reason="stop")
    with pytest.raises(ContextMismatchError):
        decode(r, a_prompt(mini_ctx), later)
