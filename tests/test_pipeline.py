import dataclasses
import json
from collections.abc import Sequence

import numpy as np
import pytest

import cellgemma_kit
from cellgemma_kit import (
    CellGemma,
    CellProfile,
    GeneKnockdown,
    GenerationConfig,
    Prediction,
    PredictionFailure,
    PredictionRequest,
)
from cellgemma_kit.assets import AssetSource
from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    GenerationError,
    MissingKGSentenceError,
    NoBundledControlsError,
    TruncatedOutputError,
    UnknownDecoderError,
    ValidationError,
)
from cellgemma_kit.runners import FakeRunner, RawGeneration, Runner


def _gen(text: str) -> RawGeneration:
    return RawGeneration(text, "stop", 1, 1)


def _req(gene: str, tag: str | None = None, decoder: str = "k562") -> PredictionRequest:
    return PredictionRequest(GeneKnockdown(gene), decoder, tag=tag)


class _SpyRunner:
    """Counts ``generate`` calls (``FakeRunner.calls`` counts prompts, so misses an empty one)."""

    def __init__(self, answers: list[RawGeneration]) -> None:
        self.name = "spy"
        self.generate_calls = 0
        self._answers = answers

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig  # noqa: ARG002
    ) -> list[RawGeneration]:
        self.generate_calls += 1
        return list(self._answers)


class _NoValidatedRunner:
    """A hand-written runner that reports nothing about validation (no `validated` at all)."""

    name = "bare"

    def generate(
        self, wrapped_prompts: Sequence[str], config: GenerationConfig  # noqa: ARG002
    ) -> list[RawGeneration]:
        return [_gen("+MYC") for _ in wrapped_prompts]


# --- the brief's tests -------------------------------------------------------------------


def test_predict_end_to_end_with_a_fake_runner(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    assert cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance.decoder == "k562"


def test_context_is_cached_per_instance(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([]), source=mini_source)
    assert cg.context("k562") is cg.context("k562")
    assert CellGemma(FakeRunner([]), source=mini_source).context("k562") is not cg.context("k562")


def test_predict_many_validates_every_request_before_generating(
    mini_source: LocalDirSource,
) -> None:
    runner = FakeRunner(lambda _p: _gen("+MYC"))
    cg = CellGemma(runner, source=mini_source)
    with pytest.raises(MissingKGSentenceError):
        cg.predict_many([_req("MYC")] * 900 + [_req("ZZZ1")])
    assert runner.calls == []


def test_predict_many_preserves_input_order(mini_source: LocalDirSource) -> None:
    runner = FakeRunner([_gen("+MYC"), _gen("+TP53")])
    out = CellGemma(runner, source=mini_source).predict_many([_req("MYC"), _req("TP53")])
    genes: list[object] = []
    for item in out:
        assert isinstance(item, Prediction)
        genes.append(item.prompt.perturbation)
    assert genes == [GeneKnockdown("MYC"), GeneKnockdown("TP53")]


def test_predict_many_with_no_requests_returns_empty_and_never_calls_the_runner(
    mini_source: LocalDirSource,
) -> None:
    runner = _SpyRunner([])
    assert CellGemma(runner, source=mini_source).predict_many([]) == []
    assert runner.generate_calls == 0


def test_on_error_return_yields_failures_not_exceptions(mini_source: LocalDirSource) -> None:
    runner = _SpyRunner([])
    cg = CellGemma(runner, source=mini_source)
    out = cg.predict_many([_req("ZZZ1")], on_error="return")
    assert isinstance(out[0], PredictionFailure)
    assert isinstance(out[0].error, MissingKGSentenceError)
    assert runner.generate_calls == 0  # nothing survived validation, so nothing to generate


def test_provenance_records_runner_revision_and_validation_state(
    mini_source: LocalDirSource,
) -> None:
    runner = FakeRunner([_gen("+MYC")], name="my-runner-label")
    cg = CellGemma(runner, source=mini_source)
    prov = cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance
    assert prov.runner == "my-runner-label"
    assert prov.revision == "mini" == mini_source.revision
    assert prov.repo == mini_source.repo
    assert prov.prompt_validated is True


# --- slot alignment ----------------------------------------------------------------------


def test_a_failed_request_in_the_middle_does_not_shift_the_ones_after_it(
    mini_source: LocalDirSource,
) -> None:
    # Two failures before and between survivors: the generated list is shorter than the
    # request list, so any write-back by generation position lands in the wrong slot.
    requests = [
        _req("ZZZ1", "bad-0"),
        _req("MYC", "ok-1"),
        _req("ZZZ2", "bad-2"),
        _req("TP53", "ok-3"),
        _req("EP300", "ok-4"),
    ]
    answers = [_gen("+MYC +GAPDH"), _gen("+TP53 -ACTB -BRCA1"), _gen("+EP300")]
    runner = FakeRunner(answers)
    out = CellGemma(runner, source=mini_source).predict_many(requests, on_error="return")

    assert len(out) == len(requests)
    for slot in (0, 2):
        failure = out[slot]
        assert isinstance(failure, PredictionFailure)
        assert failure.request is requests[slot]
        assert failure.request.tag == f"bad-{slot}"
        assert isinstance(failure.error, MissingKGSentenceError)
    survivors = ((1, answers[0], "MYC"), (3, answers[1], "TP53"), (4, answers[2], "EP300"))
    for slot, answer, gene in survivors:
        prediction = out[slot]
        assert isinstance(prediction, Prediction)
        assert prediction.response.raw_text == answer.text
        assert prediction.prompt.perturbation == GeneKnockdown(gene)
    # And the runner only ever saw the three survivors, in order.
    assert [prompt for prompt, _ in runner.calls] == [
        p.prompt.wrapped for p in out if isinstance(p, Prediction)
    ]


def test_a_failure_while_decoding_stays_in_its_own_slot(mini_source: LocalDirSource) -> None:
    requests = [_req("MYC", "a"), _req("TP53", "b"), _req("EP300", "c")]
    answers = [_gen("+MYC"), RawGeneration("+TP53", "length", 1, 1), _gen("+EP300")]
    out = CellGemma(FakeRunner(answers), source=mini_source).predict_many(
        requests, on_error="return"
    )
    first, middle, last = out
    assert isinstance(first, Prediction)
    assert first.prompt.perturbation == GeneKnockdown("MYC")
    assert isinstance(middle, PredictionFailure)
    assert middle.request is requests[1]
    assert isinstance(middle.error, TruncatedOutputError)
    assert isinstance(last, Prediction)
    assert last.prompt.perturbation == GeneKnockdown("EP300")


def test_a_failure_while_decoding_raises_by_default(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([RawGeneration("+MYC", "length", 1, 1)]), source=mini_source)
    with pytest.raises(TruncatedOutputError):
        cg.predict(GeneKnockdown("MYC"), decoder="k562")


def test_an_unknown_decoder_is_a_per_request_failure(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    out = cg.predict_many([_req("MYC", decoder="nope"), _req("MYC")], on_error="return")
    assert isinstance(out[0], PredictionFailure)
    assert isinstance(out[0].error, UnknownDecoderError)
    assert isinstance(out[1], Prediction)


# --- the runner contract -----------------------------------------------------------------


@pytest.mark.parametrize("returned", [1, 3])
def test_a_runner_returning_the_wrong_number_of_generations_is_an_error(
    mini_source: LocalDirSource, returned: int
) -> None:
    # Two prompts, none failing validation, so only the count check can be responsible.
    # Even with on_error="return": it is the runner that broke, not one request.
    runner = _SpyRunner([_gen("+MYC")] * returned)
    cg = CellGemma(runner, source=mini_source)
    with pytest.raises(GenerationError) as excinfo:
        cg.predict_many([_req("MYC"), _req("TP53")], on_error="return")
    assert excinfo.value.retryable is False
    assert "spy" in str(excinfo.value)


def test_a_runner_failure_is_never_a_per_request_failure(mini_source: LocalDirSource) -> None:
    class Broken:
        name = "broken"

        def generate(
            self, wrapped_prompts: Sequence[str], config: GenerationConfig  # noqa: ARG002
        ) -> list[RawGeneration]:
            message = "server down"
            raise GenerationError(message, retryable=True)

    cg = CellGemma(Broken(), source=mini_source)
    with pytest.raises(GenerationError, match="server down"):
        cg.predict_many([_req("MYC")], on_error="return")


def test_something_that_is_not_a_runner_is_refused_at_construction(
    mini_source: LocalDirSource,
) -> None:
    with pytest.raises(TypeError, match="runner"):
        CellGemma(object(), source=mini_source)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


# --- provenance: validated, runner label, generation ------------------------------------


def test_an_unvalidated_runner_makes_the_prompt_unvalidated(mini_source: LocalDirSource) -> None:
    runner = FakeRunner([_gen("+MYC")], validated=False)
    cg = CellGemma(runner, source=mini_source)
    prov = cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance
    assert prov.prompt_validated is False


def test_a_runner_that_reports_no_validated_attribute_is_accepted_and_assumed_validated(
    mini_source: LocalDirSource,
) -> None:
    runner = _NoValidatedRunner()
    assert isinstance(runner, Runner)
    assert not hasattr(runner, "validated")
    cg = CellGemma(runner, source=mini_source)
    prov = cg.predict(GeneKnockdown("MYC"), decoder="k562").provenance
    assert prov.prompt_validated is True
    assert prov.runner == "bare"


def test_the_generation_config_used_is_the_one_recorded(mini_source: LocalDirSource) -> None:
    used = GenerationConfig(max_new_tokens=17, do_sample=False, temperature=0.1, seed=5)
    assert used != GenerationConfig()
    runner = FakeRunner([_gen("+MYC")])
    prediction = CellGemma(runner, source=mini_source).predict(
        GeneKnockdown("MYC"), decoder="k562", generation=used
    )
    assert runner.calls[0][1] == used
    assert prediction.provenance.generation == used


def test_without_a_generation_config_the_default_is_used_and_recorded(
    mini_source: LocalDirSource,
) -> None:
    runner = FakeRunner([_gen("+MYC"), _gen("+MYC")])
    cg = CellGemma(runner, source=mini_source)
    single = cg.predict(GeneKnockdown("MYC"), decoder="k562")
    many = cg.predict_many([_req("MYC")])[0]
    assert isinstance(many, Prediction)
    assert single.provenance.generation == GenerationConfig() == runner.calls[0][1]
    assert many.provenance.generation == GenerationConfig() == runner.calls[1][1]


# --- request fields ----------------------------------------------------------------------


def test_control_index_selects_the_bundled_control(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC"), _gen("+MYC")]), source=mini_source)
    ctx = cg.context("k562")
    assert (ctx.control(0).expression != ctx.control(1).expression).any()
    first = cg.predict(GeneKnockdown("MYC"), decoder="k562")
    second = cg.predict(GeneKnockdown("MYC"), decoder="k562", control_index=1)
    np.testing.assert_array_equal(first.control, ctx.control(0).expression)
    np.testing.assert_array_equal(second.control, ctx.control(1).expression)
    assert second.provenance.control_origin == "bundled_control"


def test_an_explicit_cell_is_used_instead_of_a_bundled_control(
    mini_source: LocalDirSource,
) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    ctx = cg.context("k562")
    with pytest.warns(CellGemmaKitWarning):
        cell = CellProfile(ctx.genes, ctx.control(2).expression, "user", 1.0, "mine")
    prediction = cg.predict(GeneKnockdown("MYC"), decoder="k562", cell=cell, control_index=1)
    assert prediction.prompt.cell is cell
    assert prediction.provenance.control_origin == "user"


def test_an_out_of_range_control_index_is_a_per_request_failure_before_generation(
    mini_source: LocalDirSource,
) -> None:
    runner = FakeRunner([_gen("+MYC"), _gen("+TP53")])
    cg = CellGemma(runner, source=mini_source)
    n = cg.context("k562").n_controls
    assert n == 3
    requests = [
        _req("MYC", "ok-0"),
        PredictionRequest(GeneKnockdown("EP300"), "k562", control_index=99, tag="far"),
        PredictionRequest(GeneKnockdown("TP53"), "k562", control_index=2, tag="last-valid"),
        PredictionRequest(GeneKnockdown("MYC"), "k562", control_index=n, tag="just-past"),
        PredictionRequest(GeneKnockdown("MYC"), "k562", control_index=-1, tag="negative"),
    ]
    out = cg.predict_many(requests, on_error="return")
    assert [type(o) for o in out] == [
        Prediction, PredictionFailure, Prediction, PredictionFailure, PredictionFailure,
    ]  # fmt: skip
    far, just_past, negative = out[1], out[3], out[4]
    assert isinstance(far, PredictionFailure)
    assert isinstance(far.error, ValidationError)
    assert "99" in str(far.error)
    assert "k562" in str(far.error)
    assert far.request is requests[1]
    assert isinstance(just_past, PredictionFailure)
    assert isinstance(just_past.error, ValidationError)
    assert "3" in str(just_past.error)
    assert isinstance(negative, PredictionFailure)
    assert isinstance(negative.error, ValidationError)
    assert "-1" in str(negative.error)
    assert len(runner.calls) == 2  # only the two valid requests were ever generated


def test_an_out_of_range_control_index_raises_before_generation_by_default(
    mini_source: LocalDirSource,
) -> None:
    runner = _SpyRunner([])
    bad = PredictionRequest(GeneKnockdown("MYC"), "k562", control_index=99)
    with pytest.raises(ValidationError, match="control_index"):
        CellGemma(runner, source=mini_source).predict_many([_req("MYC"), bad])
    assert runner.generate_calls == 0


def test_a_decoder_with_no_bundled_controls_is_a_per_request_failure(
    mini_source: LocalDirSource,
) -> None:
    cg = CellGemma(FakeRunner([]), source=mini_source)
    out = cg.predict_many([_req("MYC", decoder="sciplex")], on_error="return")
    assert isinstance(out[0], PredictionFailure)
    assert isinstance(out[0].error, NoBundledControlsError)


def test_a_bad_control_index_is_ignored_when_the_request_brings_its_own_cell(
    mini_source: LocalDirSource,
) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    ctx = cg.context("k562")
    with pytest.warns(CellGemmaKitWarning):
        cell = CellProfile(ctx.genes, ctx.control(0).expression, "user", 1.0)
    request = PredictionRequest(GeneKnockdown("MYC"), "k562", cell=cell, control_index=99)
    assert isinstance(cg.predict_many([request])[0], Prediction)


# --- tags -------------------------------------------------------------------------------


def test_each_tag_lands_on_its_own_prediction_and_failure(mini_source: LocalDirSource) -> None:
    requests = [
        _req("MYC", "tag-a"),
        _req("ZZZ1", "tag-b"),
        _req("TP53", None),
        _req("EP300", "tag-d"),
    ]
    runner = FakeRunner([_gen("+MYC"), _gen("+TP53"), _gen("+EP300")])
    out = CellGemma(runner, source=mini_source).predict_many(requests, on_error="return")
    first, failed, untagged, last = out
    assert isinstance(first, Prediction)
    assert first.tag == "tag-a"
    assert isinstance(failed, PredictionFailure)
    assert failed.request.tag == "tag-b"
    assert isinstance(untagged, Prediction)
    assert untagged.tag is None
    assert isinstance(last, Prediction)
    assert last.tag == "tag-d"
    assert last.prompt.perturbation == GeneKnockdown("EP300")


def test_predict_gives_the_prediction_no_tag(mini_source: LocalDirSource) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    assert cg.predict(GeneKnockdown("MYC"), decoder="k562").tag is None


@pytest.mark.parametrize("arrays", [True, False])
def test_the_tag_is_in_to_dict_in_both_modes(mini_source: LocalDirSource, *, arrays: bool) -> None:
    cg = CellGemma(FakeRunner([_gen("+MYC")]), source=mini_source)
    out = cg.predict_many([_req("MYC", "bookkeeping-7")])[0]
    assert isinstance(out, Prediction)
    payload = json.loads(json.dumps(out.to_dict(arrays=arrays)))
    assert payload["tag"] == "bookkeeping-7"


# --- instance-level behaviour -------------------------------------------------------------


def test_one_knowledge_graph_store_serves_the_whole_batch(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[AssetSource] = []
    real_open = KGStore.open

    def counting(source: AssetSource) -> KGStore:
        opened.append(source)
        return real_open(mini_source)

    monkeypatch.setattr(KGStore, "open", counting)
    runner = FakeRunner([_gen("+MYC"), _gen("+TP53"), _gen("+EP300")])
    CellGemma(runner, source=mini_source).predict_many([_req("MYC"), _req("TP53"), _req("EP300")])
    assert len(opened) == 1


def test_strict_is_forwarded_to_parsing(mini_source: LocalDirSource) -> None:
    # strict=False downgrades the parser's truncation raise to a warning (decode then refuses
    # the truncated response anyway); the warning is how we see the flag arrived.
    truncated = RawGeneration("+MYC", "length", 1, 1)
    lax = CellGemma(FakeRunner([truncated]), source=mini_source, strict=False)
    with pytest.warns(CellGemmaKitWarning), pytest.raises(TruncatedOutputError):
        lax.predict(GeneKnockdown("MYC"), decoder="k562")


# --- JSON safety of a real prediction ---------------------------------------------------


@pytest.mark.parametrize("arrays", [True, False])
@pytest.mark.parametrize("seed", [None, 5])
def test_a_real_predictions_to_dict_round_trips_through_json(
    mini_source: LocalDirSource, seed: int | None, *, arrays: bool
) -> None:
    config = GenerationConfig(max_new_tokens=33, temperature=0.25, seed=seed)
    prediction = CellGemma(FakeRunner([_gen("+MYC -TP53")]), source=mini_source).predict(
        GeneKnockdown("MYC"), decoder="k562", generation=config
    )
    payload = prediction.to_dict(arrays=arrays)
    assert json.loads(json.dumps(payload)) == payload
    assert payload["provenance"]["generation"] == dataclasses.asdict(config)
    assert ("expression" in payload) is arrays


# --- the public surface -------------------------------------------------------------------

_EXPECTED_EXPORTS = {
    "CellGemma", "CellPart", "CellParts", "load_cell_parts", "PredictionRequest",
    "PredictionFailure", "Prediction", "Provenance", "CellProfile", "GeneIndex", "GeneKnockdown",
    "GeneActivation", "SmallMolecule", "Cytokine", "Clinical", "RawPerturbation", "Combination",
    "DecoderSpec", "DECODERS", "get_decoder", "decoders_for", "DecoderContext", "load_context",
    "Prompt", "build_prompt", "RankedResponse", "ParseReport", "parse_response", "decode",
    "GenerationConfig", "errors",
}  # fmt: skip


def test_the_public_surface_is_exactly_the_documented_list() -> None:
    assert set(cellgemma_kit.__all__) == _EXPECTED_EXPORTS
    assert len(cellgemma_kit.__all__) == len(_EXPECTED_EXPORTS)
    for name in _EXPECTED_EXPORTS:
        assert hasattr(cellgemma_kit, name), name


def test_runners_and_the_anndata_adapter_are_not_re_exported() -> None:
    for name in ("FakeRunner", "Runner", "RawGeneration", "ValidatedRunner"):
        assert not hasattr(cellgemma_kit, name), name
    assert cellgemma_kit.errors.CellGemmaKitError is not None
