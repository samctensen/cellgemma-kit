import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cellgemma_kit.errors import (
    CellGemmaKitWarning,
    InvalidFinishReasonError,
    SuspiciousOutputError,
    TruncatedOutputError,
)
from cellgemma_kit.genes import GeneIndex
from cellgemma_kit.parse import (
    SUSPICIOUS_KEPT_FRACTION,
    FinishReason,
    ParseReport,
    RankedResponse,
    parse_response,
)

SMALL = GeneIndex.from_symbols(["MYC", "TP53", "EGFR", "BRCA1"])


@pytest.fixture
def small_index() -> GeneIndex:
    return SMALL


def _card_parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """The model card's parser, verbatim (scripts/capture_fixtures.py, sha-verified block).

    The oracle for everything the decoder reads off a response: ``len(up)``, ``len(down)`` and
    each gene's position in them are decoder features.
    """
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def _total(r: ParseReport) -> int:
    return r.n_calls + len(r.unknown) + len(r.malformed) + len(r.duplicates) + len(r.sign_conflicts)


def _quiet(text: str) -> RankedResponse:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellGemmaKitWarning)
        return parse_response(text, SMALL, strict=False)


def test_signs_split_and_ranks_are_zero_based_within_direction(small_index: GeneIndex) -> None:
    r = parse_response("+MYC -TP53 +EGFR", small_index)
    assert [(c.symbol, c.direction, c.rank) for c in r.calls] == [
        ("MYC", 1, 0),
        ("TP53", -1, 0),
        ("EGFR", 1, 1),
    ]
    assert [c.index for c in r.calls] == [0, 1, 2]
    assert [c.symbol for c in r.up] == ["MYC", "EGFR"]
    assert [c.symbol for c in r.down] == ["TP53"]
    assert r.raw_text == "+MYC -TP53 +EGFR"


def test_ranks_are_assigned_after_unknown_genes_are_filtered(small_index: GeneIndex) -> None:
    r = parse_response("+MYC +NOTAGENE +EGFR", small_index)
    assert [c.rank for c in r.up] == [0, 1]
    assert r.report.unknown == ("NOTAGENE",)
    assert r.report.decoder_n_up == 2


def test_symbols_are_matched_case_insensitively_like_the_card(small_index: GeneIndex) -> None:
    r = parse_response("+myc -Tp53", small_index)
    assert [c.symbol for c in r.calls] == ["MYC", "TP53"]


def test_unknown_symbols_are_reported_uppercased_like_the_card_does(small_index: GeneIndex) -> None:
    r = parse_response("+MYC -myc2", small_index)
    assert r.report.unknown == ("MYC2",)


def test_duplicates_keep_the_first_occurrence(small_index: GeneIndex) -> None:
    r = parse_response("+MYC +MYC", small_index)
    assert len(r.up) == 1
    assert r.report.duplicates == ("MYC",)


def test_sign_conflict_keeps_the_first_and_records_it(small_index: GeneIndex) -> None:
    r = parse_response("+MYC -MYC", small_index)
    assert len(r.calls) == 1
    assert r.calls[0].direction == 1
    assert r.report.sign_conflicts == ("MYC",)


def test_the_first_emission_wins_a_sign_conflict_whichever_sign_it_has(
    small_index: GeneIndex,
) -> None:
    r = parse_response("-MYC +MYC", small_index)
    assert [(c.symbol, c.direction) for c in r.calls] == [("MYC", -1)]
    assert r.report.sign_conflicts == ("MYC",)


def test_a_third_token_repeating_the_kept_sign_is_a_duplicate_not_a_conflict(
    small_index: GeneIndex,
) -> None:
    with pytest.warns(CellGemmaKitWarning, match="kept"):
        r = parse_response("+MYC -MYC +MYC", small_index, strict=False)
    assert r.report.duplicates == ("MYC",)
    assert r.report.sign_conflicts == ("MYC",)


def test_malformed_tokens_are_recorded_not_dropped_silently(small_index: GeneIndex) -> None:
    assert parse_response("MYC +TP53", small_index).report.malformed == ("MYC",)


def test_a_bare_sign_is_malformed_because_it_names_no_gene(small_index: GeneIndex) -> None:
    r = parse_response("+ - +MYC +TP53", small_index, strict=False)
    assert r.report.malformed == ("+", "-")
    assert r.report.unknown == ()


def test_whitespace_of_any_kind_separates_tokens(small_index: GeneIndex) -> None:
    r = parse_response("+MYC\n-TP53\t+EGFR" + chr(0xA0) + "+BRCA1", small_index)
    assert [c.symbol for c in r.calls] == ["MYC", "TP53", "EGFR", "BRCA1"]


def test_report_counts_always_sum_to_n_tokens(small_index: GeneIndex) -> None:
    with pytest.warns(CellGemmaKitWarning, match="kept"):
        r = parse_response("+MYC MYC +NOTAGENE +MYC -MYC", small_index, strict=False)
    rep = r.report
    assert rep.n_tokens == 5
    assert _total(rep) == rep.n_tokens


# --- decoder-feature parity: n_up / n_down / rank are features, so duplicates must count ------


def test_duplicates_stay_in_the_ranking_and_the_counts_exactly_as_the_card_has_them(
    small_index: GeneIndex,
) -> None:
    text = "+MYC +MYC +EGFR -TP53 -MYC"
    r = parse_response(text, small_index, strict=False)
    up, down = _card_parse_genes(text, {g: i for i, g in enumerate(small_index.symbols)})
    assert (r.report.decoder_n_up, r.report.decoder_n_down) == (len(up), len(down)) == (3, 2)
    egfr = next(c for c in r.calls if c.symbol == "EGFR")
    assert egfr.rank == up.index("EGFR") == 2
    assert len(r.calls) == 3  # MYC (first), EGFR, TP53


_TOKENS = [
    "+MYC",
    "-MYC",
    "+TP53",
    "-TP53",
    "+EGFR",
    "-BRCA1",
    "+X1",
    "-X2",
    "MYC",
    "+",
    "-",
    "+myc",
]
_soup = st.lists(
    st.tuples(st.sampled_from(_TOKENS), st.sampled_from([" ", "  ", "\n", "\t"])), max_size=25
).map(lambda parts: "".join(tok + sep for tok, sep in parts))


@given(_soup)
def test_every_decoder_feature_matches_the_cards_parser_on_token_soup(text: str) -> None:
    r = _quiet(text)
    up, down = _card_parse_genes(text, {g: i for i, g in enumerate(SMALL.symbols)})
    assert (r.report.decoder_n_up, r.report.decoder_n_down) == (len(up), len(down))
    for c in r.calls:
        assert (up if c.direction == 1 else down)[c.rank] == c.symbol


# --- raises, and each raise's non-strict counterpart ------------------------------------------


def test_truncated_output_raises_in_strict_mode(small_index: GeneIndex) -> None:
    with pytest.raises(TruncatedOutputError) as caught:
        parse_response("+MYC", small_index, finish_reason="length")
    assert caught.value.n_calls == 1
    assert caught.value.n_tokens == 1
    assert "every decoded value" in str(caught.value)


def test_empty_output_raises_suspicious(small_index: GeneIndex) -> None:
    with pytest.raises(SuspiciousOutputError, match="empty"):
        parse_response("   ", small_index)


def test_output_with_no_valid_call_raises_suspicious(small_index: GeneIndex) -> None:
    with pytest.raises(SuspiciousOutputError) as caught:
        parse_response("+X1 MYC", small_index)
    assert caught.value.n_calls == 0
    assert caught.value.n_tokens == 2


def test_low_kept_fraction_raises_suspicious(small_index: GeneIndex) -> None:
    with pytest.raises(SuspiciousOutputError, match="kept") as caught:
        parse_response("+X1 +X2 +X3 +MYC", small_index)
    assert caught.value.kept_fraction == pytest.approx(0.25)
    assert caught.value.threshold == SUSPICIOUS_KEPT_FRACTION


def test_a_kept_fraction_exactly_at_the_threshold_is_accepted(small_index: GeneIndex) -> None:
    r = parse_response("+MYC +X1", small_index)
    assert r.report.kept_fraction == SUSPICIOUS_KEPT_FRACTION


def test_strict_reports_truncation_before_suspicion(small_index: GeneIndex) -> None:
    with pytest.raises(TruncatedOutputError):
        parse_response("", small_index, finish_reason="length")


def test_non_strict_downgrades_every_raise_to_a_warning(
    small_index: GeneIndex, recwarn: pytest.WarningsRecorder
) -> None:
    r = parse_response("+MYC", small_index, finish_reason="length", strict=False)
    assert r.report.truncated
    assert recwarn.list


@pytest.mark.parametrize(
    ("text", "finish", "needle"),
    [
        ("+MYC", "length", "cut off"),
        ("", "stop", "empty"),
        ("+X1 +X2 +X3 +MYC", "stop", "kept"),
        ("+X1", "stop", "kept"),
    ],
)
def test_each_raise_has_a_non_strict_warning_with_the_same_message(
    small_index: GeneIndex, text: str, finish: FinishReason, needle: str
) -> None:
    with pytest.warns(CellGemmaKitWarning, match=needle) as record:
        r = parse_response(text, small_index, finish_reason=finish, strict=False)
    assert r.raw_text == text
    assert all(issubclass(w.category, CellGemmaKitWarning) for w in record)


def test_truncated_and_suspicious_both_warn_when_not_strict(small_index: GeneIndex) -> None:
    with pytest.warns(CellGemmaKitWarning) as record:
        parse_response("", small_index, finish_reason="length", strict=False)
    assert len(record) == 2


def test_clean_output_neither_raises_nor_warns(small_index: GeneIndex) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parse_response("+MYC -TP53", small_index, strict=False)


def test_kept_fraction_is_zero_for_empty_input_not_a_division_error() -> None:
    r = _quiet("")
    assert r.report.kept_fraction == 0.0
    assert r.report.n_tokens == 0


def test_an_unrecognised_finish_reason_is_refused_not_read_as_a_clean_stop(
    small_index: GeneIndex,
) -> None:
    with pytest.raises(InvalidFinishReasonError, match="Length"):
        parse_response("+MYC", small_index, finish_reason="Length")  # type: ignore[arg-type]


@given(st.text())
def test_parsing_never_raises_in_non_strict_mode(text: str) -> None:
    _quiet(text)


@given(st.one_of(st.text(), _soup))
def test_report_counts_sum_to_n_tokens_and_every_token_is_accounted_for(text: str) -> None:
    rep = _quiet(text).report
    assert _total(rep) == rep.n_tokens == len(text.split())
    assert rep.decoder_n_up + rep.decoder_n_down == (
        rep.n_calls + len(rep.duplicates) + len(rep.sign_conflicts)
    )
    assert 0.0 <= rep.kept_fraction <= 1.0
