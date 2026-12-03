import pytest

from cellgemma_kit import CellPart, CellParts, load_cell_parts, load_context
from cellgemma_kit.errors import AssetSchemaError, UnknownDecoderError

K562 = {
    "dna": 112,
    "factory": 172,
    "switches": 258,
    "ribosomes": 179,
    "folding": 314,
    "power": 436,
    "supply": 328,
    "shredder": 165,
    "skeleton": 486,
    "division": 225,
    "redkit": 132,
    "whitekit": 485,
}
TAHOE = {
    "dna": 152,
    "factory": 193,
    "switches": 122,
    "ribosomes": 256,
    "folding": 362,
    "power": 515,
    "supply": 513,
    "shredder": 295,
    "skeleton": 501,
    "division": 238,
}


def test_k562_parts_sizes_and_display_order_are_pinned() -> None:
    parts = load_cell_parts("k562")
    assert isinstance(parts, CellParts)
    assert all(isinstance(p, CellPart) for p in parts.parts)
    assert [p.id for p in parts.parts] == list(K562)
    assert {p.id: p.n_genes for p in parts.parts} == K562
    assert parts.n_genes == 18238
    assert [p.group for p in parts.parts] == ["nucleus"] * 3 + ["machinery"] * 7 + ["identity"] * 2


def test_tahoe_has_no_identity_parts_and_their_genes_are_unassigned() -> None:
    parts = load_cell_parts("tahoe")
    assert parts is not None
    assert {p.id: p.n_genes for p in parts.parts} == TAHOE
    assert parts.n_genes == 19720
    assert parts.part_of("HBG1") is None
    assert parts.part_of("TYROBP") is None


def test_part_of() -> None:
    parts = load_cell_parts("k562")
    assert parts is not None
    assert parts.part_of("RPL11") == "ribosomes"
    assert parts.part_of(" rpl11 ") == "ribosomes"
    assert parts.part_of("MYC") == "switches"
    assert parts.part_of("HBG1") == "redkit"
    assert parts.part_of("GATA1") == "redkit"
    assert parts.part_of("TYROBP") == "whitekit"
    assert parts.part_of("CDKN1A") is None
    assert parts.part_of("NOT_A_GENE") is None


def test_resting_activity_is_pinned() -> None:
    parts = load_cell_parts("k562")
    assert parts is not None
    by_id = {p.id: p for p in parts.parts}
    assert by_id["ribosomes"].resting_activity == pytest.approx(1.793, abs=1e-3)
    assert by_id["whitekit"].resting_activity == pytest.approx(0.055, abs=1e-3)


def test_registered_decoder_without_a_map_returns_none() -> None:
    assert load_cell_parts("norman") is None


def test_unknown_decoder_raises() -> None:
    with pytest.raises(UnknownDecoderError):
        load_cell_parts("k563")


def test_bad_schema_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import cellgemma_kit.cell_parts as mod  # noqa: PLC0415

    mod._load_raw.cache_clear()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(mod, "_read_asset_text", lambda: '{"schema": 999}')
    try:
        with pytest.raises(AssetSchemaError):
            mod._load_raw()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    finally:
        mod._load_raw.cache_clear()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


@pytest.mark.network
def test_asset_matches_the_live_gene_lists_and_control_cells() -> None:
    for name in ("k562", "tahoe"):
        ctx, parts = load_context(name), load_cell_parts(name)
        assert parts is not None
        assert parts.gene_fingerprint == ctx.genes.fingerprint
        expression = ctx.control(0).expression
        for part in parts.parts:
            members = [i for i, s in enumerate(ctx.genes.symbols) if parts.part_of(s) == part.id]
            assert len(members) == part.n_genes
            assert float(expression[members].mean()) == pytest.approx(
                part.resting_activity, abs=1e-3
            )
