import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from cellgemma_kit.assets.cache import cache_dir
from cellgemma_kit.assets.kg import KGStore
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.errors import AssetSchemaError, MissingKGSentenceError


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "cache"))


def _source_with(tmp_path: Path, content: object) -> LocalDirSource:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "kg_sentences.json").write_text(
        content if isinstance(content, str) else json.dumps(content)
    )
    return LocalDirSource(root, revision="t")


def test_kg_lookup_round_trips(mini_source: LocalDirSource) -> None:
    kg = KGStore.open(mini_source)
    assert "MYC" in kg
    assert kg.sentence("myc").startswith("MYC")


def test_kg_lookup_normalises_case_and_surrounding_whitespace(mini_source: LocalDirSource) -> None:
    kg = KGStore.open(mini_source)
    assert kg.sentence("  Tp53\n") == kg.sentence("TP53")
    assert " tnf " in kg


def test_kg_sentence_is_returned_verbatim(mini_source: LocalDirSource) -> None:
    raw = json.loads(mini_source.path("kg_sentences.json").read_text())
    kg = KGStore.open(mini_source)
    assert {s: kg.sentence(s) for s in raw} == raw


def test_kg_symbols_lists_every_symbol(mini_source: LocalDirSource) -> None:
    assert sorted(KGStore.open(mini_source).symbols()) == [
        "BRCA1",
        "EP300",
        "IFNG",
        "MYC",
        "TNF",
        "TP53",
    ]


def test_kg_missing_sentence_raises_and_never_falls_back_to_the_symbol(
    mini_source: LocalDirSource,
) -> None:
    with pytest.raises(MissingKGSentenceError, match="ZZZ1") as exc:
        KGStore.open(mini_source).sentence("ZZZ1")
    assert exc.value.symbol == "ZZZ1"


def test_kg_missing_message_names_the_normalised_symbol(mini_source: LocalDirSource) -> None:
    with pytest.raises(MissingKGSentenceError) as exc:
        KGStore.open(mini_source).sentence("  zzz1 ")
    assert exc.value.symbol == "ZZZ1"


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_lookup_answers_instead_of_raising_a_construction_error(
    mini_source: LocalDirSource, blank: str
) -> None:
    kg = KGStore.open(mini_source)
    assert blank not in kg
    with pytest.raises(MissingKGSentenceError):
        kg.sentence(blank)


def test_symbol_with_internal_whitespace_is_absent_not_an_error(
    mini_source: LocalDirSource,
) -> None:
    kg = KGStore.open(mini_source)
    assert "MY C" not in kg
    with pytest.raises(MissingKGSentenceError):
        kg.sentence("MY C")


def test_contains_is_false_for_non_strings(mini_source: LocalDirSource) -> None:
    kg = KGStore.open(mini_source)
    assert 5 not in kg
    assert None not in kg


def test_kg_transcode_happens_once(mini_source: LocalDirSource) -> None:
    KGStore.open(mini_source)
    db = cache_dir(mini_source) / "kg.sqlite"
    before = db.stat().st_mtime_ns
    KGStore.open(mini_source)
    assert db.stat().st_mtime_ns == before


def test_second_open_does_not_read_the_source_json(tmp_path: Path) -> None:
    source = _source_with(tmp_path, {"MYC": "about MYC"})
    KGStore.open(source)
    source.path("kg_sentences.json").write_text("not json at all")
    assert KGStore.open(source).sentence("MYC") == "about MYC"


def test_store_is_opened_read_only(mini_source: LocalDirSource) -> None:
    kg = KGStore.open(mini_source)
    with (
        pytest.raises(sqlite3.OperationalError),
        closing(kg._connect()) as conn,  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    ):
        conn.execute("DELETE FROM kg")


def test_transcode_uppercases_keys(tmp_path: Path) -> None:
    kg = KGStore.open(_source_with(tmp_path, {"myc": "about MYC"}))
    assert kg.sentence("MYC") == "about MYC"


def test_keys_colliding_after_uppercasing_are_refused(tmp_path: Path) -> None:
    source = _source_with(tmp_path, {"myc": "a", "MYC": "b"})
    with pytest.raises(AssetSchemaError, match="MYC"):
        KGStore.open(source)
    assert not (cache_dir(source) / "kg.sqlite").exists()


@pytest.mark.parametrize(
    "content",
    ["[1, 2]", '{"MYC": 5}', '{"MYC": ""}', '{"MYC": "  "}', '{"": "x"}', '{"M YC": "x"}'],
)
def test_malformed_kg_is_refused_and_leaves_no_cache(tmp_path: Path, content: str) -> None:
    source = _source_with(tmp_path, content)
    with pytest.raises(AssetSchemaError):
        KGStore.open(source)
    assert not (cache_dir(source) / "kg.sqlite").exists()
    assert not list(cache_dir(source).glob("*.tmp*"))


def test_unparseable_json_is_an_asset_schema_error(tmp_path: Path) -> None:
    with pytest.raises(AssetSchemaError, match=r"kg_sentences\.json"):
        KGStore.open(_source_with(tmp_path, "{not json"))


def test_open_writes_a_manifest(mini_source: LocalDirSource) -> None:
    KGStore.open(mini_source)
    manifest = json.loads((cache_dir(mini_source) / "manifest.json").read_text())
    assert "kg_sentences.json" in manifest["sources"]


def test_repeated_sentence_lookup_uses_cache(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg = KGStore.open(mini_source)
    first = kg.sentence("MYC")

    def boom() -> sqlite3.Connection:
        pytest.fail("cache miss on repeated lookup")

    monkeypatch.setattr(kg, "_connect", boom)
    assert kg.sentence("myc") == first

