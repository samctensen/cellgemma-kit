import ast
import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import httpx2
import huggingface_hub
import pytest
from safetensors.numpy import load_file  # pyright: ignore[reportUnknownVariableType]

import cellgemma_kit
import mini_repo as mini_repo_module
from cellgemma_kit.assets import AssetSource, default_source, warm
from cellgemma_kit.assets import hub as hub_module
from cellgemma_kit.assets.cache import cache_dir
from cellgemma_kit.assets.hub import HubSource
from cellgemma_kit.assets.local import LocalDirSource
from cellgemma_kit.constants import DEFAULT_REPO, DEFAULT_REVISION
from cellgemma_kit.errors import (
    AssetError,
    AssetNotFoundError,
    AssetRepoError,
    CellGemmaKitWarning,
    UnknownDecoderError,
)
from cellgemma_kit.registry import DECODERS
from mini_repo import (
    CELLS_PER_DATASET,
    CORRUPTION_KINDS,
    MINI_DATASETS,
    MINI_DECODER_GENES,
    MINI_DECODERS,
    MINI_DECODERS_WITHOUT_CONTROLS,
    MINI_GENES,
    MINI_MIXED_CASE_DECODERS,
    MINI_REPO_DIR,
    build_mini_repo,
    corrupt_mini_repo,
    prompt_sentence,
    tree_digest,
)

# --- LocalDirSource -----------------------------------------------------------------


def test_local_source_resolves_a_known_file(mini_source: LocalDirSource) -> None:
    assert mini_source.path("controls_sample.json").is_file()


def test_local_source_resolves_a_nested_file(mini_source: LocalDirSource) -> None:
    assert mini_source.path("decoders/k562/config.json").is_file()


def test_local_source_raises_asset_not_found_naming_the_file(mini_source: LocalDirSource) -> None:
    with pytest.raises(AssetNotFoundError, match=r"nope\.json"):
        mini_source.path("nope.json")


def test_local_source_refuses_traversal(mini_source: LocalDirSource) -> None:
    with pytest.raises(AssetNotFoundError):
        mini_source.path("../../etc/passwd")


def test_local_source_refuses_traversal_that_lands_on_a_real_file(
    mini_source: LocalDirSource,
) -> None:
    # ../mini_repo/... exists and is inside the tree, but only after leaving the root.
    with pytest.raises(AssetNotFoundError):
        mini_source.path("../mini_repo/controls_sample.json")


def test_local_source_refuses_absolute_paths(mini_source: LocalDirSource) -> None:
    with pytest.raises(AssetNotFoundError):
        mini_source.path(str(MINI_REPO_DIR / "controls_sample.json"))


def test_local_source_refuses_a_symlink_that_escapes_the_root(tmp_path: Path) -> None:
    outside = tmp_path / "secret.json"
    outside.write_text("{}")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "link.json").symlink_to(outside)
    with pytest.raises(AssetNotFoundError):
        LocalDirSource(root).path("link.json")


def test_local_source_refuses_a_directory(mini_source: LocalDirSource) -> None:
    with pytest.raises(AssetNotFoundError, match="decoders"):
        mini_source.path("decoders")


def test_local_source_refuses_an_empty_filename(mini_source: LocalDirSource) -> None:
    with pytest.raises(AssetNotFoundError):
        mini_source.path("")


def test_local_source_needs_an_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(AssetNotFoundError, match="nowhere"):
        LocalDirSource(tmp_path / "nowhere")


def test_local_source_reports_repo_and_revision(mini_source: LocalDirSource) -> None:
    assert mini_source.repo == str(MINI_REPO_DIR.resolve())
    assert mini_source.revision == "mini"
    assert LocalDirSource(MINI_REPO_DIR).revision == "local"


def test_local_source_satisfies_the_protocol(mini_source: LocalDirSource) -> None:
    source: AssetSource = mini_source
    assert source.path("kg_sentences.json").name == "kg_sentences.json"


# --- default_source and HubSource ---------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_warning_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub_module, "_warned_revisions", set[str]())
    monkeypatch.delenv("CELLGEMMA_KIT_REPO", raising=False)
    monkeypatch.delenv("CELLGEMMA_KIT_REVISION", raising=False)


def test_default_source_is_the_pinned_hub_repo() -> None:
    source = default_source()
    assert isinstance(source, HubSource)
    assert (source.repo, source.revision) == (DEFAULT_REPO, DEFAULT_REVISION)


def test_default_source_honours_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_REVISION", "0" * 40)
    monkeypatch.setenv("CELLGEMMA_KIT_REPO", "someone/else")
    with pytest.warns(CellGemmaKitWarning):
        source = default_source()
    assert (source.repo, source.revision) == ("someone/else", "0" * 40)


def test_default_source_treats_empty_env_vars_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_REVISION", "")
    monkeypatch.setenv("CELLGEMMA_KIT_REPO", "")
    source = default_source()
    assert (source.repo, source.revision) == (DEFAULT_REPO, DEFAULT_REVISION)


def test_hub_source_warns_on_non_default_revision() -> None:
    with pytest.warns(CellGemmaKitWarning, match="1" * 40):
        HubSource(revision="1" * 40)


def test_hub_source_warns_only_once_per_revision() -> None:
    with pytest.warns(CellGemmaKitWarning):
        HubSource(revision="2" * 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a second warning would raise
        HubSource(revision="2" * 40)
        HubSource(revision="2" * 40)


def test_hub_source_does_not_warn_on_the_default_revision() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HubSource()


class _FakeDownloads:
    """Stand-in for hf_hub_download, backed by the mini repo."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, repo_id: str, filename: str, *, revision: str) -> str:
        self.calls.append((repo_id, filename, revision))
        return str(MINI_REPO_DIR / filename)


@pytest.fixture
def fake_downloads(monkeypatch: pytest.MonkeyPatch) -> _FakeDownloads:
    fake = _FakeDownloads()
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return fake


def test_hub_source_downloads_exactly_the_requested_file_at_its_revision(
    fake_downloads: _FakeDownloads,
) -> None:
    path = HubSource().path("kg_sentences.json")
    assert fake_downloads.calls == [(DEFAULT_REPO, "kg_sentences.json", DEFAULT_REVISION)]
    assert path == MINI_REPO_DIR / "kg_sentences.json"


@pytest.mark.parametrize(
    "error",
    [
        huggingface_hub.errors.EntryNotFoundError("404"),
        huggingface_hub.errors.LocalEntryNotFoundError("not cached"),
        huggingface_hub.errors.OfflineModeIsEnabled("offline"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_hub_source_translates_missing_and_offline_into_asset_not_found(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def boom(*_: object, **__: object) -> str:
        raise error

    monkeypatch.setattr(hub_module, "hf_hub_download", boom)
    with pytest.raises(AssetNotFoundError, match=r"controls_sample\.json") as info:
        HubSource().path("controls_sample.json")
    assert info.value.__cause__ is error


@pytest.mark.parametrize("bad", ["../x.json", "/etc/passwd", "a/../../x", ""])
def test_hub_source_refuses_traversal_before_touching_the_network(
    fake_downloads: _FakeDownloads, bad: str
) -> None:
    with pytest.raises(AssetNotFoundError):
        HubSource().path(bad)
    assert fake_downloads.calls == []


# --- never snapshot_download --------------------------------------------------------


def test_the_library_never_references_snapshot_download() -> None:
    """Structural guard: the weights are 15.5 GB and must be unreachable from assets/."""
    offenders: list[str] = []
    for source_file in Path(cellgemma_kit.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(source_file.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, ast.alias):
                names = [node.name]
            if "snapshot_download" in names:
                offenders.append(f"{source_file.name}:{node.lineno}")  # type: ignore[attr-defined]
    assert offenders == []


# --- warm ---------------------------------------------------------------------------


def test_warm_fetches_only_the_small_files_for_the_chosen_decoders(
    fake_downloads: _FakeDownloads,
) -> None:
    fetched = warm(["tahoe", "sciplex"], source=HubSource())
    names = [filename for _, filename, _ in fake_downloads.calls]
    assert names == [
        "decoders/sciplex/config.json",
        "decoders/sciplex/mean_delta_global.json",
        "decoders/sciplex/model.safetensors",
        "decoders/tahoe/config.json",
        "decoders/tahoe/mean_delta_global.json",
        "decoders/tahoe/model.safetensors",
        "controls_sample.json",
        "kg_sentences.json",
    ]
    assert [p.name for p in fetched] == [Path(n).name for n in names]


def test_warm_pretranscodes_the_derived_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mini_source: LocalDirSource
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "kit"))
    root = cache_dir(mini_source)
    warm(["k562"], source=mini_source)
    assert (root / "controls" / "k562" / "cells.npy").is_file()
    assert (root / "kg.sqlite").is_file()
    shutil.rmtree(tmp_path / "kit")
    warm(["sciplex"], kg=False, source=mini_source)  # no controls, no kg: nothing to build
    assert not (root / "controls").exists()
    assert not (root / "kg.sqlite").exists()


def test_warm_skips_controls_when_no_chosen_decoder_has_any(fake_downloads: _FakeDownloads) -> None:
    warm(["sciplex"], kg=False, source=HubSource())
    names = [filename for _, filename, _ in fake_downloads.calls]
    assert "controls_sample.json" not in names
    assert "kg_sentences.json" not in names


def test_warm_with_no_decoders_means_all_thirteen(fake_downloads: _FakeDownloads) -> None:
    warm(source=HubSource())
    names = {filename for _, filename, _ in fake_downloads.calls}
    for decoder in DECODERS:
        assert f"decoders/{decoder}/model.safetensors" in names
    assert len(DECODERS) == 13
    assert len(names) == 13 * 3 + 2  # + controls + kg


def test_warm_accepts_a_single_name_rather_than_iterating_its_characters(
    fake_downloads: _FakeDownloads,
) -> None:
    warm("tahoe", kg=False, source=HubSource())
    assert {f for _, f, _ in fake_downloads.calls} == {
        "decoders/tahoe/config.json",
        "decoders/tahoe/mean_delta_global.json",
        "decoders/tahoe/model.safetensors",
        "controls_sample.json",
    }


def test_warm_rejects_an_unknown_decoder_before_downloading_anything(
    fake_downloads: _FakeDownloads,
) -> None:
    with pytest.raises(UnknownDecoderError):
        warm(["tahoe", "nope"], source=HubSource())
    assert fake_downloads.calls == []


def test_warm_defaults_to_the_default_source(fake_downloads: _FakeDownloads) -> None:
    warm(["sciplex"], kg=False)
    assert {repo for repo, _, _ in fake_downloads.calls} == {DEFAULT_REPO}


def test_warm_works_against_a_local_source(mini_source: LocalDirSource) -> None:
    fetched = warm(list(MINI_DECODERS), source=mini_source)
    assert all(p.is_file() for p in fetched)


# --- the mini repo's shape (later tasks rely on every one of these) -----------------


def _json(name: str, *, decoder: str | None = None) -> Any:  # noqa: ANN401
    rel = f"decoders/{decoder}/{name}" if decoder else name
    return json.loads((MINI_REPO_DIR / rel).read_text())


def test_mini_repo_mirrors_the_real_layout() -> None:
    files = sorted(
        p.relative_to(MINI_REPO_DIR).as_posix() for p in MINI_REPO_DIR.rglob("*") if p.is_file()
    )
    expected = ["controls_sample.json", "kg_sentences.json"]
    for decoder in MINI_DECODERS:
        expected += [
            f"decoders/{decoder}/{n}"
            for n in ("config.json", "mean_delta_global.json", "model.safetensors")
        ]
    assert files == sorted(expected)


def test_mini_decoders_are_real_registry_names() -> None:
    assert set(MINI_DECODERS) <= set(DECODERS)


def test_controls_cover_only_some_decoders_matching_the_registry() -> None:
    controls = _json("controls_sample.json")
    assert tuple(controls) == MINI_DATASETS
    assert MINI_DECODERS_WITHOUT_CONTROLS
    assert not set(controls) & set(MINI_DECODERS_WITHOUT_CONTROLS)
    for decoder in MINI_DECODERS:
        assert DECODERS[decoder].has_bundled_controls == (decoder in controls)


def test_controls_have_the_real_shape() -> None:
    for dataset, block in _json("controls_sample.json").items():
        assert set(block) == {"genes", "cells"}
        assert len(block["cells"]) == CELLS_PER_DATASET
        for cell in block["cells"]:
            assert set(cell) == {"cell_id", "expression", "prompt_sentence"}
            assert len(cell["expression"]) == len(block["genes"]), dataset


def test_controls_are_sparse_so_zero_handling_is_exercised() -> None:
    for block in _json("controls_sample.json").values():
        for cell in block["cells"]:
            assert 0 in cell["expression"]
            assert any(v > 0 for v in cell["expression"])
            assert all(v >= 0 for v in cell["expression"])


def test_gene_order_in_controls_equals_mean_delta_key_order_case_folded() -> None:
    for dataset, block in _json("controls_sample.json").items():
        keys = list(_json("mean_delta_global.json", decoder=dataset))
        assert [k.upper() for k in keys] == block["genes"]
        assert block["genes"] == list(MINI_DECODER_GENES[dataset])


def test_every_decoder_has_mean_deltas_in_its_own_panel_order() -> None:
    for decoder in MINI_DECODERS:
        keys = list(_json("mean_delta_global.json", decoder=decoder))
        assert [k.upper() for k in keys] == list(MINI_DECODER_GENES[decoder])


def test_panels_differ_between_decoders() -> None:
    assert len({MINI_DECODER_GENES[d] for d in MINI_DECODERS}) > 1
    assert MINI_DECODER_GENES["k562"] == MINI_GENES
    assert len(MINI_GENES) == 30


def test_some_decoders_have_mixed_case_keys_and_some_are_uppercase() -> None:
    for decoder in MINI_DECODERS:
        keys = list(_json("mean_delta_global.json", decoder=decoder))
        mixed = any(k != k.upper() for k in keys)
        assert mixed == (decoder in MINI_MIXED_CASE_DECODERS), decoder
    # A decoder that has controls AND mixed-case keys: uppercasing is load-bearing there.
    assert set(MINI_MIXED_CASE_DECODERS) & set(MINI_DATASETS)
    assert set(MINI_DATASETS) - set(MINI_MIXED_CASE_DECODERS)


def test_mean_delta_values_are_floats() -> None:
    for decoder in MINI_DECODERS:
        assert all(
            isinstance(v, float) for v in _json("mean_delta_global.json", decoder=decoder).values()
        )


def test_prompt_sentence_is_ranked_positive_uppercase_and_consistent() -> None:
    for block in _json("controls_sample.json").values():
        for cell in block["cells"]:
            tokens = cell["prompt_sentence"].split(" ")
            expected = prompt_sentence(cell["expression"], tuple(block["genes"]))
            assert cell["prompt_sentence"] == expected
            by_gene = dict(zip(block["genes"], cell["expression"], strict=True))
            values = [by_gene[t] for t in tokens]
            assert values == sorted(values, reverse=True)
            assert all(v > 0 for v in values)
            assert len(tokens) == sum(v > 0 for v in cell["expression"])
            assert all(t == t.upper() for t in tokens)


def test_kg_has_six_uppercase_symbols_mapping_to_sentences() -> None:
    kg = _json("kg_sentences.json")
    assert len(kg) == 6
    assert all(k == k.upper() and isinstance(v, str) and v for k, v in kg.items())


def test_decoder_configs_and_weights_are_in_the_real_layout() -> None:
    for decoder in MINI_DECODERS:
        assert _json("config.json", decoder=decoder) == {
            "input_dim": 12,
            "hidden_dims": [32, 32, 32],
        }
        weights = load_file(str(MINI_REPO_DIR / f"decoders/{decoder}/model.safetensors"))
        shapes = {k: v.shape for k, v in weights.items()}
        assert shapes["bn0.weight"] == (13,)
        assert shapes["mlp.1.weight"] == (32, 13)
        assert shapes["mlp.7.weight"] == (1, 32)
        assert shapes["mlp.0.num_batches_tracked"] == ()
        assert len(shapes) == 18


def test_committed_tree_matches_the_generator(tmp_path: Path) -> None:
    build_mini_repo(tmp_path / "fresh")
    fresh, committed = tree_digest(tmp_path / "fresh"), tree_digest(MINI_REPO_DIR)
    paths = fresh.keys() | committed.keys()
    differing = sorted(k for k in paths if fresh.get(k) != committed.get(k))
    assert differing == [], (
        "committed tests/fixtures/mini_repo has drifted from tests/mini_repo.py; "
        "run `python tests/mini_repo.py` and commit the result"
    )


# --- corrupt_mini_repo --------------------------------------------------------------


def test_corrupt_mini_repo_rejects_unknown_kinds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no_such_kind"):
        corrupt_mini_repo(tmp_path, "no_such_kind")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", CORRUPTION_KINDS)
def test_every_corruption_kind_really_changes_the_repo(tmp_path: Path, kind: str) -> None:
    before = tree_digest(MINI_REPO_DIR)
    root = corrupt_mini_repo(tmp_path, kind)
    assert tree_digest(root) != before
    assert tree_digest(MINI_REPO_DIR) == before  # the pristine tree is never touched
    LocalDirSource(root)  # still a usable directory source


def test_corruption_kinds_are_distinct_repos(tmp_path: Path) -> None:
    digests = {
        json.dumps(tree_digest(corrupt_mini_repo(tmp_path, k)), sort_keys=True)
        for k in CORRUPTION_KINDS
    }
    assert len(digests) == len(CORRUPTION_KINDS)


def test_a_corruption_kind_that_changes_nothing_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def noop(_root: Path) -> None:
        return None

    monkeypatch.setattr(mini_repo_module, "_CORRUPTIONS", {"noop": noop})
    with pytest.raises(RuntimeError, match="noop"):
        corrupt_mini_repo(tmp_path, "noop")


# --- caller-caused hub errors ---------------------------------------------------------


def _hub_error(cls: type[huggingface_hub.errors.HfHubHTTPError]) -> Exception:
    return cls(
        "boom", response=httpx2.Response(404, request=httpx2.Request("GET", "https://hf.co"))
    )


@pytest.mark.parametrize(
    "cls",
    [
        huggingface_hub.errors.RepositoryNotFoundError,
        huggingface_hub.errors.RevisionNotFoundError,
        huggingface_hub.errors.GatedRepoError,
    ],
)
def test_hub_source_translates_caller_caused_repo_errors(
    monkeypatch: pytest.MonkeyPatch, cls: type[huggingface_hub.errors.HfHubHTTPError]
) -> None:
    error = _hub_error(cls)

    def boom(*_: object, **__: object) -> str:
        raise error

    monkeypatch.setattr(hub_module, "hf_hub_download", boom)
    with pytest.raises(AssetRepoError) as info:
        HubSource(repo="someone/else").path("kg_sentences.json")
    message = str(info.value)
    assert not isinstance(info.value, AssetNotFoundError)
    assert info.value.__cause__ is error
    needles = ("someone/else", DEFAULT_REVISION, "CELLGEMMA_KIT_REPO", "CELLGEMMA_KIT_REVISION")
    for needle in needles:
        assert needle in message


def test_overriding_only_the_repo_is_reported_as_an_asset_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_: object, **__: object) -> str:
        raise _hub_error(huggingface_hub.errors.RevisionNotFoundError)

    monkeypatch.setattr(hub_module, "hf_hub_download", boom)
    monkeypatch.setenv("CELLGEMMA_KIT_REPO", "someone/else")
    with pytest.raises(AssetError):
        default_source().path("kg_sentences.json")


def test_genuine_network_failures_stay_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object, **__: object) -> str:
        message = "connection reset"
        raise ConnectionError(message)

    monkeypatch.setattr(hub_module, "hf_hub_download", boom)
    with pytest.raises(ConnectionError):
        HubSource().path("kg_sentences.json")
