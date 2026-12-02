import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import cache_workers
from cellgemma_kit.assets.cache import SCHEMA, build_once, cache_dir, record_manifest
from cellgemma_kit.assets.local import LocalDirSource


def _write_x(d: Path) -> None:
    (d / "x").write_text("ok")


def test_cache_path_is_keyed_by_repo_revision_and_schema(mini_source: LocalDirSource) -> None:
    p = cache_dir(mini_source)
    assert mini_source.revision in p.parts
    assert f"v{SCHEMA}" in p.parts


def test_cache_root_honours_kit_cache_then_xdg_then_home(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "kit"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_dir(mini_source).is_relative_to(tmp_path / "kit")
    monkeypatch.delenv("CELLGEMMA_KIT_CACHE")
    assert cache_dir(mini_source).is_relative_to(tmp_path / "xdg" / "cellgemma-kit")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert cache_dir(mini_source).is_relative_to(tmp_path / "home" / ".cache" / "cellgemma-kit")


def test_hostile_revision_cannot_escape_the_cache_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "kit"))
    for revision in ("../../etc", "..", "a/b", "refs/pr/1"):
        src = LocalDirSource(tmp_path, revision=revision)
        assert cache_dir(src).is_relative_to(tmp_path / "kit")
        assert ".." not in cache_dir(src).parts


def test_distinct_revisions_and_repos_get_distinct_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "kit"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a-b").mkdir()
    dirs = {
        cache_dir(LocalDirSource(tmp_path / "a", revision="r1")),
        cache_dir(LocalDirSource(tmp_path / "a", revision="r2")),
        cache_dir(LocalDirSource(tmp_path / "a-b", revision="r1")),
        cache_dir(LocalDirSource(tmp_path / "a", revision="x/y")),
        cache_dir(LocalDirSource(tmp_path / "a", revision="x--y")),
    }
    assert len(dirs) == 5


def test_build_once_is_atomic_and_leaves_no_temp_dir(tmp_path: Path) -> None:
    def build(d: Path) -> None:
        (d / "x").write_text("ok")

    out = build_once(tmp_path / "target", build)
    assert (out / "x").read_text() == "ok"
    assert not list(tmp_path.glob("*.tmp*"))


def test_build_once_supports_a_file_target(tmp_path: Path) -> None:
    def build(p: Path) -> None:
        p.write_text("ok")

    out = build_once(tmp_path / "f.bin", build, directory=False)
    assert out.read_text() == "ok"
    assert not list(tmp_path.glob("*.tmp*"))


def test_build_once_creates_missing_parents(tmp_path: Path) -> None:
    out = build_once(tmp_path / "a" / "b" / "t", _write_x)
    assert (out / "x").read_text() == "ok"


def test_build_once_skips_the_builder_when_target_exists(tmp_path: Path) -> None:
    (tmp_path / "t").mkdir()
    called: list[int] = []
    build_once(tmp_path / "t", lambda _d: called.append(1))
    assert called == []


def test_build_once_runs_the_builder_exactly_once_under_concurrency(tmp_path: Path) -> None:
    calls: list[int] = []
    barrier = threading.Barrier(8)

    def build(d: Path) -> None:
        calls.append(1)
        (d / "x").write_text("ok")

    def worker(_: int) -> Path:
        barrier.wait()  # all eight arrive before any build starts
        return build_once(tmp_path / "t", build)

    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(worker, range(8)))
    assert len(calls) == 1
    assert all(o == tmp_path / "t" for o in outs)


def test_waiters_block_until_a_slow_build_finishes(tmp_path: Path) -> None:
    """The waiter is provably queued on the lock while the builder is still working."""
    started = threading.Event()
    waiting = threading.Event()
    returned = threading.Event()
    seen_by_waiter: list[bool] = []

    def slow(d: Path) -> None:
        started.set()
        assert waiting.wait(timeout=10)
        time.sleep(0.3)  # ample time for a non-blocking waiter to come back
        assert not returned.is_set(), "waiter returned while the build was still running"
        (d / "x").write_text("ok")

    def waiter() -> None:
        started.wait(timeout=10)
        waiting.set()
        out = build_once(tmp_path / "t", lambda _d: pytest.fail("waiter must not build"))
        seen_by_waiter.append((out / "x").exists())
        returned.set()

    t = threading.Thread(target=waiter)
    t.start()
    build_once(tmp_path / "t", slow)
    t.join(timeout=10)
    assert seen_by_waiter == [True]


def test_sixteen_processes_produce_one_build(tmp_path: Path) -> None:
    """A file lock, not an in-process one: separate interpreters must still serialise."""
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(16) as pool:
        pool.map(cache_workers.build_slowly, [str(tmp_path)] * 16)
    assert (tmp_path / "t" / "x").read_text() == "ok"
    assert (tmp_path / "calls").read_text().splitlines() == ["1"]


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod does not restrict root")
def test_existing_target_is_returned_without_touching_the_filesystem(tmp_path: Path) -> None:
    (tmp_path / "t").mkdir()
    tmp_path.chmod(0o555)  # read-only parent, like a baked container image
    try:
        assert build_once(tmp_path / "t", _write_x) == tmp_path / "t"
        assert not list(tmp_path.glob("*.lock"))
    finally:
        tmp_path.chmod(0o755)


def test_temp_debris_from_any_pid_is_swept(tmp_path: Path) -> None:
    stale = tmp_path / "t.tmp-999999"
    stale.mkdir()
    (stale / "junk").write_text("30 MB left by a crash")
    build_once(tmp_path / "t", _write_x)
    assert not stale.exists()


def test_very_long_paths_still_make_a_legal_component(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path / "kit"))
    tail = Path(*(["t" * 40] * 4))  # 160 chars, longer than the readable limit
    first = tmp_path / "one" / tail
    second = tmp_path / "two" / tail  # identical in its last 100 chars; differs only earlier
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    a = cache_dir(LocalDirSource(first, revision="r"))
    b = cache_dir(LocalDirSource(second, revision="r"))
    assert all(len(part.encode()) <= 255 for part in a.parts)
    a.mkdir(parents=True)  # the filesystem accepts it
    assert a != b  # only the hash suffix can tell these apart


def test_failed_build_leaves_no_partial_cache(tmp_path: Path) -> None:
    def build(d: Path) -> None:
        (d / "x").write_text("half")
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        build_once(tmp_path / "t", build)
    assert not (tmp_path / "t").exists()
    assert not list(tmp_path.glob("*.tmp*"))


def test_failed_build_does_not_poison_the_next_attempt(tmp_path: Path) -> None:
    def bad(d: Path) -> None:
        (d / "x").write_text("half")
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        build_once(tmp_path / "t", bad)
    out = build_once(tmp_path / "t", _write_x)
    assert [p.name for p in out.iterdir()] == ["x"]


def test_stale_temp_dir_from_a_crashed_process_is_cleared(tmp_path: Path) -> None:
    stale = tmp_path / f"t.tmp-{os.getpid()}"
    stale.mkdir()
    (stale / "junk").write_text("left by a crash")
    out = build_once(tmp_path / "t", _write_x)
    assert [p.name for p in out.iterdir()] == ["x"]


def test_manifest_records_sizes_schema_and_kit_version(
    mini_source: LocalDirSource, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CELLGEMMA_KIT_CACHE", str(tmp_path))
    record_manifest(mini_source, "kg_sentences.json")
    record_manifest(mini_source, "controls_sample.json")
    manifest = json.loads((cache_dir(mini_source) / "manifest.json").read_text())
    assert manifest["schema"] == SCHEMA
    assert isinstance(manifest["kit_version"], str)
    assert manifest["sources"]["kg_sentences.json"] == (
        mini_source.path("kg_sentences.json").stat().st_size
    )
    assert set(manifest["sources"]) == {"kg_sentences.json", "controls_sample.json"}
