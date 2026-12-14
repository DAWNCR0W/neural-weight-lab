from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sqlite3
from threading import Barrier

import numpy as np
import pytest

from neural_weight_lab import exact_store
from neural_weight_lab.exact_store import ExactStore, SOURCES


@pytest.fixture
def plan():
    return {
        "name": "Exact test",
        "examples": [{"prompt": "First"}, {"prompt": "Second"}],
        "tensors": [{"tensor": "W", "shape": [2, 2000], "count": 4000},
                    {"tensor": "bias", "shape": [2], "count": 2}],
        "coordinates": 4002,
    }


def scores(*numbers):
    return np.asarray(numbers, dtype=np.float64)


def test_partial_ranges_can_resume_without_confusing_missing_and_zero(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        assert store.stats() == []
        assert list(store.gaps(0, "W", 0, 8)) == [(0, 8)]
        assert store.publish(0, "W", 4, scores(1, 2, 3), "head", checks=[{"offset": 5, "direct": 2.5}]) == 3
        assert store.publish(1, "W", 0, scores(0, 0), "zero") == 2
        assert store.publish(0, "bias", 0, scores(-1), "full") == 1

    with ExactStore(tmp_path, plan) as store:
        assert list(store.gaps(0, "W", 1, 8)) == [(1, 4), (7, 8)]
        assert list(store.gaps(0, "W", 5, 7)) == []
        assert list(store.gaps(1, "W", 0, 3)) == [(2, 3)]
        values, sources = store.read(1, "W", 0, 3)
        np.testing.assert_equal(values, scores(0, 0, np.nan))
        assert sources.tolist() == [SOURCES.index("zero"), SOURCES.index("zero"), 0]
        values, sources = store.read(0, "W", 5, 8)
        np.testing.assert_equal(values, scores(2, 3, np.nan))
        assert sources.tolist() == [SOURCES.index("head"), SOURCES.index("head"), 0]
        assert store.check(0, "W", 5) == 2.5
        assert store.check(0, "W", 6) is None
        assert store.checks(0, "W", 0, 4000) == {5: 2.5}
        assert store.stats() == [
            {"example": 0, "tensor": "W", "source": "head", "count": 3, "checked": 1, "max_error": 0.5},
            {"example": 0, "tensor": "bias", "source": "full", "count": 1, "checked": 0, "max_error": 0},
            {"example": 1, "tensor": "W", "source": "zero", "count": 2, "checked": 0, "max_error": 0},
        ]


def test_resume_supports_changed_chunk_boundaries_and_rolls_back_conflicts(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        assert store.publish(0, "W", 3, scores(3, 4), "replay") == 2
        assert store.publish(0, "W", 7, scores(7, 8), "replay") == 2
        assert store.publish(0, "W", 2, np.arange(2, 10), "replay") == 4
        assert store.publish(0, "W", 3, np.arange(3, 8), "replay") == 0
        assert store.publish(0, "W", 3, np.arange(3, 8), "replay", checks=[{"offset": 6, "direct": 5.25}]) == 0
        with pytest.raises(ValueError, match="conflict"):
            store.publish(0, "W", 1, scores(1, 2, 999), "replay")
        with pytest.raises(ValueError, match="conflict"):
            store.publish(0, "W", 1, scores(1, 2, 3), "full")
        with pytest.raises(ValueError, match="conflict"):
            store.publish(0, "W", 1, np.arange(1, 10), "replay", checks=[
                {"offset": 1, "direct": 1.125}, {"offset": 6, "direct": 999},
            ])
        assert store.check(0, "W", 1) is None
        assert store.check(0, "W", 6) == 5.25
        assert list(store.gaps(0, "W", 0, 11)) == [(0, 2), (10, 11)]
        ((example, tensor, start, values, source, checks),) = list(store.iter_blocks())
        assert (example, tensor, start, source, checks) == (
            0, "W", 2, "replay", [{"offset": 6, "direct": 5.25}],
        )
        np.testing.assert_equal(values, np.arange(2, 10))


def test_read_only_coverage_filters_sources_and_checks(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        store.publish(0, "W", 0, np.arange(1000), "tail")
        store.publish(0, "W", 1000, np.arange(1000, 2000), "tail", checks=[{"offset": 1999, "direct": 2000}])
        store.publish(0, "W", 2000, scores(1, 2, 3), "full", checks=[
            {"offset": 2000, "direct": 1}, {"offset": 2002, "direct": 3},
        ])
        assert list(store.ranges(0, "W", 1, 2600)) == [(1, 2003)]
        assert list(store.ranges(0, "W", 1, 1999, sources=["tail"])) == [(1, 1999)]
        assert list(store.ranges(0, "W", 0, 2300, sources=["full"])) == [(2000, 2003)]
        assert list(store.ranges(0, "W", 0, 2300, sources=[])) == []
        assert list(store.ranges(0, "W", 0, 2300, checked=True)) == [(1999, 2001), (2002, 2003)]
        assert list(store.ranges(0, "W", 0, 2300, checked=True, sources=["tail"])) == [(1999, 2000)]
        with pytest.raises(ValueError, match="pending"):
            # The error should identify the offending filter.
            list(store.ranges(0, "W", 0, 2300, sources=["pending"]))


def test_snapshot_reuses_verified_blocks_and_fetches_only_the_uncached_suffix(tmp_path, plan, monkeypatch):
    with ExactStore(tmp_path, plan) as store:
        store.publish(0, "W", 0, np.arange(2000), "head")
        store.publish(0, "W", 2000, np.arange(2000, 4000), "tail")
        verified = []
        decode = store._decode

        def track(example, tensor, row):
            verified.append(row[0])
            return decode(example, tensor, row)

        monkeypatch.setattr(store, "_decode", track)
        with store.snapshot():
            store.read(0, "W", 10, 20)
            with store.snapshot():
                values, codes = store.read(0, "W", 20, 30)
                assert np.all(codes == SOURCES.index("head"))
                values[:] = -1
            assert store.read(0, "W", 21, 22)[0].tolist() == [21.]
            values, codes = store.read(0, "W", 1998, 2002)
            np.testing.assert_equal(values, scores(1998, 1999, 2000, 2001))
            assert codes.tolist() == [SOURCES.index("head")] * 2 + [SOURCES.index("tail")] * 2
            store.read(0, "W", 2002, 2020)
            assert verified == [0, 2000]
            with sqlite3.connect(store.path) as connection:
                connection.execute("UPDATE blocks SET data = zeroblob(length(data)) WHERE start = 2000")
            assert store.read(0, "W", 2002, 2003)[0].tolist() == [2002.]
        with store.snapshot(), pytest.raises(ValueError, match="measurement data"):
            store.read(0, "W", 2002, 2003)


def test_snapshot_cache_budget_evicts_least_recently_read_block(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(exact_store, "_SNAPSHOT_CACHE_BYTES", 2000 * np.dtype("<f8").itemsize)
    with ExactStore(tmp_path, plan) as store:
        store.publish(0, "W", 0, np.arange(2000), "head")
        store.publish(1, "W", 0, np.arange(2000), "head")
        verified = []
        decode = store._decode

        def track(example, tensor, row):
            verified.append(example)
            return decode(example, tensor, row)

        monkeypatch.setattr(store, "_decode", track)
        with store.snapshot():
            for i in (0, 0, 1, 1, 0):
                store.read(i, "W", 20, 30)
            assert verified == [0, 1, 0]
        store.read(0, "W", 10, 15)
        store.read(0, "W", 15, 20)
        assert verified == [0, 1, 0, 0, 0]


def test_long_range_gap_walk_can_commit_without_retaining_read_cursor(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        for offset in range(0, 2300, 2):
            store.publish(0, "W", offset, scores(1), "tail")
        gaps = store.gaps(0, "W", 0, 2400)
        for start, stop in gaps:
            store.publish(0, "W", start, np.zeros(stop - start), "zero")
        assert list(store.gaps(0, "W", 0, 2450)) == [(2400, 2450)]
        with store.snapshot():
            _, sources = store.read(0, "W", 0, 2399)
            assert np.all(sources > 0)
            with pytest.raises(ValueError, match="Close the read snapshot"):
                store.publish(0, "W", 2400, scores(2), "tail")


def test_concurrent_writers_and_snapshot(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        barrier = Barrier(4)

        def publish(index):
            with ExactStore(tmp_path, plan) as sibling:
                values = np.arange(index * 10, index * 10 + 20)
                barrier.wait(timeout=10)
                return sibling.publish(0, "W", index * 10, values, "batch")

        with store.snapshot():
            assert store.stats() == []
            with ThreadPoolExecutor(max_workers=4) as pool:
                assert sum(pool.map(publish, range(4))) == 50
            assert store.stats() == []
        values, sources = store.read(0, "W", 0, 50)
        np.testing.assert_equal(values, np.arange(50))
        assert np.all(sources == SOURCES.index("batch"))
        assert store.stats()[0]["count"] == 50


def test_concurrent_first_open(tmp_path, plan):
    barrier = Barrier(8)

    def publish(index):
        barrier.wait(timeout=10)
        with ExactStore(tmp_path, plan) as store:
            return store.publish(0, "W", index, scores(index), "full")

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(publish, range(8))) == 8
    with ExactStore(tmp_path, plan) as store:
        values, _ = store.read(0, "W", 0, 8)
    np.testing.assert_equal(values, np.arange(8))


def test_backup_has_wal_changes_and_merges_into_different_chunk_boundaries(tmp_path, plan):
    source, destination, exported = [tmp_path / name for name in ("source", "destination", "exported")]
    for path in (source, destination, exported):
        path.mkdir()
    with ExactStore(source, plan) as store, ExactStore(source, plan) as reader:
        with reader.snapshot():
            assert reader.stats() == []
            store.publish(1, "W", 0, np.arange(2000), "head", checks=[{"offset": 1024, "direct": 1024.125}])
            store.backup(exported / "evidence.sqlite3")
            with pytest.raises(FileExistsError):
                store.backup(exported / "evidence.sqlite3")
    with ExactStore(exported, plan) as shard, ExactStore(destination, plan) as store:
        store.publish(1, "W", 900, np.arange(900, 1500), "head")
        for example, tensor, start, values, source, checks in shard.iter_blocks():
            assert store.publish(example, tensor, start, values, source, checks=checks) == 1400
        assert store.stats() == shard.stats()
        assert store.check(1, "W", 1024) == 1024.125


def test_rejects_invalid_metadata_ranges_and_data(tmp_path, plan):
    with ExactStore(tmp_path, plan) as store:
        with pytest.raises(ValueError, match="range outside"):
            store.read(0, "W", 3995, 4001)
        with pytest.raises(ValueError, match="plan"):
            list(store.gaps(2, "bias", 0, 1))
        with pytest.raises(ValueError, match="finite"):
            store.publish(0, "W", 0, scores(np.nan), "full")
        with pytest.raises(ValueError, match="finite"):
            store.publish(0, "W", 0, scores(1), "zero")
        with pytest.raises(ValueError, match="source"):
            store.publish(0, "W", 0, scores(1), "estimate")
        store.publish(0, "W", 0, scores(0.125), "tail", checks=[{"offset": 0, "direct": 0.125}])
        with sqlite3.connect(store.path) as conn:
            conn.execute("UPDATE checks SET direct = 1")
        with pytest.raises(ValueError, match="cross-check data"):
            store.check(0, "W", 0)
        with sqlite3.connect(store.path) as conn:
            conn.execute("UPDATE blocks SET data = ?", (bytes(8),))
        with pytest.raises(ValueError, match="measurement data"):
            store.read(0, "W", 0, 1)
        with pytest.raises(ValueError, match="measurement data"):
            list(store.iter_blocks())

    wrong = {**plan, "name": "Incompatible"}
    with pytest.raises(ValueError, match="scan plan"):
        ExactStore(tmp_path, wrong)
    wrong = deepcopy(plan)
    wrong["tensors"][0]["shape"] = [1]
    with pytest.raises(ValueError, match="layout"):
        ExactStore(tmp_path, wrong)


def test_rejects_database_sidecar_symlink(tmp_path, plan):
    link = tmp_path / "evidence.sqlite3-wal"
    try:
        link.symlink_to(tmp_path / "absent")
    except OSError:
        pytest.skip("Symlinks are unavailable")
    with pytest.raises(ValueError, match="regular files"):
        ExactStore(tmp_path, plan)
