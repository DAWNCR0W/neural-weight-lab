"""Persist immutable, partially measured coordinate ranges in a local atlas."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import sqlite3
import stat
from struct import pack
import sys
import time

import numpy as np

from .atlas import _digest

SOURCES = ("pending", "head", "tail", "full", "replay", "batch", "zero")
_SOURCE_CODES = {name: i for i, name in enumerate(SOURCES) if i}
_MAX_ELEMENTS = 1_048_576
_SNAPSHOT_CACHE_BYTES = 64 * 1024**2
_SNAPSHOT_CACHE_ENTRIES = 128
_SMALL_BLOCK = 1024
_ZERO = _SOURCE_CODES["zero"]
_FLOAT = np.dtype("<f8")
_DATABASE = "evidence.sqlite3"
_VERSION = 1

_SCHEMA = (
    """CREATE TABLE identity (version INTEGER NOT NULL, plan TEXT NOT NULL)""",
    """CREATE TABLE blocks (
        example INTEGER NOT NULL, tensor INTEGER NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL,
        source INTEGER NOT NULL, data BLOB NOT NULL, digest BLOB NOT NULL,
        PRIMARY KEY (example, tensor, start)
    ) WITHOUT ROWID""",
    """CREATE TABLE checks (
        example INTEGER NOT NULL, tensor INTEGER NOT NULL, offset INTEGER NOT NULL,
        direct REAL NOT NULL, error REAL NOT NULL, digest BLOB NOT NULL,
        PRIMARY KEY (example, tensor, offset)
    ) WITHOUT ROWID""",
    """CREATE TABLE totals (
        example INTEGER NOT NULL, tensor INTEGER NOT NULL, source INTEGER NOT NULL,
        count INTEGER NOT NULL, checked INTEGER NOT NULL, max_error REAL NOT NULL,
        PRIMARY KEY (example, tensor, source)
    ) WITHOUT ROWID""",
)

# Include the preceding block if it overlaps the requested start. The index
# can locate it and the following blocks without inspecting earlier ranges.
_BLOCKS = """
    SELECT {fields} FROM blocks
    WHERE example = ? AND tensor = ? AND stop > ? AND start = (
        SELECT max(start) FROM blocks WHERE example = ? AND tensor = ? AND start < ?
    )
    UNION ALL
    SELECT {fields} FROM blocks WHERE example = ? AND tensor = ? AND start >= ? AND start < ?
    ORDER BY start LIMIT ?
"""
_CHECKS = """
    SELECT example, tensor, offset, direct, error, digest FROM checks
    WHERE example = ? AND tensor = ? AND offset >= ? AND offset < ? ORDER BY offset
"""
_TOTALS = """
    INSERT INTO totals VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT (example, tensor, source) DO UPDATE SET
        count = count + excluded.count, checked = checked + excluded.checked,
        max_error = max(max_error, excluded.max_error)
"""


def _layout(plan):
    try:
        examples, tensors, coordinates = plan["examples"], plan["tensors"], plan["coordinates"]
        if not isinstance(examples, list) or not examples or not isinstance(tensors, list) or not tensors:
            raise ValueError
        counts = {}
        for row in tensors:
            name, count, shape = row["tensor"], row["count"], row["shape"]
            if (not isinstance(name, str) or not name or name in counts or type(count) is not int
                    or not 0 < count < 2**63 or not isinstance(shape, (tuple, list))
                    or any(type(n) is not int or n < 1 for n in shape) or math.prod(shape) != count):
                raise ValueError
            counts[name] = count
        if type(coordinates) is not int or coordinates != sum(counts.values()):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid exhaustive analysis layout.") from exc
    return len(examples), counts


def _valid_path(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        # SQLite removes the sidecar files when the last connection closes.
        return
    if not stat.S_ISREG(mode):
        raise ValueError("Exhaustive analysis data must be stored in regular files.")


def _block_hash(example, tensor, start, stop, source, raw):
    checksum = hashlib.sha256(pack("<5Q", example, tensor, start, stop, source))
    checksum.update(raw)
    return checksum.digest()


def _check_hash(example, tensor, offset, direct, error):
    return hashlib.sha256(pack("<3Q2d", example, tensor, offset, direct, error)).digest()


def _enable_wal(connection):
    deadline = time.monotonic() + 30
    while True:
        try:
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            if mode != "wal":
                mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode != "wal":
                raise ValueError("Exhaustive analysis needs a local directory with SQLite WAL support.")
            return
        except sqlite3.OperationalError as exc:
            # Busy timeout alone does not reliably cover competing journal-mode
            # transitions on a new or freshly backed up file.
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


class ExactStore:
    """One connection per worker or read request.

    Range writes and check additions are atomic. Workers on the same host can
    publish to this database concurrently. Completed ranges remain readable
    during analysis, and the database can be copied through SQLite backup.
    """

    def __init__(self, path: Path, plan: dict):
        count, layout = _layout(plan)
        path = Path(path)
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Exhaustive analysis data needs an existing regular directory.")
        self.path = path / _DATABASE
        for suffix in ("", "-wal", "-shm", "-journal"):
            _valid_path(self.path.with_name(self.path.name + suffix))
        self._examples = count
        self._names = tuple(layout)
        self._ids = {name: i for i, name in enumerate(self._names)}
        self._counts = tuple(layout.values())
        self._read_cache = None
        self._read_cache_bytes = 0
        self._connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            self._connection.execute("PRAGMA trusted_schema = OFF")
            self._connection.execute("PRAGMA synchronous = FULL")
            if sys.maxsize > 2**32:
                self._connection.execute("PRAGMA mmap_size = 134217728")
            _enable_wal(self._connection)
            identity = (_VERSION, _digest(plan))
            if self._identity() is None:
                # Two workers may concurrently create their first block.
                with self._transaction("BEGIN IMMEDIATE"):
                    if self._identity() is None:
                        for statement in _SCHEMA:
                            self._connection.execute(statement)
                        self._connection.execute("INSERT INTO identity VALUES (?, ?)", identity)
            if self._identity() != [identity]:
                raise ValueError("Exact measurements do not match the current scan plan.")
        except BaseException:
            self.close()
            raise

    def _identity(self):
        tables = {row[0] for row in self._connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not tables:
            return None
        if tables != {"identity", "blocks", "checks", "totals"}:
            raise ValueError("Invalid exhaustive analysis database.")
        return self._connection.execute("SELECT version, plan FROM identity LIMIT 2").fetchall()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._read_cache = None
        self._read_cache_bytes = 0
        self._connection.close()

    @contextmanager
    def _transaction(self, statement):
        self._connection.execute(statement)
        try:
            yield
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise

    @contextmanager
    def snapshot(self):
        """Keep multiple reads on one consistent view of committed ranges."""
        if self._connection.in_transaction:
            yield self
        else:
            with self._transaction("BEGIN"):
                # A behavior search typically advances in smaller steps than
                # the verified on-disk blocks. Reuse the last block per tensor
                # and example only while SQLite holds the same read view.
                self._read_cache = OrderedDict()
                try:
                    yield self
                finally:
                    self._read_cache = None
                    self._read_cache_bytes = 0

    def backup(self, destination):
        """Write a standalone SQLite file, including every committed WAL page."""
        destination = Path(destination)
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        try:
            connection = sqlite3.connect(destination)
            try:
                self._connection.backup(connection)
                connection.execute("PRAGMA journal_mode = DELETE")
            finally:
                connection.close()
        except BaseException:
            destination.unlink(missing_ok=True)
            raise

    def _bounds(self, example, name, start, stop):
        if type(example) is not int or not 0 <= example < self._examples:
            raise ValueError("Example index outside the scan plan.")
        if not isinstance(name, str) or name not in self._ids:
            raise ValueError("Tensor outside the scan plan.")
        tensor = self._ids[name]
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= self._counts[tensor]:
            raise ValueError("Coordinate range outside the tensor.")
        return tensor

    def _blocks(self, example, tensor, start, stop, *, data=False, limit=-1):
        fields = "start, stop, source, data, digest" if data else "start, stop, source"
        return self._connection.execute(_BLOCKS.format(fields=fields), (
            example, tensor, start, example, tensor, start, example, tensor, start, stop, limit,
        ))

    def _block_bounds(self, tensor, start, stop, source):
        if (not 0 <= tensor < len(self._counts) or not 0 <= start < stop <= self._counts[tensor]
                or not 0 < source < len(SOURCES) or stop - start > _MAX_ELEMENTS):
            raise ValueError("Invalid measurement range metadata.")

    def _payload(self, example, tensor, row):
        start, stop, source, raw, digest = row
        self._block_bounds(tensor, start, stop, source)
        expected_bytes = 0 if source == _ZERO else (stop - start) * _FLOAT.itemsize
        if (type(raw) is not bytes or len(raw) != expected_bytes
                or digest != _block_hash(example, tensor, start, stop, source, raw)):
            raise ValueError("Saved measurement data is incomplete or changed.")
        return raw

    def _decode(self, example, tensor, row):
        start, stop, source, _, _ = row
        raw = self._payload(example, tensor, row)
        if source == _ZERO:
            return np.zeros(stop - start, dtype=_FLOAT)
        values = np.frombuffer(raw, dtype=_FLOAT)
        if not np.all(np.isfinite(values)):
            raise ValueError("Saved measurement data includes an invalid score.")
        return values

    def gaps(self, example: int, tensor: str, start: int, stop: int):
        """Stream vacant ranges without holding a read cursor across yields."""
        tensor = self._bounds(example, tensor, start, stop)
        while start < stop:
            rows = self._blocks(example, tensor, start, stop, limit=1024).fetchall()
            for before, after, source in rows:
                self._block_bounds(tensor, before, after, source)
                if before > start:
                    yield start, before
                start = max(start, after)
            if len(rows) < 1024:
                if start < stop:
                    yield start, stop
                return

    def ranges(self, example: int, tensor: str, start: int, stop: int, *,
               sources=None, checked=False, cancel_check=None):
        """Stream contiguous evidence coverage without loading measurement scores."""
        tensor = self._bounds(example, tensor, start, stop)
        if start == stop:
            return
        if sources is not None:
            sources = (sources,) if isinstance(sources, str) else tuple(sources)
            for name in sources:
                if not isinstance(name, str) or name not in _SOURCE_CODES:
                    raise ValueError(f"Unknown completed measurement source {name!r}.")
        codes = None if sources is None else tuple(_SOURCE_CODES[name] for name in dict.fromkeys(sources))
        if codes == ():
            return
        if checked:
            cursor = self._covered_checks(example, tensor, start, stop, codes)
        else:
            cursor = self._blocks(example, tensor, start, stop)
        pending = None
        try:
            for index, row in enumerate(cursor):
                if cancel_check and index % 1024 == 0:
                    cancel_check()
                if checked:
                    self._decode_check(row)
                    first, last = row[2], row[2] + 1
                else:
                    first, last, source = row
                    self._block_bounds(tensor, first, last, source)
                    if codes is not None and source not in codes:
                        continue
                first, last = max(first, start), min(last, stop)
                if pending and first < pending[1]:
                    raise ValueError("Saved measurement ranges overlap.")
                if pending and pending[1] == first:
                    pending = (pending[0], last)
                else:
                    if pending:
                        yield pending
                    pending = (first, last)
            if pending:
                yield pending
        finally:
            cursor.close()

    def _covered_checks(self, example, tensor, start, stop, codes):
        args = (example, tensor, start, stop)
        if codes is None:
            return self._connection.execute(_CHECKS, args)
        placeholders = ", ".join("?" for _ in codes)
        return self._connection.execute(f"""
            SELECT example, tensor, offset, direct, error, digest FROM checks AS c
            WHERE example = ? AND tensor = ? AND offset >= ? AND offset < ? AND (
                SELECT source FROM blocks AS b
                WHERE b.example = c.example AND b.tensor = c.tensor AND b.start <= c.offset AND b.stop > c.offset
                ORDER BY b.start DESC LIMIT 1
            ) IN ({placeholders}) ORDER BY offset
        """, (*args, *codes))

    def _remember_block(self, key, before, after, source, decoded):
        cache = self._read_cache
        if cache is None:
            return
        old = cache.pop(key, None)
        if old:
            self._read_cache_bytes -= old[3].nbytes
        if decoded.nbytes > _SNAPSHOT_CACHE_BYTES:
            return
        while (len(cache) >= _SNAPSHOT_CACHE_ENTRIES
               or self._read_cache_bytes + decoded.nbytes > _SNAPSHOT_CACHE_BYTES):
            _, removed = cache.popitem(last=False)
            self._read_cache_bytes -= removed[3].nbytes
        cache[key] = before, after, source, decoded
        self._read_cache_bytes += decoded.nbytes

    def read(self, example: int, tensor: str, start: int, stop: int):
        """Return values and source codes. Gaps have NaN and source code 0."""
        tensor = self._bounds(example, tensor, start, stop)
        if stop - start > _MAX_ELEMENTS:
            raise ValueError(f"Read at most {_MAX_ELEMENTS:,} scores at a time.")
        key = example, tensor
        cached = self._read_cache.get(key) if self._read_cache is not None else None
        if cached and cached[0] <= start < cached[1]:
            self._read_cache.move_to_end(key)
            before, after, source, decoded = cached
            if stop <= after:
                return decoded[start - before:stop - before].copy(), np.full(stop - start, source, dtype=np.uint8)
        else:
            cached = None
        values = np.full(stop - start, np.nan, dtype=_FLOAT)
        sources = np.zeros(stop - start, dtype=np.uint8)
        if start == stop:
            return values, sources
        next_start = start
        end = -1
        if cached:
            before, end, source, decoded = cached
            values[:end - start] = decoded[start - before:]
            sources[:end - start] = source
            next_start = end
        cursor = self._blocks(example, tensor, next_start, stop, data=True)
        try:
            for row in cursor:
                before, after, source, _, _ = row
                if before < end:
                    raise ValueError("Saved measurement ranges overlap.")
                decoded = self._decode(example, tensor, row)
                lo, hi = max(start, before), min(stop, after)
                values[lo - start:hi - start] = decoded[lo - before:hi - before]
                sources[lo - start:hi - start] = source
                self._remember_block(key, before, after, source, decoded)
                end = after
        finally:
            cursor.close()
        return values, sources

    def _decode_check(self, row):
        example, tensor, offset, direct, error, digest = row
        if (not 0 <= example < self._examples or not 0 <= tensor < len(self._counts)
                or not 0 <= offset < self._counts[tensor] or not math.isfinite(direct)
                or not math.isfinite(error) or error < 0
                or digest != _check_hash(example, tensor, offset, direct, error)):
            raise ValueError("Saved cross-check data is incomplete or changed.")
        return direct

    def checks(self, example: int, tensor: str, start: int, stop: int):
        tensor = self._bounds(example, tensor, start, stop)
        return {row[2]: self._decode_check(row)
                for row in self._connection.execute(_CHECKS, (example, tensor, start, stop))}

    def check(self, example: int, tensor: str, offset: int):
        if type(offset) is not int:
            raise ValueError("Invalid coordinate offset.")
        return self.checks(example, tensor, offset, offset + 1).get(offset)

    def _overlap(self, example, tensor, start, stop, values, source):
        gaps = []
        end = start
        for row in self._blocks(example, tensor, start, stop, data=True):
            before, after, existing_source, _, _ = row
            lo, hi = max(start, before), min(stop, after)
            if existing_source != source or lo < end or not np.array_equal(
                    values[lo - start:hi - start], self._decode(example, tensor, row)[lo - before:hi - before]):
                raise ValueError("Saved measurements conflict with this range.")
            if lo > end:
                gaps.append((end, lo))
            end = hi
        if end < stop:
            gaps.append((end, stop))
        return gaps

    def _insert(self, example, tensor, start, stop, values, source):
        # Keep small consecutive writes compact without delaying their commit.
        # Zero ranges have no stored scores and can merge over wider spans.
        merge_limit = _MAX_ELEMENTS if source == _ZERO else _SMALL_BLOCK
        if stop - start < merge_limit:
            preceding = self._connection.execute(
                """SELECT start, stop, source, data, digest FROM blocks
                   WHERE example = ? AND tensor = ? AND start < ? ORDER BY start DESC LIMIT 1""",
                (example, tensor, start),
            ).fetchone()
            following = self._connection.execute(
                """SELECT start, stop, source, data, digest FROM blocks
                   WHERE example = ? AND tensor = ? AND start = ?""", (example, tensor, stop),
            ).fetchone()
            chunks = [values]
            if (preceding and preceding[1] == start and preceding[2] == source
                    and stop - preceding[0] <= merge_limit):
                if source == _ZERO:
                    self._payload(example, tensor, preceding)
                else:
                    chunks.insert(0, self._decode(example, tensor, preceding))
                start = preceding[0]
                self._connection.execute("DELETE FROM blocks WHERE example = ? AND tensor = ? AND start = ?",
                                         (example, tensor, start))
            if following and following[2] == source and following[1] - start <= merge_limit:
                if source == _ZERO:
                    self._payload(example, tensor, following)
                else:
                    chunks.append(self._decode(example, tensor, following))
                stop = following[1]
                self._connection.execute("DELETE FROM blocks WHERE example = ? AND tensor = ? AND start = ?",
                                         (example, tensor, following[0]))
            if source != _ZERO and len(chunks) > 1:
                values = np.concatenate(chunks, dtype=_FLOAT)
        raw = b"" if source == _ZERO else values.tobytes()
        checksum = _block_hash(example, tensor, start, stop, source, raw)
        self._connection.execute("INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 (example, tensor, start, stop, source, raw, checksum))

    def _publish_checks(self, example, tensor, start, values, checks):
        checked = 0
        max_error = 0.0
        for item in checks:
            try:
                offset, direct = item["offset"], item["direct"]
                if (type(offset) is not int or not start <= offset < start + len(values)
                        or type(direct) not in (int, float) or not math.isfinite(direct)):
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Invalid coordinate cross-check.") from exc
            direct = float(direct) or 0.0
            error = abs(float(values[offset - start]) - direct)
            if not math.isfinite(error):
                raise ValueError("Cross-check difference needs to be finite.")
            previous = self._connection.execute(_CHECKS, (example, tensor, offset, offset + 1)).fetchone()
            if previous is not None:
                if self._decode_check(previous) != direct or previous[4] != error:
                    raise ValueError("Saved cross-check conflicts with this measurement.")
                continue
            checksum = _check_hash(example, tensor, offset, direct, error)
            self._connection.execute("INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?)",
                                     (example, tensor, offset, direct, error, checksum))
            checked += 1
            max_error = max(max_error, error)
        return checked, max_error

    def publish(self, example: int, tensor: str, start: int, values: np.ndarray, source: str, *, checks=None):
        """Commit one range. Identical overlapping values can be imported again."""
        if not isinstance(source, str) or source not in _SOURCE_CODES:
            raise ValueError("Choose a completed measurement source.")
        source = _SOURCE_CODES[source]
        values = np.asarray(values, dtype=_FLOAT)
        if (values.ndim != 1 or not 0 < len(values) <= _MAX_ELEMENTS or not np.all(np.isfinite(values))
                or (source == _ZERO and np.any(values != 0))):
            raise ValueError("Provide a bounded range of finite measurement scores.")
        if type(start) is not int:
            raise ValueError("Invalid coordinate range start.")
        stop = start + len(values)
        tensor = self._bounds(example, tensor, start, stop)
        if self._connection.in_transaction:
            raise ValueError("Close the read snapshot before writing measurements.")
        with self._transaction("BEGIN IMMEDIATE"):
            gaps = self._overlap(example, tensor, start, stop, values, source)
            for lo, hi in gaps:
                self._insert(example, tensor, lo, hi, values[lo - start:hi - start], source)
            count = sum(hi - lo for lo, hi in gaps)
            checked, max_error = self._publish_checks(example, tensor, start, values, () if checks is None else checks)
            if count or checked:
                self._connection.execute(_TOTALS, (example, tensor, source, count, checked, max_error))
        return count

    def stats(self):
        """Return compact totals by example, tensor, and evidence source."""
        results = []
        totals = defaultdict(int)
        for example, tensor, source, count, checked, max_error in self._connection.execute(
                "SELECT * FROM totals ORDER BY example, tensor, source"):
            totals[example, tensor] += count
            if (not 0 <= example < self._examples or not 0 <= tensor < len(self._counts)
                    or not 0 < source < len(SOURCES) or not 0 <= checked <= count
                    or not 0 < totals[example, tensor] <= self._counts[tensor]
                    or not math.isfinite(max_error) or max_error < 0):
                raise ValueError("Invalid measurement totals.")
            results.append({"example": example, "tensor": self._names[tensor], "source": SOURCES[source],
                            "count": count, "checked": checked, "max_error": max_error})
        return results

    def iter_blocks(self):
        """Stream validated ranges and checks for import into an identical plan."""
        with self.snapshot():
            check_rows = self._connection.execute("SELECT * FROM checks ORDER BY example, tensor, offset")
            blocks = self._connection.execute("SELECT * FROM blocks ORDER BY example, tensor, start")
            try:
                check = check_rows.fetchone()
                preceding = (-1, -1, 0)
                for example, tensor, *row in blocks:
                    lo, hi, source, _, _ = row
                    start = (example, tensor, lo)
                    stop = (example, tensor, hi)
                    if not 0 <= example < self._examples or start < preceding:
                        raise ValueError("Invalid saved measurement range order.")
                    values = self._decode(example, tensor, row)
                    attached = []
                    while check is not None and check[:3] < stop:
                        if check[:3] < start:
                            raise ValueError("Cross-check is missing its saved measurement.")
                        direct = self._decode_check(check)
                        if check[4] != abs(float(values[check[2] - lo]) - direct):
                            raise ValueError("Saved cross-check is inconsistent.")
                        attached.append({"offset": check[2], "direct": direct})
                        check = check_rows.fetchone()
                    yield example, self._names[tensor], lo, values, SOURCES[source], attached
                    preceding = stop
                if check is not None:
                    raise ValueError("Cross-check is missing its saved measurement.")
            finally:
                blocks.close()
                check_rows.close()
