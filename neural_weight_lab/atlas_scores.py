"""Read and write bounded chunks of signed attribution scores."""
from __future__ import annotations

import math
import mmap
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHUNK_ELEMENTS = 1_048_576
TOP_PER_DIRECTION = 32
ITEM_BYTES = 2
_BF16 = np.dtype("<u2")
_FP32 = np.dtype("<f4")
_FORMATS = {"bf16": _BF16, "fp32": _FP32}


def _format(storage_dtype):
    if not isinstance(storage_dtype, str) or storage_dtype not in _FORMATS:
        raise ValueError("Atlas scores must be stored as bf16 or fp32")
    return _FORMATS[storage_dtype]


@dataclass(frozen=True)
class _Tensor:
    name: str
    shape: tuple[int, ...]
    count: int
    offset: int
    aliases: tuple[str, ...]


def _layout(tensors):
    layout = {}
    offset = 0
    for row in tensors:
        name, shape = row["tensor"], tuple(row["shape"])
        count, start, aliases = row["count"], row["offset"], tuple(row.get("aliases", ()))
        if (not isinstance(name, str) or not name or name in layout
                or any(type(size) is not int or size <= 0 for size in shape)
                or type(count) is not int or count != math.prod(shape)
                or type(start) is not int or start != offset
                or any(not isinstance(alias, str) or not alias for alias in aliases)):
            raise ValueError("Invalid contiguous atlas tensor layout")
        layout[name] = _Tensor(name, shape, count, start, aliases)
        offset += count
    if not layout:
        raise ValueError("The atlas needs at least one nonempty tensor")
    return layout, offset


def _encode(scores):
    bits = scores.view(np.uint32)
    # Values at or above the bfloat16 overflow midpoint round to infinity.
    # This check also catches every infinity and NaN payload before rounding.
    if ((bits & 0x7FFF_FFFF) >= 0x7F7F_8000).any():
        raise ValueError("Atlas scores must be finite and representable as bfloat16")
    # Match torch's bfloat16 round-to-nearest, with ties going to the even
    # mantissa. Keep the float32 exponent so tiny effects remain measurable.
    return ((bits + (0x7FFF + ((bits >> 16) & 1))) >> 16).astype(_BF16)


def _decode(encoded):
    bits = encoded.astype(np.uint32)
    bits <<= 16
    return bits.view(np.float32)


def _shortlist(values, offset, best, direction):
    # If this chunk cannot improve a full shortlist, avoid partitioning it.
    maximum = values.max() if direction == 1 else -values.min()
    if maximum <= 0 or (len(best) == TOP_PER_DIRECTION and maximum <= abs(best[-1][1])):
        return best
    strengths = values if direction == 1 else -values
    shortlist_size = min(len(strengths), TOP_PER_DIRECTION)
    boundary = len(strengths) - shortlist_size
    cutoff = np.partition(strengths, boundary)[boundary]
    choices = np.flatnonzero(strengths > max(cutoff, 0.0))
    if cutoff > 0:
        ties = np.flatnonzero(strengths == cutoff)[:shortlist_size - len(choices)]
        choices = np.concatenate((choices, ties))
    new = [[offset + int(index), float(values[index])] for index in choices]
    return sorted(best + new, key=lambda item: (-abs(item[1]), item[0]))[:TOP_PER_DIRECTION]


@dataclass
class _Summary:
    written: int = 0
    nonzero: int = 0
    absolute_sum: float = 0.0
    positive: list = field(default_factory=list)
    negative: list = field(default_factory=list)

    def add(self, offset, values):
        self.written += len(values)
        self.nonzero += int(np.count_nonzero(values))
        self.absolute_sum += float(np.abs(values).sum(dtype=np.float64))
        self.positive = _shortlist(values, offset, self.positive, 1)
        self.negative = _shortlist(values, offset, self.negative, -1)

    def result(self, tensor, unused):
        leading = self.positive[:1] + self.negative[:1]
        peak = min(leading, key=lambda item: (-abs(item[1]), item[0]))[1] if leading else 0.0
        return {
            "tensor": tensor.name, "mean_abs": self.absolute_sum / tensor.count,
            "peak": peak, "nonzero": self.nonzero, "unused": unused,
            "positive": self.positive, "negative": self.negative,
        }


class ScoreWriter:
    """Stream one example to a new file, with at most one chunk in flight.

    Calls may originate from different autograd threads. A tensor's chunks
    must arrive in order, though chunks from other tensors can interleave.
    Incomplete files are removed when the context exits.
    """

    def __init__(self, path: Path, tensors: list[dict], cancel_check=None, *, storage_dtype="bf16"):
        self.path = Path(path)
        self._dtype = _format(storage_dtype)
        self._layout, count = _layout(tensors)
        self._size = count * self._dtype.itemsize
        self._cancel = cancel_check or (lambda: None)
        self._summaries = {name: _Summary() for name in self._layout}
        self._lock = threading.Lock()
        self._file = None
        self._finished = False

    def __enter__(self):
        self._cancel()
        self._file = self.path.open("xb", buffering=0)
        try:
            self._file.truncate(self._size)
        except BaseException:
            self._file.close()
            self._file = None
            self.path.unlink(missing_ok=True)
            raise
        return self

    def _write(self, offset, encoded):
        self._file.seek(offset * self._dtype.itemsize)
        if self._file.write(encoded) != encoded.nbytes:
            raise OSError("Incomplete write to atlas score file")

    def _check_writable(self):
        if self._finished or self._file is None:
            raise ValueError("Atlas score writer is closed")
        self._cancel()

    def emit(self, tensor, offset, chunk):
        with self._lock:
            self._check_writable()
            spec = self._layout.get(tensor)
            if spec is None:
                raise ValueError(f"Unknown atlas tensor {tensor!r}")
            summary = self._summaries[tensor]
            if (not isinstance(chunk, np.ndarray) or chunk.dtype != np.float32
                    or chunk.ndim != 1 or not chunk.flags.c_contiguous
                    or not 0 < chunk.size <= CHUNK_ELEMENTS):
                raise ValueError("Expected a bounded contiguous vector of float32 atlas scores")
            if type(offset) is not int or offset != summary.written or offset + chunk.size > spec.count:
                raise ValueError(f"Unexpected score offset or length for {tensor}")
            if self._dtype == _BF16:
                encoded = _encode(chunk)
                values = _decode(encoded)
            else:
                if not np.isfinite(chunk).all():
                    raise ValueError("Atlas scores must be finite in fp32")
                encoded = chunk.astype(self._dtype, copy=False)
                values = chunk
            self._write(spec.offset + offset, encoded)
            summary.add(offset, values)

    def finish(self, unused):
        """Record disconnected tensors as zero and confirm all other data arrived."""
        with self._lock:
            self._check_writable()
            names = set(unused)
            if not names <= self._layout.keys() or len(names) != len(unused):
                raise ValueError("Unknown or duplicate unused atlas tensor")
            for name, spec in self._layout.items():
                expected = 0 if name in names else spec.count
                if self._summaries[name].written != expected:
                    raise ValueError(f"Incomplete or inconsistent atlas scores for {name}")
            # Explicit zero writes also work on filesystems where extending
            # a file alone does not guarantee reads from the new region.
            if names:
                zeros = np.zeros(CHUNK_ELEMENTS, dtype=self._dtype)
                for name in names:
                    spec = self._layout[name]
                    for offset in range(0, spec.count, CHUNK_ELEMENTS):
                        self._cancel()
                        size = min(CHUNK_ELEMENTS, spec.count - offset)
                        self._write(spec.offset + offset, zeros[:size])
            if os.fstat(self._file.fileno()).st_size != self._size:
                raise OSError("Atlas score file has an unexpected size")
            os.fsync(self._file.fileno())
            self._finished = True
            return [self._summaries[name].result(spec, name in names) for name, spec in self._layout.items()]

    def __exit__(self, exc_type, exc_value, traceback):
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
                if not self._finished:
                    self.path.unlink(missing_ok=True)


class ScoreReader:
    """Map random lookups, or stream full scans without retaining mapped pages."""

    def __init__(self, path: Path, tensors: list[dict], *, storage_dtype="bf16"):
        self.path = Path(path)
        self._dtype = _format(storage_dtype)
        self._layout, count = _layout(tensors)
        self._size = count * self._dtype.itemsize
        self._aliases = {}
        for name, spec in self._layout.items():
            for alias in spec.aliases:
                if self._layout.get(alias, spec) != spec or self._aliases.get(alias, name) != name:
                    raise ValueError(f"Ambiguous atlas tensor alias {alias!r}")
                self._aliases[alias] = name
        self._stream = None
        self._sequential = False
        self._mapping = None

    def sequential(self):
        """Choose bounded file reads for an exhaustive pass before entering."""
        self._sequential = True
        return self

    def __enter__(self):
        handle = self.path.open("rb")
        try:
            if os.fstat(handle.fileno()).st_size != self._size:
                raise ValueError("Atlas score file has an unexpected size")
            if self._sequential:
                self._stream = handle
            else:
                self._mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        finally:
            if self._stream is None:
                handle.close()
        return self

    def _spec(self, tensor):
        spec = self._layout.get(self._aliases.get(tensor, tensor))
        if spec is None:
            raise ValueError(f"Unknown atlas tensor {tensor!r}")
        if self._mapping is None and self._stream is None:
            raise ValueError("Atlas score reader is closed")
        return spec

    def _raw(self, count, offset):
        start = offset * self._dtype.itemsize
        if self._stream is not None:
            if count > CHUNK_ELEMENTS:
                raise ValueError("Use chunks for large sequential reads.")
            self._stream.seek(start)
            raw = self._stream.read(count * self._dtype.itemsize)
            if len(raw) != count * self._dtype.itemsize:
                raise ValueError("Truncated atlas score file.")
            return np.frombuffer(raw, dtype=self._dtype, count=count)
        return np.frombuffer(self._mapping, dtype=self._dtype, count=count, offset=start)

    def _decode(self, values):
        if self._dtype == _BF16:
            return _decode(values)
        return values.astype(np.float32, copy=True)

    def value(self, tensor, indices):
        spec = self._spec(tensor)
        if len(indices) != len(spec.shape):
            raise ValueError(f"Expected {len(spec.shape)} indices for {tensor}")
        flat = 0
        for index, size in zip(indices, spec.shape):
            if type(index) is not int or not 0 <= index < size:
                raise ValueError(f"Atlas coordinate out of range for {tensor}")
            flat = flat * size + index
        return float(self._decode(self._raw(1, spec.offset + flat))[0])

    def slice(self, tensor, axis, index):
        spec = self._spec(tensor)
        if len(spec.shape) != 2 or type(axis) is not int or axis not in (0, 1):
            raise ValueError("Atlas slices require a matrix row or column")
        if type(index) is not int or not 0 <= index < spec.shape[axis]:
            raise ValueError(f"Atlas slice out of range for {tensor}")
        rows, cols = spec.shape
        if axis == 0:
            return self._decode(self._raw(cols, spec.offset + index * cols))
        # The strided view touches only the selected column when decoded.
        raw = self._raw(spec.count, spec.offset)
        return self._decode(raw[index:rows * cols:cols])

    def chunks(self, tensor, *, start=0, stop=None):
        """Read a flat range in bounded chunks and yield tensor-local offsets."""
        spec = self._spec(tensor)
        stop = spec.count if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= spec.count:
            raise ValueError(f"Atlas chunk range out of bounds for {tensor}")
        for offset in range(start, stop, CHUNK_ELEMENTS):
            size = min(CHUNK_ELEMENTS, stop - offset)
            yield offset, self._decode(self._raw(size, spec.offset + offset))

    def __exit__(self, exc_type, exc_value, traceback):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
