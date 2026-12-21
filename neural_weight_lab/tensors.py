"""Read-only SafeTensors workspaces with bounded views and reversible sparse edits.

Only export writes tensor bytes. Opening a model never loads all its weights,
executes pickle, imports model code, or changes the source checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import shutil
import stat
import struct
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


MAX_HEADER_BYTES = 100_000_000
MAX_WINDOW_CELLS = 65_536
MAX_PATCH_CELLS = 250_000
MAX_HISTORY_CELLS = 250_000
MAX_HISTORY_TRANSACTIONS = 1_000
MAX_READ_ELEMENTS = 100_000_000
MAX_TENSOR_CHUNK_ELEMENTS = 1_048_576
MAX_NAMED_CHAT_TEMPLATES = 64
MAX_CHAT_TEMPLATE_BYTES = 1_048_576
MAX_NAMED_CHAT_TEMPLATE_BYTES = 8 * 1_048_576
NAMED_CHAT_TEMPLATE_DIRECTORY = "additional_chat_templates"
MAX_TOKENIZER_ASSET_BYTES = 128 * 1_048_576
TOKENIZER_FILE_KEYS = ("tokenizer_file", "vocab_file", "merges_file")
PATCH_SCHEMA = "neural-weight-lab.patch.v1"
# Windows historically reports creation time as st_ctime, unlike POSIX's
# metadata change time. Cached fingerprints need content verification there.
_WINDOWS_CREATION_CTIME = os.name == "nt"

# File byte order is little endian, including on big-endian hosts.
DTYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1", "BOOL": "?",
}
EDITABLE_DTYPES = {"F64", "F32", "F16", "BF16"}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path_or_bytes: Path | bytes) -> Any:
    data = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    try:
        return json.loads(data, object_pairs_hook=_no_duplicates)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid UTF-8 JSON metadata.") from exc


def _same(a: float | int, b: float | int) -> bool:
    if a == b:
        return a != 0 or math.copysign(1, a) == math.copysign(1, b)
    return math.isnan(a) and math.isnan(b)


def _encoded_scalar(value: float | int) -> float | int | str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _decode_scalar(value: Any) -> float:
    if value in ("NaN", "Infinity", "-Infinity"):
        return float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Patch values must be numbers.")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("Patch value is out of range.") from exc


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _stat_signature(value) -> tuple[int, int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _named_chat_template_assets(directory: Path) -> dict[str, tuple]:
    """Inspect only the bounded native Transformers named-template directory.

    No contents are read here. Reject unexpected entries rather than silently
    exporting a tokenizer whose available templates differ from its source.
    """
    folder = directory / NAMED_CHAT_TEMPLATE_DIRECTORY
    try:
        before = folder.lstat()
    except FileNotFoundError:
        return {}
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("additional_chat_templates must be a regular directory, not a file or symlink")
    result, total = {}, 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if len(result) >= MAX_NAMED_CHAT_TEMPLATES:
                raise ValueError("additional_chat_templates exceeds the 64-file limit")
            # DirEntry.stat omits inode/device on Windows and can be cached.
            # Fresh no-follow metadata must match the open file's later fstat.
            item = os.stat(entry.path, follow_symlinks=False)
            if not stat.S_ISREG(item.st_mode) or Path(entry.name).suffix != ".jinja":
                raise ValueError("additional_chat_templates accepts only direct regular .jinja files; symlinks and nested directories are unsupported")
            if item.st_size > MAX_CHAT_TEMPLATE_BYTES:
                raise ValueError("A named chat template exceeds the 1 MiB limit")
            total += item.st_size
            if total > MAX_NAMED_CHAT_TEMPLATE_BYTES:
                raise ValueError("Named chat templates exceed the 8 MiB combined limit")
            result[f"{NAMED_CHAT_TEMPLATE_DIRECTORY}/{entry.name}"] = _stat_signature(item)
    if _stat_signature(folder.lstat()) != _stat_signature(before):
        raise ValueError("Named chat template directory changed while inspecting it; reopen the checkpoint")
    return dict(sorted(result.items()))


def _read_named_chat_template(directory: Path, name: str, expected: tuple) -> bytes:
    """Read an already inventoried asset with a byte bound and no symlink follow."""
    relative = Path(name)
    if relative.parent.as_posix() != NAMED_CHAT_TEMPLATE_DIRECTORY or relative.suffix != ".jinja":
        raise ValueError("Invalid native named chat template path")
    folder, path = directory / relative.parent, directory / relative
    descriptor = folder_descriptor = None
    try:
        if hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd:
            folder_descriptor = os.open(folder, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0))
            descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder_descriptor)
            stream = os.fdopen(descriptor, "rb")
            descriptor = None
        else:
            if not stat.S_ISDIR(folder.lstat().st_mode) or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Named chat templates cannot traverse symlinks")
            stream = path.open("rb")
        with stream:
            if _stat_signature(os.fstat(stream.fileno())) != expected:
                raise ValueError("A named chat template changed before reading; reopen the checkpoint")
            payload = stream.read(MAX_CHAT_TEMPLATE_BYTES + 1)
            if len(payload) > MAX_CHAT_TEMPLATE_BYTES:
                raise ValueError("A named chat template exceeds the 1 MiB limit")
            if _stat_signature(os.fstat(stream.fileno())) != expected:
                raise ValueError("A named chat template changed while reading; reopen the checkpoint")
        if not stat.S_ISDIR(folder.lstat().st_mode) or not stat.S_ISREG(path.lstat().st_mode) or _signature(path) != expected:
            raise ValueError("Named chat template files changed while reading; reopen the checkpoint")
        return payload
    except OSError as exc:
        raise ValueError("Could not read a regular local named chat template without following symlinks") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if folder_descriptor is not None:
            os.close(folder_descriptor)


def _declared_tokenizer_assets(directory: Path) -> tuple[dict[str, tuple], dict[str, str]]:
    """Bind explicitly named tokenizer data to portable, regular local files.

    Native tokenizer configuration can otherwise select an absolute path or a
    path relative to the process working directory. Such bytes would not be
    represented by the checkpoint identity or preserved by directory export.
    This reads bounded configuration only, never vocabulary contents.
    """
    config_path = directory / "tokenizer_config.json"
    if not config_path.is_file():
        return {}, {}
    signature = _signature(config_path)
    with config_path.open("rb") as stream:
        payload = stream.read(1_048_577)
    if len(payload) > 1_048_576:
        raise ValueError("tokenizer_config.json exceeds the 1 MiB configuration limit")
    config = _json(payload)
    if not isinstance(config, dict):
        raise ValueError("tokenizer_config.json must contain a JSON object")
    declared = {key: config[key] for key in TOKENIZER_FILE_KEYS if config.get(key) is not None}
    versions = config.get("fast_tokenizer_files", [])
    if not isinstance(versions, list) or len(versions) > 64:
        raise ValueError("fast_tokenizer_files must be a list of at most 64 local JSON filenames")
    names = list(declared.values()) + versions
    assets = {}
    for name in names:
        if (not isinstance(name, str) or not name or len(name) > 255 or
                any(char in name for char in ("/", "\\", ":", "\0")) or name in {".", ".."}
                or name.endswith((".", " "))
                or Path(name).suffix.lower() not in {".json", ".txt", ".model", ".tiktoken", ".bpe", ".vocab"}):
            raise ValueError("Declared tokenizer data must use a direct local filename with a supported data extension; absolute paths, subdirectories and external files are unsupported")
        if (name in versions or declared.get("tokenizer_file") == name) and Path(name).suffix.lower() != ".json":
            raise ValueError("Serialized tokenizer files must use a local .json filename")
        path = directory / name
        try:
            info = path.lstat()
        except OSError as exc:
            raise ValueError(f"Declared tokenizer asset is missing: {name}; place it beside tokenizer_config.json") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Declared tokenizer asset must be a regular local file, not a symlink or directory: {name}")
        if info.st_size > MAX_TOKENIZER_ASSET_BYTES:
            raise ValueError(f"Declared tokenizer asset exceeds the 128 MiB limit: {name}")
        assets[name] = _stat_signature(info)
    if names:
        if not stat.S_ISREG(config_path.lstat().st_mode):
            raise ValueError("Explicit tokenizer asset declarations require a regular local tokenizer_config.json")
        assets["tokenizer_config.json"] = signature
    if _signature(config_path) != signature:
        raise ValueError("Tokenizer configuration changed while inspecting its declared assets; reopen the checkpoint")
    return dict(sorted(assets.items())), declared


def _hash_declared_tokenizer_asset(directory: Path, name: str, expected: tuple,
                                  destination: Path | None = None) -> bytes:
    """Hash and optionally copy a declared asset using bounded owned chunks."""
    path = directory / name
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Declared tokenizer assets cannot traverse symlinks")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    digest, total = hashlib.sha256(), 0
    with os.fdopen(descriptor, "rb") as stream, (destination.open("xb") if destination else nullcontext()) as output:
        if _stat_signature(os.fstat(stream.fileno())) != expected:
            raise ValueError("Declared tokenizer asset changed before reading; reopen the checkpoint")
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            total += len(chunk)
            if total > MAX_TOKENIZER_ASSET_BYTES:
                raise ValueError("Declared tokenizer asset exceeds the 128 MiB limit")
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if _stat_signature(os.fstat(stream.fileno())) != expected:
            raise ValueError("Declared tokenizer asset changed while reading; reopen the checkpoint")
    if not stat.S_ISREG(path.lstat().st_mode) or _signature(path) != expected:
        raise ValueError("Declared tokenizer asset changed while reading; reopen the checkpoint")
    return digest.digest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bf16_encode(value: float) -> int:
    # Round-to-nearest, ties-to-even; don't just truncate a float32's low bits.
    with np.errstate(over="ignore", invalid="ignore"):
        scalar = np.float32(value)
    if not np.isfinite(scalar):
        raise ValueError("Value overflows BF16.")
    bits = int(np.asarray(scalar, dtype="<f4").view("<u4"))
    word = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    rounded = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    if not math.isfinite(rounded):
        raise ValueError("Value overflows BF16.")
    return word


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    start: int
    end: int
    shard: str

    @property
    def count(self) -> int:
        return math.prod(self.shape)

    @property
    def itemsize(self) -> int:
        return np.dtype(DTYPES[self.dtype]).itemsize

    @property
    def matrix_shape(self) -> tuple[int, int]:
        if not self.shape:
            return 1, 1
        if len(self.shape) == 1:
            return 1, self.shape[0]
        return math.prod(self.shape[:-1]), self.shape[-1]


class _Shard:
    def __init__(self, path: Path, key: str):
        self.path = path
        self.signature = _signature(path)
        size = self.signature[2]
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated SafeTensors file: {path.name}")
            length = struct.unpack("<Q", prefix)[0]
            if length < 2 or length > MAX_HEADER_BYTES or length > size - 8:
                raise ValueError(f"Invalid SafeTensors header length: {path.name}")
            raw = handle.read(length)
            if raw[:1] != b"{":
                raise ValueError("SafeTensors JSON header must start with '{'.")
            header = _json(raw)
            if not isinstance(header, dict):
                raise ValueError("SafeTensors header must be an object.")
            self.data_start = 8 + length
            self.specs: dict[str, TensorSpec] = {}
            intervals = []
            for name, item in header.items():
                if name == "__metadata__":
                    if not isinstance(item, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in item.items()):
                        raise ValueError("SafeTensors metadata must contain string values.")
                    continue
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid tensor metadata: {name}")
                dtype = item.get("dtype")
                if not isinstance(dtype, str) or dtype not in DTYPES:
                    raise ValueError(f"Unsupported dtype {dtype!r} in {name}. This version supports standard floats, BF16, integers and BOOL; packed/float8 formats need conversion first.")
                shape = item.get("shape")
                if not isinstance(shape, list) or len(shape) > 32:
                    raise ValueError(f"Invalid shape: {name}")
                shape = tuple(_integer(n, "shape dimension") for n in shape)
                offsets = item.get("data_offsets")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    raise ValueError(f"Invalid data offsets: {name}")
                start, end = (_integer(n, "data offset") for n in offsets)
                expected = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
                if end < start or end - start != expected or end > size - self.data_start:
                    raise ValueError(f"Tensor shape/offset/file size mismatch: {name}")
                self.specs[name] = TensorSpec(name, shape, dtype, start, end, key)
                intervals.append((start, end))
            cursor = 0
            for start, end in sorted(intervals):
                if start != cursor:
                    raise ValueError("SafeTensors data has overlapping tensors or unclaimed bytes.")
                cursor = end
            if cursor != size - self.data_start:
                raise ValueError("SafeTensors file has trailing unclaimed bytes.")
            self.mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        self.mapping.close()


class TensorWorkspace:
    """A single immutable checkpoint plus an in-memory reversible edit overlay."""

    def __init__(self, source: Path):
        self.source = Path(source).expanduser().resolve(strict=True)
        self.revision = 0
        self._overlay: dict[str, dict[int, float]] = {}
        self._transactions: list[dict] = []
        self._cursor = 0
        self._last_transition: tuple[list[dict], str] | None = None
        self._shards: dict[str, _Shard] = {}
        self._specs: dict[str, TensorSpec] = {}
        self._fingerprint_cache: dict | None = None
        self._closed = False
        self._index: Path | None = None
        self._metadata_signature: dict[Path, tuple] = {}
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self) -> None:
        if self.source.is_file():
            if self.source.suffix != ".safetensors":
                raise ValueError("Open a .safetensors file or a checkpoint directory.")
            paths = {self.source.name: self.source}
            weights = None
        elif self.source.is_dir():
            indexes = sorted(self.source.glob("*.safetensors.index.json"))
            if len(indexes) > 1:
                raise ValueError("Several SafeTensors indexes found; use a directory containing one checkpoint.")
            if indexes:
                self._index = indexes[0]
                if self._index.is_symlink() or not self._index.resolve().is_relative_to(self.source):
                    raise ValueError("Checkpoint index must be a regular file inside the checkpoint directory.")
                if self._index.stat().st_size > MAX_HEADER_BYTES:
                    raise ValueError("Checkpoint index is too large.")
                self._metadata_signature[self._index] = _signature(self._index)
                index = _json(self._index)
                weights = index.get("weight_map") if isinstance(index, dict) else None
                if not isinstance(weights, dict) or not weights:
                    raise ValueError("Checkpoint index requires a nonempty weight_map.")
                paths = {}
                for name, relative in weights.items():
                    if not isinstance(name, str) or not isinstance(relative, str):
                        raise ValueError("Invalid checkpoint weight_map.")
                    rel = Path(relative)
                    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or rel.suffix != ".safetensors":
                        raise ValueError("Shard filenames must be relative SafeTensors paths inside the checkpoint.")
                    path = (self.source / rel).resolve(strict=True)
                    if not path.is_relative_to(self.source) or not path.is_file():
                        raise ValueError("Shard path escapes checkpoint directory.")
                    paths[relative] = path
            else:
                files = sorted(self.source.glob("*.safetensors"))
                if len(files) != 1:
                    raise ValueError("Directory must contain one .safetensors file or one sharded index.")
                path = files[0].resolve(strict=True)
                if not path.is_relative_to(self.source):
                    raise ValueError("Checkpoint symlink escapes source directory.")
                paths = {files[0].name: path}
                weights = None
        else:
            raise ValueError("Source is not a regular file or directory.")
        for key, path in sorted(paths.items()):
            shard = _Shard(path, key)
            self._shards[key] = shard
            for name, spec in shard.specs.items():
                if name in self._specs:
                    raise ValueError(f"Duplicate tensor across shards: {name}")
                self._specs[name] = spec
        if weights is not None:
            actual = {name: spec.shard for name, spec in self._specs.items()}
            if actual != weights:
                raise ValueError("Checkpoint index does not exactly match the shard tensors.")
        self._ensure_unchanged()

    def _ensure_unchanged(self) -> None:
        if self._closed:
            raise ValueError("Workspace is closed.")
        for shard in self._shards.values():
            try:
                unchanged = _signature(shard.path) == shard.signature
            except OSError:
                unchanged = False
            if not unchanged:
                raise ValueError("Source checkpoint changed on disk. Reopen it before continuing.")
        for path, signature in self._metadata_signature.items():
            try:
                unchanged = _signature(path) == signature
            except OSError:
                unchanged = False
            if not unchanged:
                raise ValueError("Checkpoint index changed on disk. Reopen it before continuing.")

    def _spec(self, name: str) -> TensorSpec:
        if not isinstance(name, str) or name not in self._specs:
            raise ValueError(f"Unknown tensor: {name}")
        return self._specs[name]

    def _array(self, spec: TensorSpec) -> np.ndarray:
        shard = self._shards[spec.shard]
        return np.ndarray((spec.count,), dtype=DTYPES[spec.dtype], buffer=shard.mapping, offset=shard.data_start + spec.start)

    def _original(self, spec: TensorSpec, flat: int) -> float | int:
        value = self._array(spec)[flat]
        if spec.dtype == "BF16":
            return struct.unpack("<f", struct.pack("<I", int(value) << 16))[0]
        return value.item()

    def _current(self, spec: TensorSpec, flat: int) -> float | int:
        return self._overlay.get(spec.name, {}).get(flat, self._original(spec, flat))

    def _flat(self, spec: TensorSpec, indices: list[int]) -> int:
        if not isinstance(indices, (list, tuple)) or len(indices) != len(spec.shape):
            raise ValueError(f"Indices must contain {len(spec.shape)} dimensions for {spec.name}.")
        flat = 0
        for index, dim in zip(indices, spec.shape):
            index = _integer(index, "index")
            if index >= dim:
                raise ValueError(f"Tensor index out of bounds: {indices}")
            flat = flat * dim + index
        return flat

    @staticmethod
    def _indices(spec: TensorSpec, flat: int) -> list[int]:
        return list(map(int, np.unravel_index(flat, spec.shape))) if spec.shape else []

    @staticmethod
    def _cast(spec: TensorSpec, value: Any) -> float:
        if spec.dtype not in EDITABLE_DTYPES:
            raise ValueError(f"Editing {spec.dtype} tensors is disabled; only floating-point model weights are editable.")
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError("Weight value must be a finite number.")
        try:
            value = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Weight value is not a representable real number.") from exc
        if not math.isfinite(value):
            raise ValueError("Weight value must be finite.")
        if spec.dtype == "BF16":
            word = _bf16_encode(float(value))
            return struct.unpack("<f", struct.pack("<I", word << 16))[0]
        with np.errstate(over="ignore", invalid="ignore"):
            cast = np.asarray(value, dtype=DTYPES[spec.dtype]).item()
        if not math.isfinite(cast):
            raise ValueError(f"Value overflows {spec.dtype}.")
        return float(cast)

    def _check_revision(self, revision: int | None) -> None:
        if revision is not None:
            revision = _integer(revision, "expected revision")
            if revision != self.revision:
                raise ValueError(f"Stale revision {revision}; current revision is {self.revision}. Refresh before editing.")

    def _set(self, name: str, flat: int, value: float) -> None:
        if _same(value, self._original(self._specs[name], flat)):
            if name in self._overlay:
                self._overlay[name].pop(flat, None)
                if not self._overlay[name]:
                    del self._overlay[name]
        else:
            self._overlay.setdefault(name, {})[flat] = value

    def _commit(self, label: str, proposed: list[tuple[str, int, float]]) -> dict:
        changes = []
        for name, flat, after in proposed:
            before = self._current(self._specs[name], flat)
            if not _same(before, after):
                changes.append({"tensor": name, "flat": flat, "before": before, "after": after})
        if not changes:
            return {"revision": self.revision, "changes": 0, "edits": sum(map(len, self._overlay.values()))}
        final_count = sum(map(len, self._overlay.values()))
        for change in changes:
            name, flat = change["tensor"], change["flat"]
            was_edited = flat in self._overlay.get(name, {})
            will_be_edited = not _same(change["after"], self._original(self._specs[name], flat))
            final_count += int(will_be_edited) - int(was_edited)
        if final_count > MAX_PATCH_CELLS:
            raise ValueError(f"Sparse edit limit is {MAX_PATCH_CELLS:,} cells; export and reopen before adding more.")
        history_cells = sum(len(item["entries"]) for item in self._transactions[:self._cursor])
        if history_cells + len(changes) > MAX_HISTORY_CELLS or self._cursor >= MAX_HISTORY_TRANSACTIONS:
            raise ValueError("Undo history capacity reached. Export and reopen the edited checkpoint to continue.")
        self._transactions = self._transactions[:self._cursor]
        item = {"id": self.revision + 1, "label": label, "created_at": _utc(), "entries": changes}
        self._transactions.append(item)
        self._cursor += 1
        for change in changes:
            self._set(change["tensor"], change["flat"], change["after"])
        self._last_transition = changes, "after"
        self.revision += 1
        return {"revision": self.revision, "changes": len(changes), "edits": sum(map(len, self._overlay.values()))}

    def summary(self) -> dict:
        self._ensure_unchanged()
        return {"name": self.source.name, "format": "SafeTensors", "tensors": len(self._specs),
                "parameters": sum(s.count for s in self._specs.values()), "bytes": sum(s.signature[2] for s in self._shards.values()),
                "revision": self.revision, "edits": sum(map(len, self._overlay.values())), "source": str(self.source),
                "shards": len(self._shards), "can_undo": self._cursor > 0, "can_redo": self._cursor < len(self._transactions)}

    def list_tensors(self, query: str = "") -> list[dict]:
        self._ensure_unchanged()
        return [{"name": s.name, "shape": list(s.shape), "dtype": s.dtype, "count": s.count,
                 "editable": s.dtype in EDITABLE_DTYPES, "bytes": s.end - s.start, "edits": len(self._overlay.get(s.name, {}))}
                for s in sorted(self._specs.values(), key=lambda s: s.name) if query.lower() in s.name.lower()]

    def _window(self, spec: TensorSpec, row: int, col: int, rows: int, cols: int) -> tuple[int, int, np.ndarray]:
        row, col = _integer(row, "row"), _integer(col, "col")
        rows, cols = _integer(rows, "rows", 1), _integer(cols, "cols", 1)
        if rows * cols > MAX_WINDOW_CELLS:
            raise ValueError(f"View/transform windows are limited to {MAX_WINDOW_CELLS:,} cells.")
        height, width = spec.matrix_shape
        if spec.count == 0:
            if row != 0 or col != 0:
                raise ValueError("Empty tensor view must start at [0, 0].")
            return 0, 0, np.empty((0, 0), dtype=np.int64)
        if row >= height or col >= width:
            raise ValueError("Matrix window starts outside the tensor.")
        nr, nc = min(rows, height - row), min(cols, width - col)
        positions = (np.arange(row, row + nr, dtype=np.int64)[:, None] * width + np.arange(col, col + nc, dtype=np.int64)[None, :])
        return nr, nc, positions

    def view(self, name: str, row: int = 0, col: int = 0, rows: int = 16, cols: int = 16) -> dict:
        self._ensure_unchanged()
        spec = self._spec(name)
        nr, nc, positions = self._window(spec, row, col, rows, cols)
        original = [[self._original(spec, int(flat)) for flat in line] for line in positions]
        values = [[self._current(spec, int(flat)) for flat in line] for line in positions]
        numeric = np.asarray(values, dtype=np.float64)
        finite = numeric[np.isfinite(numeric)]
        scale = (float(np.abs(finite).max()) or 1.0) if finite.size else 1.0
        normalized = finite / scale
        stats = {"min": float(finite.min()) if finite.size else None, "max": float(finite.max()) if finite.size else None,
                 "mean": float(normalized.mean()) * scale if finite.size else None,
                 "std": float(normalized.std()) * scale if finite.size else None,
                 "scope": "visible window; finite values only", "cells": nr * nc, "nonfinite": int(numeric.size - finite.size)}
        def safe(matrix):
            return [[v if math.isfinite(v) else None for v in line] for line in matrix]
        return {"name": name, "shape": list(spec.shape), "dtype": spec.dtype, "editable": spec.dtype in EDITABLE_DTYPES,
                "matrix_shape": list(spec.matrix_shape), "row": row, "col": col, "rows": nr, "cols": nc,
                "values": safe(values), "original_values": safe(original), "stats": stats, "revision": self.revision}

    def edit(self, name: str, indices: list[int], value: float, expected_revision: int | None = None) -> dict:
        self._ensure_unchanged()
        self._check_revision(expected_revision)
        spec = self._spec(name)
        flat, actual = self._flat(spec, indices), self._cast(spec, value)
        result = self._commit(f"Set {name}{indices}", [(name, flat, actual)])
        return {**result, "requested_value": value, "effective_value": actual, "indices": list(indices), "tensor": name}

    def transform(self, name: str, operation: str, value: float = 0, row: int = 0, col: int = 0,
                  rows: int = 16, cols: int = 16, expected_revision: int | None = None) -> dict:
        self._ensure_unchanged()
        self._check_revision(expected_revision)
        spec = self._spec(name)
        if operation not in {"scale", "add", "zero"}:
            raise ValueError("Operation must be scale, add, or zero.")
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("Transform value must be finite.")
        _, _, positions = self._window(spec, row, col, rows, cols)
        proposed = []
        for flat in positions.flat:
            old = self._current(spec, int(flat))
            new = 0 if operation == "zero" else old * value if operation == "scale" else old + value
            proposed.append((name, int(flat), self._cast(spec, new)))
        return self._commit(f"{operation.capitalize()} {name} window [{row}, {col}]", proposed)

    def undo(self) -> dict:
        self._ensure_unchanged()
        if self._cursor == 0:
            raise ValueError("Nothing to undo.")
        item = self._transactions[self._cursor - 1]
        for entry in item["entries"]:
            self._set(entry["tensor"], entry["flat"], entry["before"])
        self._cursor -= 1
        self._last_transition = item["entries"], "before"
        self.revision += 1
        return {"revision": self.revision, "changes": len(item["entries"]), "label": item["label"]}

    def redo(self) -> dict:
        self._ensure_unchanged()
        if self._cursor == len(self._transactions):
            raise ValueError("Nothing to redo.")
        item = self._transactions[self._cursor]
        for entry in item["entries"]:
            self._set(entry["tensor"], entry["flat"], entry["after"])
        self._cursor += 1
        self._last_transition = item["entries"], "after"
        self.revision += 1
        return {"revision": self.revision, "changes": len(item["entries"]), "label": item["label"]}

    def _changes_since(self, revision: int | None, limit: int):
        """Return bounded final values for one transition, or require a full read.

        The cursor alone is insufficient after undo, redo or branching history.
        Keep only a reference to the latest transaction, never a second overlay.
        """
        self._ensure_unchanged()
        if self._last_transition is None or revision != self.revision - 1:
            return None
        entries, field = self._last_transition
        if len(entries) > limit:
            return None
        result = {}
        for entry in entries:
            value = entry[field]
            if not math.isfinite(value):
                return None
            result.setdefault(entry["tensor"], []).append((entry["flat"], value))
        return result

    def history(self) -> list[dict]:
        self._ensure_unchanged()
        return [{"id": item["id"], "label": item["label"], "created_at": item["created_at"],
                 "changes": len(item["entries"]), "active": i < self._cursor}
                for i, item in enumerate(self._transactions)]

    def read_tensor(self, name: str) -> np.ndarray:
        self._ensure_unchanged()
        spec = self._spec(name)
        if spec.count > MAX_READ_ELEMENTS:
            raise ValueError("Full tensor materialization exceeds 100 million elements; use a bounded view.")
        raw = self._array(spec)
        if spec.dtype == "BF16":
            values = (raw.astype("<u4") << 16).view("<f4")
        else:
            values = raw.copy()
        for flat, value in self._overlay.get(name, {}).items():
            values[flat] = value
        return values.reshape(spec.shape)

    def iter_tensor_chunks(self, name: str, chunk_elements: int = MAX_TENSOR_CHUNK_ELEMENTS):
        """Yield owned flat arrays with current edits, without full materialization.

        Chunk arrays never retain a view into the source mmap. Consumers must
        finish iteration to establish the final source/revision check. The
        workspace is serialized by callers; mutations between yields fail rather
        than silently assembling values from multiple revisions.
        """
        self._ensure_unchanged()
        spec = self._spec(name)
        chunk_elements = _integer(chunk_elements, "chunk_elements", 1)
        if chunk_elements > MAX_TENSOR_CHUNK_ELEMENTS:
            raise ValueError(f"Tensor chunks are limited to {MAX_TENSOR_CHUNK_ELEMENTS:,} elements")
        revision = self.revision
        changes = sorted(self._overlay.get(name, {}).items())
        cursor = 0
        for start in range(0, spec.count, chunk_elements):
            self._ensure_unchanged()
            if self.revision != revision:
                raise ValueError("Workspace revision changed during tensor streaming")
            stop = min(start + chunk_elements, spec.count)
            raw = self._array(spec)[start:stop]
            values = (raw.astype("<u4") << 16).view("<f4") if spec.dtype == "BF16" else raw.copy()
            del raw
            while cursor < len(changes) and changes[cursor][0] < stop:
                flat, value = changes[cursor]
                values[flat - start] = value
                cursor += 1
            yield start, values
        self._ensure_unchanged()
        if self.revision != revision:
            raise ValueError("Workspace revision changed during tensor streaming")

    def _fingerprint(self) -> dict:
        self._ensure_unchanged()
        if self._fingerprint_cache is None:
            files = []
            for key, shard in sorted(self._shards.items()):
                files.append({"name": key, "size": shard.signature[2], "sha256": _file_sha256(shard.path)})
            self._ensure_unchanged()
            identity = json.dumps(files, separators=(",", ":"), sort_keys=True).encode()
            self._fingerprint_cache = {"sha256": hashlib.sha256(identity).hexdigest(), "files": files}
        else:
            self._verify_cached_bytes()
        # Caller cannot mutate the cached fingerprint.
        return json.loads(json.dumps(self._fingerprint_cache))

    def _verify_cached_bytes(self) -> None:
        """Compensate for Windows creation-time stat semantics at publish points.

        Browsing still uses cheap stat checks. Portable patches and checkpoint
        exports must not trust cached hashes if a writer restored mtime.
        """
        if not _WINDOWS_CREATION_CTIME or self._fingerprint_cache is None:
            return
        for expected in self._fingerprint_cache["files"]:
            try:
                unchanged = _file_sha256(self._shards[expected["name"]].path) == expected["sha256"]
            except OSError:
                unchanged = False
            if not unchanged:
                raise ValueError("Source checkpoint changed on disk. Reopen it before continuing.")
        self._ensure_unchanged()

    def patch(self) -> dict:
        return {"schema": PATCH_SCHEMA, "created_at": _utc(), "base": self._fingerprint(), "revision": self.revision,
                "edits": [{"tensor": name, "indices": self._indices(self._specs[name], flat),
                           "old": _encoded_scalar(self._original(self._specs[name], flat)), "new": value}
                          for name, values in sorted(self._overlay.items()) for flat, value in sorted(values.items())]}

    def apply_patch(self, data: dict) -> dict:
        self._ensure_unchanged()
        if not isinstance(data, dict) or data.get("schema") != PATCH_SCHEMA:
            raise ValueError("Unsupported patch schema.")
        if data.get("base") != self._fingerprint():
            raise ValueError("Patch fingerprint does not match this exact source checkpoint.")
        entries = data.get("edits")
        if not isinstance(entries, list) or len(entries) > MAX_PATCH_CELLS:
            raise ValueError("Patch requires a bounded edits array.")
        proposed, seen = [], set()
        for entry in entries:
            if not isinstance(entry, dict) or not all(k in entry for k in ("tensor", "indices", "old", "new")):
                raise ValueError("Invalid patch entry.")
            spec = self._spec(entry["tensor"])
            flat = self._flat(spec, entry["indices"])
            if (spec.name, flat) in seen:
                raise ValueError("Duplicate tensor index in patch.")
            seen.add((spec.name, flat))
            old = _decode_scalar(entry["old"])
            if not _same(old, self._original(spec, flat)):
                raise ValueError("Patch old value differs from the original checkpoint.")
            new = self._cast(spec, entry["new"])
            current = self._current(spec, flat)
            if not _same(current, old) and not _same(current, new):
                raise ValueError("Patch conflicts with existing workspace edits. Undo them before importing.")
            proposed.append((spec.name, flat, new))
        return self._commit("Import verified patch", proposed)

    def apply_changes(self, changes: list[dict], expected_revision: int,
                      label: str = "Apply measured proposal") -> dict:
        """Apply a measured proposal atomically against this exact current revision.

        Unlike portable patches, a proposal's old values refer to the current
        overlay, so it can follow previous edits. No edits occur until every
        coordinate, expected old value, and dtype conversion has been checked.
        """
        self._ensure_unchanged()
        self._check_revision(_integer(expected_revision, "expected revision"))
        if not isinstance(changes, list) or len(changes) > MAX_PATCH_CELLS:
            raise ValueError("Proposal requires a bounded list of changes.")
        if not isinstance(label, str) or not label or len(label) > 512:
            raise ValueError("Proposal label must contain 1 to 512 characters.")
        proposed, seen = [], set()
        for change in changes:
            if not isinstance(change, dict) or not all(k in change for k in ("tensor", "indices", "old_value", "new_value")):
                raise ValueError("Invalid proposal change.")
            spec = self._spec(change["tensor"])
            flat = self._flat(spec, change["indices"])
            key = (spec.name, flat)
            if key in seen:
                raise ValueError("Duplicate tensor index in proposal.")
            seen.add(key)
            old = _decode_scalar(change["old_value"])
            if not _same(old, self._current(spec, flat)):
                raise ValueError("Proposal old value no longer matches the current workspace.")
            proposed.append((spec.name, flat, self._cast(spec, change["new_value"])))
        return self._commit(label, proposed)

    def _write_overlay(self, paths: dict[str, Path]) -> None:
        grouped: dict[str, list[tuple[int, bytes]]] = {}
        for name, cells in self._overlay.items():
            spec = self._specs[name]
            shard = self._shards[spec.shard]
            for flat, value in cells.items():
                raw = struct.pack("<H", _bf16_encode(value)) if spec.dtype == "BF16" else np.asarray(value, dtype=DTYPES[spec.dtype]).tobytes()
                grouped.setdefault(spec.shard, []).append((shard.data_start + spec.start + flat * spec.itemsize, raw))
        for shard, changes in grouped.items():
            with paths[shard].open("r+b") as handle:
                for offset, raw in sorted(changes):
                    handle.seek(offset)
                    handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())

    def export(self, destination: Path) -> dict:
        self._ensure_unchanged()
        if _WINDOWS_CREATION_CTIME:
            # Establish or verify the baseline before copying; verify again
            # before publishing to catch source mutations during the copy.
            self._fingerprint()
        destination = Path(destination).expanduser().resolve()
        if destination.exists():
            raise FileExistsError("Export destination already exists; choose a new name.")
        if destination == self.source or (self.source.is_dir() and destination.is_relative_to(self.source)):
            raise ValueError("Export must be outside the original checkpoint.")
        if self.source.is_file() and destination == self.source.parent:
            raise ValueError("Export must not overwrite the original checkpoint directory.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        is_file = destination.suffix == ".safetensors"
        if is_file and len(self._shards) != 1:
            raise ValueError("Sharded checkpoint export requires a directory destination.")
        stage: Path | None = None
        try:
            if is_file:
                descriptor, temp_name = tempfile.mkstemp(prefix=".nwl-export-", dir=destination.parent)
                os.close(descriptor)
                stage = Path(temp_name)
                key, shard = next(iter(self._shards.items()))
                shutil.copyfile(shard.path, stage)
                self._write_overlay({key: stage})
                self._ensure_unchanged()
                self._verify_cached_bytes()
                # Hard-link publishes the finished file atomically without replacement.
                os.link(stage, destination)
                stage.unlink()
                stage = None
            else:
                base = self.source if self.source.is_dir() else self.source.parent
                template_assets = _named_chat_template_assets(base)
                tokenizer_assets, _declared = _declared_tokenizer_assets(base)
                stage = Path(tempfile.mkdtemp(prefix=".nwl-export-", dir=destination.parent))
                paths = {}
                for key, shard in self._shards.items():
                    output = stage / key
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(shard.path, output)
                    paths[key] = output
                # Copy inert config/tokenizer assets only. Never copy executable model
                # code, pickle checkpoints, environment files, or escaping symlinks.
                known_assets = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                                "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
                                "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "vocab.bpe",
                                "chat_template.jinja", "chat_template.json", "preprocessor_config.json", "processor_config.json",
                                "nwl_model.json", "examples.json"}
                for item in base.iterdir():
                    if item.is_symlink() or not item.is_file() or item.name in tokenizer_assets:
                        continue
                    if (item.name in known_assets or item == self._index) and item.stat().st_size <= 128 * 1024 * 1024:
                        # A standalone shard must not inherit a multi-shard index.
                        if item.name.endswith(".safetensors.index.json") and item != self._index:
                            continue
                        shutil.copyfile(item, stage / item.name)
                tokenizer_hashes = {}
                for name, signature in tokenizer_assets.items():
                    tokenizer_hashes[name] = _hash_declared_tokenizer_asset(base, name, signature, stage / name)
                template_hashes = {}
                for name, signature in template_assets.items():
                    payload = _read_named_chat_template(base, name, signature)
                    output = stage / name
                    output.parent.mkdir(exist_ok=True)
                    output.write_bytes(payload)
                    template_hashes[name] = hashlib.sha256(payload).digest()
                self._write_overlay(paths)
                self._ensure_unchanged()
                self._verify_cached_bytes()
                current_tokenizer_assets, _declared = _declared_tokenizer_assets(base)
                if current_tokenizer_assets != tokenizer_assets:
                    raise ValueError("Declared tokenizer assets changed during export; reopen the checkpoint")
                for name, signature in tokenizer_assets.items():
                    if _hash_declared_tokenizer_asset(base, name, signature) != tokenizer_hashes[name]:
                        raise ValueError("Declared tokenizer contents changed during export; reopen the checkpoint")
                if _named_chat_template_assets(base) != template_assets:
                    raise ValueError("Named chat template files changed during export; reopen the checkpoint")
                for name, signature in template_assets.items():
                    if hashlib.sha256(_read_named_chat_template(base, name, signature)).digest() != template_hashes[name]:
                        raise ValueError("Named chat template contents changed during export; reopen the checkpoint")
                if destination.exists():
                    raise FileExistsError("Export destination appeared while exporting.")
                os.rename(stage, destination)
                stage = None
            return {"path": str(destination), "revision": self.revision, "edits": sum(map(len, self._overlay.values())),
                    "format": "SafeTensors", "source_unchanged": True, "includes_config": not is_file}
        finally:
            if stage is not None:
                if stage.is_dir():
                    shutil.rmtree(stage)
                else:
                    stage.unlink(missing_ok=True)

    def close(self) -> None:
        for shard in self._shards.values():
            shard.close()
        self._shards.clear()
        self._closed = True

    def __enter__(self) -> "TensorWorkspace":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
