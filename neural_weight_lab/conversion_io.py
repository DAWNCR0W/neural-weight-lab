"""Bounded SafeTensors I/O shared by checkpoint conversion paths."""

from __future__ import annotations

import json
import math
import mmap
import shutil
import stat
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tensors import (
    DTYPES,
    MAX_HEADER_BYTES,
    MAX_TOKENIZER_ASSET_BYTES,
    _declared_tokenizer_assets,
    _hash_declared_tokenizer_asset,
    _integer,
    _json,
    _named_chat_template_assets,
    _read_named_chat_template,
    _signature,
)

OUTPUT_DTYPES = {"float16": "F16", "float32": "F32"}
_STORAGE_DTYPES = {**DTYPES, "F8_E4M3": "u1", "F8_E5M2": "u1", "F8_E8M0": "u1"}
_CHUNK_ELEMENTS = 1_048_576
_SHARD_BYTES = 2_000_000_000
_CONFIG_BYTES = 1_048_576
_SIDECARS = {
    "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model", "vocab.bpe", "tokenizer.tiktoken", "chat_template.jinja", "chat_template.json",
    "preprocessor_config.json", "processor_config.json",
}
_QUANTIZATION_CONFIG_FIELDS = (
    "quantization_config", "quantization", "compression_config", "load_in_4bit", "load_in_8bit",
)


def _regular(path: Path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular local file: {path.name}")
    return info


def _read_json(path: Path, limit: int):
    if _regular(path).st_size > limit:
        raise ValueError(f"{path.name} exceeds the metadata size limit.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds the metadata size limit.")
    return _json(raw)


def read_checkpoint_config(source: Path) -> dict:
    source = Path(source)
    directory = source if source.is_dir() else source.parent
    value = _read_json(directory / "config.json", _CONFIG_BYTES)
    if not isinstance(value, dict):
        raise ValueError("config.json must contain an object.")
    return value


@dataclass(frozen=True)
class TensorEntry:
    shape: tuple[int, ...]
    dtype: str
    path: Path
    offset: int

    @property
    def count(self) -> int:
        return math.prod(self.shape)


def _paths(source: Path):
    if source.is_file():
        if source.suffix != ".safetensors":
            raise ValueError("Choose a SafeTensors checkpoint.")
        if any(source.parent.glob("*.safetensors.index.json")):
            raise ValueError("Choose the complete checkpoint folder for sharded SafeTensors.")
        return [source], None
    indexes = sorted(source.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError("Choose a folder containing one SafeTensors model.")
    if indexes:
        index = _read_json(indexes[0], MAX_HEADER_BYTES)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("The SafeTensors index needs a nonempty weight_map.")
        shards = set()
        for filename in weight_map.values():
            if (not isinstance(filename, str) or any(ch in filename for ch in "/\\:\0")
                    or Path(filename).suffix != ".safetensors"):
                raise ValueError("Shard filenames must name direct local SafeTensors files.")
            shards.add(source / filename)
        return sorted(shards), (indexes[0], weight_map)
    paths = sorted(source.glob("*.safetensors"))
    if len(paths) != 1:
        raise ValueError("Choose one SafeTensors file or a folder with a sharded index.")
    return paths, None


def _inspect_shard(path: Path) -> dict[str, TensorEntry]:
    size = _regular(path).st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 2 <= length <= min(MAX_HEADER_BYTES, size - 8):
            raise ValueError(f"Invalid SafeTensors header in {path.name}.")
        header = _json(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid SafeTensors metadata in {path.name}.")
    data_start = 8 + length
    result, intervals = {}, []
    for name, meta in header.items():
        if name == "__metadata__":
            if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
                raise ValueError("SafeTensors metadata must contain string values.")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid SafeTensors tensor metadata for {name}.")
        dtype, shape, offsets = (meta.get(field) for field in ("dtype", "shape", "data_offsets"))
        if not isinstance(dtype, str) or dtype not in _STORAGE_DTYPES:
            raise ValueError(f"Unsupported SafeTensors storage dtype {dtype!r} in {name}.")
        if not isinstance(shape, list) or len(shape) > 32 or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Invalid SafeTensors shape or offsets for {name}.")
        shape = tuple(_integer(dim, "Tensor dimension") for dim in shape)
        start, stop = (_integer(offset, "Tensor offset") for offset in offsets)
        if stop - start != math.prod(shape) * np.dtype(_STORAGE_DTYPES[dtype]).itemsize:
            raise ValueError(f"SafeTensors shape and byte count differ for {name}.")
        result[name] = TensorEntry(shape, dtype, path, data_start + start)
        intervals.append((start, stop))
    cursor = 0
    for start, stop in sorted(intervals):
        if start != cursor or stop > size - data_start:
            raise ValueError(f"Overlapping or invalid SafeTensors byte ranges in {path.name}.")
        cursor = stop
    if cursor != size - data_start:
        raise ValueError(f"Unexpected trailing bytes in {path.name}.")
    return result


def _float8_lut(dtype: str) -> np.ndarray:
    code = np.arange(256, dtype=np.uint16)
    if dtype == "F8_E8M0":
        values = np.exp2(np.minimum(code, 254).astype(np.float64) - 127).astype(np.float32)
        values[-1] = np.nan
        return values
    width, bias = (3, 7) if dtype == "F8_E4M3" else (2, 15)
    sign = np.where(code & 128, -1.0, 1.0)
    exponent = ((code & 127) >> width).astype(np.int16)
    fraction = (code & ((1 << width) - 1)) / (1 << width)
    values = np.where(exponent == 0, np.ldexp(fraction, 1 - bias),
                      np.ldexp(1.0 + fraction, exponent - bias)) * sign
    if dtype == "F8_E4M3":
        values[(code & 127) == 127] = np.nan
    else:
        values[(code & 127) == 124] = np.inf * sign[(code & 127) == 124]
        values[(code & 127) > 124] = np.nan
    return values.astype(np.float32)


_FLOAT8_LUTS = {name: _float8_lut(name) for name in ("F8_E4M3", "F8_E5M2", "F8_E8M0")}


class Checkpoint:
    """Inspect and read mapped tensor slices without constructing the model."""

    def __init__(self, source: Path):
        source = Path(source).expanduser().absolute()
        if source.is_symlink():
            raise ValueError("Choose a regular local model path.")
        self.directory = source if source.is_dir() else source.parent
        self._mappings = {}
        self._signatures = {self.directory / "config.json": _signature(self.directory / "config.json")}
        self.config = read_checkpoint_config(source)
        paths, index = _paths(source)
        self.tensors: dict[str, TensorEntry] = {}
        if index:
            self._signatures[index[0]] = _signature(index[0])
        for path in paths:
            self._signatures[path] = _signature(path)
            entries = _inspect_shard(path)
            overlap = self.tensors.keys() & entries.keys()
            if overlap:
                raise ValueError(f"Duplicate tensor across SafeTensors files: {min(overlap)}.")
            self.tensors.update(entries)
        if not self.tensors or (index and index[1] != {key: value.path.name for key, value in self.tensors.items()}):
            raise ValueError("The SafeTensors index must exactly match the checkpoint tensors.")
        self.check_unchanged()

    def check_unchanged(self):
        for path, signature in self._signatures.items():
            if path.is_symlink() or _signature(path) != signature:
                raise ValueError(f"Source checkpoint changed while converting: {path.name}.")

    def _mapping(self, path: Path):
        if path not in self._mappings:
            with path.open("rb") as stream:
                self._mappings[path] = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mappings[path]

    def _array(self, entry: TensorEntry, shape):
        return np.ndarray(shape, dtype=_STORAGE_DTYPES[entry.dtype],
                          buffer=self._mapping(entry.path), offset=entry.offset)

    @staticmethod
    def _decoded(data: np.ndarray, entry: TensorEntry) -> np.ndarray:
        if entry.dtype == "BF16":
            return (data.astype(np.uint32) << 16).view(np.float32)
        if entry.dtype in _FLOAT8_LUTS:
            return _FLOAT8_LUTS[entry.dtype][data]
        return np.array(data, copy=True)

    def read(self, name: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        entry = self.tensors[name]
        stop = entry.count if stop is None else stop
        if not 0 <= start <= stop <= entry.count:
            raise ValueError(f"Read range is outside {name}.")
        return self._decoded(self._array(entry, (entry.count,))[start:stop], entry)

    def read_slice(self, name: str, selection: tuple) -> np.ndarray:
        entry = self.tensors[name]
        return self._decoded(self._array(entry, entry.shape)[selection], entry)

    def take(self, name: str, indices: np.ndarray) -> np.ndarray:
        entry = self.tensors[name]
        return self._decoded(self._array(entry, (entry.count,))[indices], entry)

    def close(self):
        for mapping in self._mappings.values():
            mapping.close()
        self._mappings.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def copy_sidecars(source: Path, destination: Path, config: dict, dtype: str, cancel_check=lambda: None):
    """Copy allowed local assets and write the configuration for dense weights."""
    tokens, _ = _declared_tokenizer_assets(source)
    templates = _named_chat_template_assets(source)
    for path in source.iterdir():
        cancel_check()
        if path.name not in _SIDECARS or path.name in tokens or path.is_symlink():
            continue
        if _regular(path).st_size > MAX_TOKENIZER_ASSET_BYTES:
            raise ValueError(f"Checkpoint asset exceeds the size limit: {path.name}.")
        shutil.copyfile(path, destination / path.name)
    for name, signature in tokens.items():
        cancel_check()
        _hash_declared_tokenizer_asset(source, name, signature, destination / name)
    for name, signature in templates.items():
        cancel_check()
        output = destination / name
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(_read_named_chat_template(source, name, signature))
    dense = {key: value for key, value in config.items() if key not in _QUANTIZATION_CONFIG_FIELDS}
    dense.update(dtype=dtype, torch_dtype=dtype)
    (destination / "config.json").write_text(
        json.dumps(dense, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _partition(tensors, storage):
    groups = []
    current, size = [], 0
    for name, shape in tensors.items():
        count = math.prod(shape)
        length = count * np.dtype(DTYPES[storage[name]]).itemsize
        if current and size + length > _SHARD_BYTES:
            groups.append(current)
            current, size = [], 0
        current.append((name, shape, count, size, size + length))
        size += length
    if current:
        groups.append(current)
    return groups


def write_checkpoint(checkpoint: Checkpoint, destination: Path, dtype: str, tensors: dict, decode,
                     progress=None, cancel_check=None, *, preserve: dict[str, str] | None = None):
    """Write a new dense model in bounded chunks. The destination must be absent."""
    destination = Path(destination)
    if dtype not in OUTPUT_DTYPES:
        raise ValueError("Choose float16 or float32 for the editable model.")
    if not tensors:
        raise ValueError("There are no tensors to convert.")
    if destination.resolve().is_relative_to(checkpoint.directory.resolve()):
        raise ValueError("Choose a destination outside the input checkpoint directory.")
    cancel_check = cancel_check or (lambda: None)
    progress = progress or (lambda *_args: None)
    storage = {name: (preserve or {}).get(name, OUTPUT_DTYPES[dtype]) for name in tensors}
    shards = _partition(tensors, storage)
    total = sum(math.prod(shape) for shape in tensors.values())
    weight_map = {}
    completed = total_size = 0
    destination.mkdir()
    try:
        progress(0, total, "converting")
        for shard_id, group in enumerate(shards, 1):
            cancel_check()
            filename = ("model.safetensors" if len(shards) == 1 else
                        f"model-{shard_id:05d}-of-{len(shards):05d}.safetensors")
            header = {"__metadata__": {"format": "pt"}}
            for name, shape, _, start, stop in group:
                header[name] = {"dtype": storage[name], "shape": shape, "data_offsets": [start, stop]}
                weight_map[name] = filename
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            encoded += b" " * ((-len(encoded)) % 8)
            with (destination / filename).open("xb") as stream:
                stream.write(struct.pack("<Q", len(encoded)))
                stream.write(encoded)
                for name, _, count, start, stop in group:
                    total_size += stop - start
                    for offset in range(0, count, _CHUNK_ELEMENTS):
                        cancel_check()
                        length = min(_CHUNK_ELEMENTS, count - offset)
                        values = np.asarray(decode(name, offset, offset + length))
                        if values.shape != (length,):
                            raise ValueError(f"Converted chunk shape does not match {name}.")
                        with np.errstate(over="ignore", invalid="ignore"):
                            cast = np.asarray(values, dtype=DTYPES[storage[name]])
                        if cast.dtype.kind == "f" and not np.isfinite(cast).all():
                            raise ValueError(f"Non-finite or overflowing values in converted tensor {name}.")
                        stream.write(cast.tobytes())
                        completed += length
                        progress(completed, total, "converting")
        if len(shards) > 1:
            index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            (destination / "model.safetensors.index.json").write_text(
                json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        progress(completed, total, "copying_metadata")
        copy_sidecars(checkpoint.directory, destination, checkpoint.config, dtype, cancel_check)
        checkpoint.check_unchanged()
        cancel_check()
    except BaseException:
        shutil.rmtree(destination)
        raise
