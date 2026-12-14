"""Restore recognized scaled quantized tensors into a new dense checkpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compatibility import TEXT_CAUSAL_TYPES
from .conversion_io import OUTPUT_DTYPES, Checkpoint, read_checkpoint_config, write_checkpoint
from .tensors import DTYPES, _declared_tokenizer_assets, _json

_METHODS = {"fp8", "fbgemm_fp8", "compressed-tensors", "bitsandbytes"}
_FLOATS = {"F16", "BF16", "F32", "F64"}
_FP8_VALUES = {"F8_E4M3", "F8_E5M2"}
_SCALE_DTYPES = _FLOATS | {"F8_E8M0"}
_BITSAND_BYTES_CODEBOOKS = {
    "nf4": np.array([
        -1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
        -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725,
        0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1,
    ], dtype=np.float32),
    "fp4": np.array([0, 0.0625, 8, 12, 4, 6, 2, 3, 0, -0.0625, -8, -12, -4, -6, -2, -3],
                    dtype=np.float32) / np.float32(12),
}
_DENSE_INTEGER_BUFFERS = {"position_ids", "token_type_ids"}
_ACTIVATION_FIELDS = (
    "input_scale", "input_zero_point", "output_scale", "output_zero_point", "activation_scale",
)
_UNSUPPORTED_FIELDS = (
    "weight_g_idx", "weight_global_scale", "weight_packed", "weight_codebook", "weight_shape",
    "weight_compressed", "weight_mask", "sparsity_mask", "q_scale", "k_scale", "v_scale", "prob_scale",
)


def detect_scaled(source: Path) -> str | None:
    """Detect the producer from its local configuration without reading weights."""
    try:
        config = read_checkpoint_config(source)
    except FileNotFoundError:
        return None
    quantization = config.get("quantization_config")
    method = quantization.get("quant_method") if isinstance(quantization, dict) else None
    return method if isinstance(method, str) and method in _METHODS else None


def _positive_number(value) -> bool:
    return type(value) is int and value > 0


def _block(value) -> tuple[int, int]:
    if isinstance(value, str):
        value = value.split("x")
        if len(value) == 2 and all(len(part) <= 9 and part.isascii() and part.isdecimal() for part in value):
            value = list(map(int, value))
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(map(_positive_number, value)):
        raise ValueError("Expected a positive two-dimensional quantization block size.")
    return tuple(value)


def _ceildiv(size: int, block: int) -> int:
    return (size + block - 1) // block


@dataclass(frozen=True)
class ScaledWeight:
    """Shape and declared scale granularity for affine or codebook restoration."""

    name: str
    shape: tuple[int, ...]
    kind: str
    scale: str
    block: tuple[int, int] | None = None
    zero: str | None = None
    codebook: np.ndarray | None = None
    code_block: int | None = None
    nested_scale: str | None = None
    nested_codes: np.ndarray | None = None
    nested_block: int | None = None
    nested_offset: float = 0.0

    def _scale_positions(self, offsets: np.ndarray) -> np.ndarray:
        if self.block is None:
            return np.zeros_like(offsets)
        rows, cols = self.shape[-2:]
        block_rows, block_cols = self.block
        matrix, position = np.divmod(offsets, rows * cols)
        row, col = np.divmod(position, cols)
        scale_rows = _ceildiv(rows, block_rows)
        scale_cols = _ceildiv(cols, block_cols)
        return (matrix * scale_rows + row // block_rows) * scale_cols + col // block_cols

    def _decode_4bit(self, source: Checkpoint, start: int, stop: int, offsets: np.ndarray) -> np.ndarray:
        indices = offsets // self.code_block
        scales = source.take(self.scale, indices)
        if self.nested_scale is not None:
            outer = source.take(self.nested_scale, indices // self.nested_block)
            _check_scales(outer, self.nested_scale, allow_zero=True)
            scales = self.nested_codes[scales] * outer + self.nested_offset
            if not np.isfinite(scales).all():
                raise ValueError(f"Invalid nested bitsandbytes scales for {self.name}.")
        else:
            _check_scales(scales, self.scale, allow_zero=True)
        packed = source.read(self.name, start // 2, (stop + 1) // 2)
        byte = packed[offsets // 2 - start // 2]
        code = np.where(offsets % 2 == 0, byte >> 4, byte & 15)
        return self.codebook[code] * scales

    def decode(self, source: Checkpoint, start: int, stop: int) -> np.ndarray:
        offsets = np.arange(start, stop, dtype=np.int64)
        if self.codebook is not None:
            return self._decode_4bit(source, start, stop, offsets)
        scale_positions = self._scale_positions(offsets)
        scales = source.take(self.scale, scale_positions)
        _check_scales(scales, self.scale, allow_zero=self.kind == "bnb-int8")
        values = source.read(self.name, start, stop).astype(np.float32, copy=False)
        if self.zero is not None:
            values -= source.take(self.zero, scale_positions)
        if self.kind == "bnb-int8":
            scales = scales / np.float32(127)
        return values * scales


def _check_scales(values: np.ndarray, name: str, *, allow_zero: bool):
    if not np.isfinite(values).all() or (values < 0 if allow_zero else values <= 0).any():
        raise ValueError(f"Invalid quantization scale in {name}.")


def _check_type(checkpoint, name, expected):
    if name not in checkpoint.tensors:
        raise ValueError(f"Missing required quantization tensor {name}.")
    entry = checkpoint.tensors[name]
    if entry.dtype not in expected:
        raise ValueError(f"Unsupported quantization metadata dtype {entry.dtype} in {name}.")
    return entry


def _scale_shapes(shape, block):
    if block is None:
        return [(), (1,), (1, 1)]
    rows, cols = shape[-2:]
    scale_rows, scale_cols = _ceildiv(rows, block[0]), _ceildiv(cols, block[1])
    options = [shape[:-2] + (scale_rows, scale_cols)]
    if scale_cols == 1:
        options.append(shape[:-2] + (scale_rows,))
    if not shape[:-2] and scale_rows == scale_cols == 1:
        options.extend(((), (1,)))
    return options


def _weight_layout(checkpoint, name, kind, scale, block, *, zero=None, allow_e8m0=False):
    shape = checkpoint.tensors[name].shape
    if len(shape) < 2 or not all(shape):
        raise ValueError(f"Unsupported scaled weight shape for {name}.")
    scale_entry = _check_type(checkpoint, scale, _SCALE_DTYPES if allow_e8m0 else _FLOATS)
    if scale_entry.shape not in _scale_shapes(shape, block):
        raise ValueError(f"Scale shape of {scale} does not match {name} and its declared quantization blocks.")
    if zero is not None:
        zero_entry = _check_type(checkpoint, zero, {"I8", "U8", "I16", "I32", "I64"} | _FP8_VALUES | _FLOATS)
        if zero_entry.shape != scale_entry.shape:
            raise ValueError(f"Zero-point and scale shapes differ for {name}.")
    return ScaledWeight(name, shape, kind, scale, block, zero)


def _fp8_weight(checkpoint, config, method, name):
    base = name.removesuffix(".weight")
    if method == "fbgemm_fp8":
        shape = checkpoint.tensors[name].shape
        if len(shape) != 2:
            raise ValueError(f"Fused FBGEMM FP8 expert layout cannot be converted: {name}.")
        weight = _weight_layout(checkpoint, name, "fp8-row", base + ".weight_scale", (1, shape[1]))
    else:
        if config.get("scale_fmt") not in (None, "float32", "ue8m0"):
            raise ValueError("Unsupported FP8 scale format.")
        shape = checkpoint.tensors[name].shape
        if len(shape) < 2 or not all(shape):
            raise ValueError(f"Unsupported FP8 weight shape for {name}.")
        scale = base + ".weight_scale_inv"
        scalar_scale = base + ".weight_scale"
        if scalar_scale in checkpoint.tensors and scale not in checkpoint.tensors:
            if config.get("weight_block_size") is not None:
                raise ValueError(f"Expected the block scale weight_scale_inv for {name}.")
            return _weight_layout(checkpoint, name, "fp8-tensor", scalar_scale, None), {scalar_scale}
        scale_entry = _check_type(checkpoint, scale, _SCALE_DTYPES)
        if "weight_block_size" not in config and scale_entry.count == 1:
            value = None
        else:
            value = config.get("weight_block_size", (128, 128))
        block = _block(value) if value is not None else None
        kind = "fp8-tensor" if block is None else "fp8-row" if block == (1, shape[-1]) else "fp8-block"
        weight = _weight_layout(checkpoint, name, kind, scale, block, allow_e8m0=True)
    return weight, {weight.scale}


def _compressed_groups(config: dict) -> list[dict]:
    if config.get("format") not in ("int-quantized", "float-quantized"):
        raise ValueError("Compressed-tensors conversion needs an unpacked int-quantized or float-quantized checkpoint.")
    status = config.get("quantization_status")
    if status not in (None, "compressed"):
        raise ValueError("The compressed-tensors checkpoint is not in compressed weight storage.")
    if config.get("kv_cache_scheme") is not None or config.get("sparsity_config"):
        raise ValueError("Compressed-tensors cache and sparsity formats are unsupported.")
    groups = config.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Compressed-tensors quantization needs explicit config_groups.")
    weights = [group.get("weights") for group in groups.values() if isinstance(group, dict)]
    if not weights or any(not isinstance(weight, dict) for weight in weights):
        raise ValueError("Each supported compressed-tensors group needs a weight quantization declaration.")
    for weight in weights:
        if (weight.get("num_bits") != 8 or weight.get("type") not in ("int", "float")
                or weight.get("dynamic", False) is not False or weight.get("actorder")):
            raise ValueError("Only static unpermuted 8-bit weight groups are supported for compressed-tensors.")
    return weights


def _compressed_block(config, shape):
    if len(shape) < 2:
        raise ValueError("Expected a matrix for compressed-tensors weights.")
    rows, cols = shape[-2:]
    strategy = config.get("strategy", "tensor")
    if strategy == "tensor":
        return None
    if strategy == "channel":
        return 1, cols
    if strategy == "group":
        group = config.get("group_size")
        if not _positive_number(group) or cols % group:
            raise ValueError("Group size must divide the weight's input width.")
        return 1, group
    if strategy == "block":
        return _block(config.get("block_structure"))
    raise ValueError(f"Unsupported compressed-tensors weight strategy {strategy!r}.")


def _compressed_weight(checkpoint, groups, name):
    base = name.removesuffix(".weight")
    entry = checkpoint.tensors[name]
    scale = base + ".weight_scale"
    zero = base + ".weight_zero_point"
    zero = zero if zero in checkpoint.tensors else None
    kind = "fp8" if entry.dtype in _FP8_VALUES else "int8"
    expected_type = "float" if kind == "fp8" else "int"
    possibilities, errors = set(), []
    for group in groups:
        if group.get("type") != expected_type:
            continue
        try:
            if group.get("symmetric", True) is False and zero is None:
                raise ValueError(f"Missing asymmetric zero point for {name}.")
            block = _compressed_block(group, entry.shape)
            weight = _weight_layout(checkpoint, name, kind, scale, block, zero=zero)
            possibilities.add(weight)
        except ValueError as exc:
            errors.append(str(exc))
    if not possibilities:
        raise ValueError(errors[0] if errors else f"{name} does not match an 8-bit weight group.")
    if len(possibilities) != 1:
        raise ValueError(f"Ambiguous compressed-tensors scale layout for {name}.")
    return possibilities.pop(), {scale, zero} - {None}


def _bnb_float_state(checkpoint, name, quant_type, state_name):
    entry = _check_type(checkpoint, state_name, {"U8"})
    if not 0 < entry.count <= 16_384:
        raise ValueError(f"Invalid bitsandbytes metadata size for {name}.")
    metadata = _json(checkpoint.read(state_name).tobytes())
    if (not isinstance(metadata, dict) or metadata.get("quant_type") != quant_type
            or metadata.get("dtype") not in ("float16", "float32", "bfloat16")):
        raise ValueError(f"Unknown bitsandbytes quantization state for {name}.")
    shape, block = metadata.get("shape"), metadata.get("blocksize")
    if (not isinstance(shape, list) or not 1 <= len(shape) <= 8 or not all(map(_positive_number, shape))
            or type(block) is not int or block not in (32, 64, 128, 256, 512, 1024, 2048, 4096)):
        raise ValueError(f"Invalid bitsandbytes weight shape or block size for {name}.")
    packed = _check_type(checkpoint, name, {"U8"})
    if packed.count != _ceildiv(math.prod(shape), 2):
        raise ValueError(f"Packed bytes do not match the declared bitsandbytes weight shape for {name}.")
    return metadata, tuple(shape), block


def _bnb_4bit(checkpoint, name, quant_type, state_name):
    metadata, shape, block = _bnb_float_state(checkpoint, name, quant_type, state_name)
    absmax_name = name + ".absmax"
    map_name = name + ".quant_map"
    bitsandbytes_codes = _BITSAND_BYTES_CODEBOOKS[quant_type]
    _check_type(checkpoint, map_name, {"F32"})
    if checkpoint.tensors[map_name].count != 16 or not np.array_equal(checkpoint.read(map_name), bitsandbytes_codes):
        raise ValueError(f"Unsupported bitsandbytes codebook for {name}.")
    nested_scale = name + ".nested_absmax"
    nested_map = name + ".nested_quant_map"
    nested = nested_scale in checkpoint.tensors or nested_map in checkpoint.tensors
    absmax = _check_type(checkpoint, absmax_name, {"U8"} if nested else _FLOATS)
    if absmax.count != _ceildiv(math.prod(shape), block):
        raise ValueError(f"Scale block count does not match the bitsandbytes weight shape for {name}.")
    common = {"name": name, "shape": shape, "kind": "bnb-" + quant_type, "scale": absmax_name,
              "codebook": bitsandbytes_codes, "code_block": block}
    consumed = {state_name, absmax_name, map_name}
    if not nested:
        if any(key.startswith("nested_") for key in metadata):
            raise ValueError(f"Missing nested scales or codebook for {name}.")
        return ScaledWeight(**common), consumed
    outer = _check_type(checkpoint, nested_scale, {"F32"})
    nested_map_entry = _check_type(checkpoint, nested_map, {"F32"})
    nested_block, offset = metadata.get("nested_blocksize"), metadata.get("nested_offset")
    if (metadata.get("nested_dtype") != "float32" or not _positive_number(nested_block)
            or type(offset) not in (float, int) or not math.isfinite(offset)
            or outer.count != _ceildiv(absmax.count, nested_block) or nested_map_entry.count != 256):
        raise ValueError(f"Unsupported nested bitsandbytes scale metadata for {name}.")
    nested_codes = checkpoint.read(nested_map)
    if not np.isfinite(nested_codes).all():
        raise ValueError(f"Invalid nested bitsandbytes codebook for {name}.")
    return ScaledWeight(
        **common, nested_scale=nested_scale, nested_codes=nested_codes,
        nested_block=nested_block, nested_offset=offset,
    ), consumed | {nested_scale, nested_map}


def _bnb_weight(checkpoint, config, name):
    entry = checkpoint.tensors[name]
    if entry.dtype == "I8":
        scale = name.removesuffix(".weight") + ".SCB"
        weight_format = name.removesuffix(".weight") + ".weight_format"
        consumed = {scale}
        if weight_format in checkpoint.tensors:
            meta = _check_type(checkpoint, weight_format, {"I8", "I16", "I32", "I64", "U8"})
            if meta.count != 1 or checkpoint.read(weight_format)[0] != 0:
                raise ValueError(f"Unsupported non-row bitsandbytes INT8 storage for {name}.")
            consumed.add(weight_format)
        if len(entry.shape) != 2:
            raise ValueError(f"Unsupported bitsandbytes INT8 weight shape for {name}.")
        return _weight_layout(checkpoint, name, "bnb-int8", scale, (1, entry.shape[1])), consumed
    states = [(kind, name + ".quant_state.bitsandbytes__" + kind) for kind in _BITSAND_BYTES_CODEBOOKS]
    found = [(kind, key) for kind, key in states if key in checkpoint.tensors]
    if len(found) != 1:
        raise ValueError(f"{name} needs one serialized bitsandbytes NF4 or FP4 quantization state.")
    kind, key = found[0]
    if config.get("bnb_4bit_quant_type") not in (None, kind):
        raise ValueError(f"Configured and stored bitsandbytes quantization types differ for {name}.")
    return _bnb_4bit(checkpoint, name, kind, key)


def _plan(checkpoint):
    config = checkpoint.config.get("quantization_config")
    method = config.get("quant_method") if isinstance(config, dict) else None
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError("The checkpoint does not declare a supported scaled quantization format.")
    groups = _compressed_groups(config) if method == "compressed-tensors" else []
    converted, consumed = {}, set()
    for name, entry in checkpoint.tensors.items():
        if not name.endswith(".weight") or entry.dtype in _FLOATS:
            continue
        if method in ("fp8", "fbgemm_fp8") and entry.dtype in _FP8_VALUES:
            weight, used = _fp8_weight(checkpoint, config, method, name)
        elif method == "compressed-tensors" and entry.dtype in _FP8_VALUES | {"I8", "U8"}:
            weight, used = _compressed_weight(checkpoint, groups, name)
        elif method == "bitsandbytes" and entry.dtype in {"U8", "I8"}:
            weight, used = _bnb_weight(checkpoint, config, name)
        else:
            raise ValueError(f"Unsupported {method} weight storage {entry.dtype} in {name}.")
        converted[name] = weight
        consumed.update(used)
        module = name.removesuffix(".weight")
        consumed.update(module + "." + field for field in _ACTIVATION_FIELDS)
    if not converted:
        raise ValueError(f"No convertible {method} weights were found.")

    tensors, preserve = {}, {}
    for name, entry in checkpoint.tensors.items():
        if name in converted:
            tensors[name] = converted[name].shape
            continue
        if name in consumed:
            continue
        field = name.rsplit(".", 1)[-1]
        if (field in _UNSUPPORTED_FIELDS or field in _ACTIVATION_FIELDS
                or field in ("weight_scale", "weight_scale_inv", "weight_zero_point", "SCB", "weight_format")
                or ".weight.quant_state." in name
                or name.endswith((".weight.absmax", ".weight.quant_map", ".weight.nested_absmax",
                                  ".weight.nested_quant_map"))):
            raise ValueError(f"Unsupported or unmatched quantization tensor {name}.")
        if entry.dtype not in _FLOATS:
            if field not in _DENSE_INTEGER_BUFFERS or entry.dtype not in DTYPES:
                raise ValueError(f"Unrecognized non-floating checkpoint tensor {name} ({entry.dtype}).")
            preserve[name] = entry.dtype
        tensors[name] = entry.shape
    return method, converted, tensors, preserve


def plan_scaled(source: Path, dtype: str) -> dict:
    """Inspect quantization metadata and report the disk space and expected output."""
    if dtype not in OUTPUT_DTYPES:
        raise ValueError("Choose float16 or float32 for the editable checkpoint.")
    with Checkpoint(source) as checkpoint:
        method, converted, tensors, preserve = _plan(checkpoint)
        output = sum(math.prod(shape) * np.dtype(DTYPES[preserve.get(name, OUTPUT_DTYPES[dtype])]).itemsize
                     for name, shape in tensors.items())
        declared, token_settings = _declared_tokenizer_assets(checkpoint.directory)
        assets = [*declared, *(path.name for path in checkpoint.directory.iterdir() if path.is_file())]
        tokenizer = ("tokenizer_file" in token_settings or "vocab_file" in token_settings
                     or any(name in ("tokenizer.json", "vocab.json", "vocab.txt", "tokenizer.model",
                                     "spiece.model", "sentencepiece.bpe.model", "tokenizer.tiktoken")
                            for name in assets))
        cfg = checkpoint.config
        family = cfg.get("model_type")
        runnable = (isinstance(family, str) and family in TEXT_CAUSAL_TYPES and tokenizer
                    and not cfg.get("is_encoder_decoder") and cfg.get("vision_config") is None
                    and cfg.get("audio_config") is None)
        variants = sorted({weight.kind for weight in converted.values()})
        warnings = [
            "The output restores floating-point weights encoded by this checkpoint. Quantized inference "
            "may give different results because the original runtime can quantize activations.",
            "The original weights from before quantization are unavailable from this checkpoint.",
        ]
        if not runnable:
            warnings.append("The output can be edited. Local inference needs a supported architecture and a tokenizer.")
        return {
            "format": method, "variant": ", ".join(variants), "convertible": True, "runnable": runnable,
            "output_bytes": output, "tensor_count": len(tensors), "restored_tensors": len(converted),
            "parameters": sum(math.prod(shape) for shape in tensors.values()),
            "dependencies": [], "warnings": warnings,
            "files": sorted({entry.path.name for entry in checkpoint.tensors.values()}),
        }


def convert_scaled(source: Path, destination: Path, dtype: str, progress=None, cancel_check=None):
    """Stream decoded weights into new SafeTensors files without loading code or pickle."""
    if cancel_check:
        cancel_check()
    with Checkpoint(source) as checkpoint:
        _, converted, tensors, preserve = _plan(checkpoint)

        def decode(name, start, stop):
            if name in converted:
                return converted[name].decode(checkpoint, start, stop)
            return checkpoint.read(name, start, stop)

        return write_checkpoint(checkpoint, destination, dtype, tensors, decode, progress,
                                cancel_check, preserve=preserve)
