"""Restore documented group-quantized layouts to a separate floating checkpoint."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conversion_io import Checkpoint, _read_json, read_checkpoint_config, write_checkpoint
from .tensors import _signature

_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_PACKED_DTYPES = {"I32", "U32"}
_FORMATS = {"awq", "gptq", "mlx"}
_MLX_CAUSAL_FAMILIES = {"llama", "mistral", "qwen2", "qwen3"}
# For each logical output column in one AutoAWQ word, index of its nibble.
_AWQ_NIBBLES = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.uint32)
_QUANT_SIDECARS = ("quantize_config.json", "quant_config.json")
_MAX_METADATA = 4 * 1024 * 1024


def _json(path):
    try:
        data = _read_json(path, _MAX_METADATA)
    except (ValueError, OSError) as exc:
        raise ValueError(f"Could not parse quantization metadata {path.name}.") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Quantization metadata {path.name} must contain a JSON object.")
    return data


def _method(settings, source_name):
    if not isinstance(settings, dict):
        return None
    label = settings.get("quant_method", settings.get("method"))
    if isinstance(label, str):
        return label.lower()
    if source_name == "quantization":
        return "mlx"
    if source_name == "quantize_config.json" and "bits" in settings and "desc_act" in settings:
        return "gptq"
    if source_name == "quant_config.json" and "w_bit" in settings and "q_group_size" in settings:
        return "awq"
    return None


def _metadata(source, config):
    declarations = [
        (key, config[key]) for key in ("quantization", "quantization_config") if key in config
    ]
    declarations.extend((name, _json(source / name)) for name in _QUANT_SIDECARS if (source / name).is_file())
    return [(name, settings, _method(settings, name)) for name, settings in declarations]


def detect_packed(source: Path) -> str | None:
    """Identify candidate metadata without opening any model tensors."""
    source = Path(source)
    if not source.is_dir() or not (source / "config.json").is_file():
        return None
    config = read_checkpoint_config(source)
    return next((method for _, _, method in _metadata(source, config) if method in _FORMATS), None)


def _value(settings, aliases, default=None, *, lower=False):
    values = [settings[key] for key in aliases if key in settings]
    if lower:
        values = [value.lower() if isinstance(value, str) else value for value in values]
    if not values:
        return default
    if any(type(value) is not type(values[0]) or value != values[0] for value in values):
        raise ValueError(f"Conflicting values for {' / '.join(aliases)}.")
    return values[0]


def _settings(source, config):
    declarations = _metadata(source, config)
    known = {method for _, _, method in declarations if method in _FORMATS}
    if not known:
        raise ValueError("Checkpoint does not declare AWQ, GPTQ or MLX quantization.")
    if len(known) != 1:
        raise ValueError("Checkpoint declares conflicting quantization methods.")
    method, = known
    result = {}
    for name, settings, label in declarations:
        if label not in (method, None) or not isinstance(settings, dict):
            raise ValueError(f"Unsupported or conflicting quantization declaration in {name}.")
        for key, value in settings.items():
            if key in result and (type(value) is not type(result[key]) or value != result[key]):
                if key not in {"version", "quant_method", "method", "mode", "format", "checkpoint_format",
                               "backend", "packing_method", "pack_dtype"} or not (
                    isinstance(value, str) and isinstance(result[key], str)
                    and value.lower() == result[key].lower()
                ):
                    raise ValueError(f"Conflicting quantization setting {key}.")
            result[key] = value
    return method, result


def _grid(settings, default_bits=None, default_group=None):
    bits = _value(settings, ("bits", "w_bit"), default_bits)
    group = _value(settings, ("group_size", "q_group_size"), default_group)
    if type(bits) is not int or type(group) is not int or (group <= 0 and group != -1):
        raise ValueError("Expected integer bits and a positive group size or -1.")
    return bits, group


@dataclass(frozen=True)
class _Layer:
    prefix: str
    format: str
    bits: int
    group: int
    outputs: int
    inputs: int
    zero_offset: int = 0
    explicit_groups: bool = False

    @property
    def shape(self):
        return self.outputs, self.inputs


def _entry(checkpoint, name, *, dtypes, dimensions):
    value = checkpoint.tensors.get(name)
    if value is None:
        raise ValueError(f"Missing required packed tensor {name}.")
    if value.dtype not in dtypes or len(value.shape) != dimensions or any(size <= 0 for size in value.shape):
        raise ValueError(f"Unexpected packed tensor dtype or shape for {name}.")
    return value.shape


def _bias(checkpoint, prefix, outputs):
    name = f"{prefix}.bias"
    if name in checkpoint.tensors and _entry(checkpoint, name, dtypes=_FLOAT_DTYPES, dimensions=1) != (outputs,):
        raise ValueError(f"Bias width does not match {prefix}.weight.")


def _awq_layers(checkpoint, prefixes, settings):
    bits, group = _grid(settings)
    version = _value(settings, ("version", "checkpoint_format", "format"), lower=True)
    backend = _value(settings, ("backend", "packing_method"), "autoawq", lower=True)
    if bits != 4 or version != "gemm" or backend != "autoawq" or settings.get("zero_point") is not True:
        raise ValueError("AWQ requires the AutoAWQ GEMM 4-bit layout with explicit packed zero points.")
    if settings.get("dynamic"):
        raise ValueError("Mixed per-layer AWQ format overrides are unsupported.")
    layers = []
    for prefix in prefixes:
        inputs, outwords = _entry(checkpoint, f"{prefix}.qweight", dtypes=_PACKED_DTYPES, dimensions=2)
        scales = _entry(checkpoint, f"{prefix}.scales", dtypes=_FLOAT_DTYPES, dimensions=2)
        zeros = _entry(checkpoint, f"{prefix}.qzeros", dtypes=_PACKED_DTYPES, dimensions=2)
        size = inputs if group == -1 else group
        outputs = outwords * 8
        if inputs % size or scales != (inputs // size, outputs) or zeros != (inputs // size, outwords):
            raise ValueError(f"AWQ packed groups or columns disagree for {prefix}.")
        _bias(checkpoint, prefix, outputs)
        layers.append(_Layer(prefix, "awq", bits, size, outputs, inputs))
    return "autoawq-gemm", layers


def _gptq_layers(checkpoint, prefixes, settings):
    bits, group = _grid(settings)
    variant = _value(settings, ("checkpoint_format", "format"), "gptq", lower=True)
    pack_dtype = _value(settings, ("pack_dtype",), "int32", lower=True)
    if (bits not in (2, 3, 4, 8) or variant not in ("gptq", "gptq_v2") or settings.get("is_marlin_format")
            or pack_dtype not in (None, "int32", "torch.int32") or settings.get("dynamic")
            or settings.get("activation") or settings.get("quantize_activations")):
        raise ValueError("GPTQ requires the continuous INT32 GPTQ or GPTQ v2 weight-only layout at 2, 3, 4 or 8 bits.")
    layers = []
    for prefix in prefixes:
        inwords, outputs = _entry(checkpoint, f"{prefix}.qweight", dtypes=_PACKED_DTYPES, dimensions=2)
        scales = _entry(checkpoint, f"{prefix}.scales", dtypes=_FLOAT_DTYPES, dimensions=2)
        zeros = _entry(checkpoint, f"{prefix}.qzeros", dtypes=_PACKED_DTYPES, dimensions=2)
        if (inwords * 32) % bits or (outputs * bits) % 32:
            raise ValueError(f"GPTQ dimensions do not match continuous {bits}-bit packing for {prefix}.")
        inputs = inwords * 32 // bits
        size = inputs if group == -1 else group
        groups = (inputs + size - 1) // size
        if scales != (groups, outputs) or zeros != (groups, outputs * bits // 32):
            raise ValueError(f"GPTQ scale groups or zero-point columns disagree for {prefix}.")
        group_name = f"{prefix}.g_idx"
        explicit = group_name in checkpoint.tensors
        if explicit:
            shape = _entry(checkpoint, group_name, dtypes={"I32", "I64"}, dimensions=1)
            if shape != (inputs,):
                raise ValueError(f"GPTQ group index length disagrees for {prefix}.")
            # Scan explicit groups once at planning time. Invalid indices never
            # create a partially interpreted dense tensor.
            for start in range(0, inputs, 262_144):
                indices = checkpoint.read(group_name, start, min(inputs, start + 262_144))
                if np.any(indices < 0) or np.any(indices >= groups):
                    raise ValueError(f"GPTQ group indices are outside the declared range for {prefix}.")
        elif settings.get("desc_act") is not False:
            raise ValueError(f"GPTQ needs explicit group indices when desc_act is enabled or unspecified for {prefix}.")
        _bias(checkpoint, prefix, outputs)
        layers.append(_Layer(prefix, "gptq", bits, size, outputs, inputs, int(variant == "gptq"), explicit))
    return variant, layers


def _mlx_layers(checkpoint, prefixes, settings):
    if checkpoint.config.get("model_type") not in _MLX_CAUSAL_FAMILIES:
        raise ValueError("MLX affine import requires HF-compatible Llama, Mistral, Qwen2 or Qwen3 tensor names.")
    if settings.get("quantize_activations") or checkpoint.config.get("quantize_activations"):
        raise ValueError("MLX activation quantization is unsupported.")
    bits, group = _grid(settings)
    mode = _value(settings, ("mode",), "affine", lower=True)
    if mode != "affine":
        raise ValueError("MLX import supports affine weight quantization.")
    layers = []
    for prefix in prefixes:
        override = settings.get(prefix, {})
        if override is True:
            override = {}
        if not isinstance(override, dict) or _value(override, ("mode",), mode, lower=True) != "affine":
            raise ValueError(f"Unsupported MLX quantization override for {prefix}.")
        layer_bits, size = _grid(override, bits, group)
        if layer_bits not in (1, 2, 3, 4, 5, 6, 8) or size not in (32, 64, 128):
            raise ValueError(f"Unsupported MLX affine bit width or group size for {prefix}.")
        outputs, inwords = _entry(checkpoint, f"{prefix}.weight", dtypes={"U32"}, dimensions=2)
        scales = _entry(checkpoint, f"{prefix}.scales", dtypes=_FLOAT_DTYPES, dimensions=2)
        biases = _entry(checkpoint, f"{prefix}.biases", dtypes=_FLOAT_DTYPES, dimensions=2)
        if (inwords * 32) % layer_bits:
            raise ValueError(f"MLX word width disagrees with the declared bit width for {prefix}.")
        inputs = inwords * 32 // layer_bits
        if inputs % size or scales != (outputs, inputs // size) or biases != scales:
            raise ValueError(f"MLX scale and bias groups disagree for {prefix}.")
        _bias(checkpoint, prefix, outputs)
        layers.append(_Layer(prefix, "mlx", layer_bits, size, outputs, inputs))
    return "mlx-affine", layers


def _source_layout(checkpoint, method, settings):
    names = checkpoint.tensors
    if method == "mlx":
        prefixes = sorted(name.removesuffix(".weight") for name, entry in names.items()
                          if name.endswith(".weight") and entry.dtype == "U32")
        suffixes = (".weight", ".scales", ".biases")
        variant, layers = _mlx_layers(checkpoint, prefixes, settings)
    else:
        prefixes = sorted(name.removesuffix(".qweight") for name in names if name.endswith(".qweight"))
        suffixes = (".qweight", ".qzeros", ".scales", ".g_idx") if method == "gptq" else (
            ".qweight", ".qzeros", ".scales"
        )
        parse = _gptq_layers if method == "gptq" else _awq_layers
        variant, layers = parse(checkpoint, prefixes, settings)
    if not layers:
        raise ValueError("No packed weight tensors match the declared quantization layout.")
    consumed = {prefix + suffix for prefix in prefixes for suffix in suffixes}
    floating = {}
    preserve = {}
    for name, entry in names.items():
        if name in consumed:
            continue
        if name.endswith((".qweight", ".qzeros", ".scales", ".biases", ".g_idx")):
            raise ValueError(f"Unexpected unpaired packed tensor {name}.")
        if entry.dtype in _FLOAT_DTYPES:
            floating[name] = entry.shape
        elif name.endswith(".position_ids") and entry.dtype in {"I32", "I64"}:
            floating[name] = entry.shape
            preserve[name] = entry.dtype
        else:
            raise ValueError(f"Unknown packed payload or non-floating native tensor {name}.")
    targets = {f"{layer.prefix}.weight": layer for layer in layers}
    duplicates = sorted(floating.keys() & targets.keys())
    if duplicates:
        raise ValueError(f"Packed and floating representations both define {duplicates[0]}.")
    floating.update((name, layer.shape) for name, layer in targets.items())
    return variant, targets, dict(sorted(floating.items())), preserve


def _plan(checkpoint, dtype):
    if dtype not in {"float16", "float32"}:
        raise ValueError("Choose float16 or float32 for the restored checkpoint.")
    method, settings = _settings(checkpoint.directory, checkpoint.config)
    if not isinstance(checkpoint.config.get("model_type"), str):
        raise ValueError("Packed conversion requires an HF config with a model_type.")
    if checkpoint.config.get("compression_config"):
        raise ValueError("Packed conversion does not combine separate compression layouts.")
    variant, layers, tensors, preserve = _source_layout(checkpoint, method, settings)
    width = 2 if dtype == "float16" else 4
    total = sum(math.prod(shape) * ({"I32": 4, "I64": 8}[preserve[name]] if name in preserve else width)
                for name, shape in tensors.items())
    result = {
        "format": method, "source_format": variant, "dtype": dtype, "runnable": True,
        "dependencies": [], "output_bytes": total, "tensor_count": len(tensors), "restored_tensors": len(layers),
        "files": sorted({entry.path.name for entry in checkpoint.tensors.values()}),
        "warnings": [
            "This restores the values encoded by the packed checkpoint. Original pre-quantization precision is lost.",
            "The floating checkpoint uses native execution. Fused quantized kernels can round differently.",
        ],
    }
    return layers, tensors, preserve, result


def _sidecar_signatures(source):
    paths = [source / name for name in _QUANT_SIDECARS]
    return {path: _signature(path) for path in paths if path.is_file()}


def plan_packed(source: Path, dtype: str) -> dict:
    """Validate metadata and tensor layouts and estimate dense payload size."""
    with Checkpoint(Path(source)) as checkpoint:
        return _plan(checkpoint, dtype)[-1]


def _word_span(columns, bits):
    return slice(columns.start * bits // 32, (columns.stop * bits + 31) // 32)


def _unpack(words, columns, bits, first_word):
    # For non-divisors of 32, fields can continue in the next word.
    indices = np.arange(columns.start, columns.stop, dtype=np.int64) * bits
    word, shift = np.divmod(indices, 32)
    word -= first_word
    values = np.right_shift(words[..., word], shift.astype(np.uint32))
    spill = shift + bits > 32
    if spill.any():
        values[..., spill] |= np.left_shift(words[..., word[spill] + 1], (32 - shift[spill]).astype(np.uint32))
    return values & ((1 << bits) - 1)


def _unpack_awq(words, rows, first_word):
    indices = np.arange(rows.start, rows.stop, dtype=np.int64)
    word, slot = np.divmod(indices, 8)
    return (words[..., word - first_word] >> (_AWQ_NIBBLES[slot] * 4)) & np.uint32(15)


def _awq_tile(checkpoint, layer, rows, cols):
    prefix = layer.prefix
    words = _word_span(rows, 4)
    groups = np.arange(cols.start, cols.stop, dtype=np.int64) // layer.group
    group_span = slice(int(groups[0]), int(groups[-1]) + 1)
    groups -= group_span.start
    packed = checkpoint.read_slice(f"{prefix}.qweight", (cols, words)).astype(np.uint32, copy=False)
    packed_zeros = checkpoint.read_slice(f"{prefix}.qzeros", (group_span, words)).astype(np.uint32, copy=False)
    scales = checkpoint.read_slice(f"{prefix}.scales", (group_span, rows)).astype(np.float64, copy=False)
    weight = _unpack_awq(packed, rows, words.start).astype(np.float64)
    zeros = _unpack_awq(packed_zeros, rows, words.start)
    return ((weight - zeros[groups]) * scales[groups]).T


def _gptq_tile(checkpoint, layer, rows, cols):
    prefix = layer.prefix
    words = _word_span(cols, layer.bits)
    zero_words = _word_span(rows, layer.bits)
    if layer.explicit_groups:
        groups = checkpoint.read(f"{prefix}.g_idx", cols.start, cols.stop)
    else:
        groups = np.arange(cols.start, cols.stop, dtype=np.int64) // layer.group
    group_rows, group_map = np.unique(groups, return_inverse=True)
    packed = checkpoint.read_slice(f"{prefix}.qweight", (words, rows)).T.astype(np.uint32, copy=False)
    packed_zeros = checkpoint.read_slice(f"{prefix}.qzeros", (group_rows, zero_words)).astype(np.uint32, copy=False)
    scales = checkpoint.read_slice(f"{prefix}.scales", (group_rows, rows)).T.astype(np.float64, copy=False)
    weight = _unpack(packed, cols, layer.bits, words.start).astype(np.float64)
    zeros = _unpack(packed_zeros, rows, layer.bits, zero_words.start).T + layer.zero_offset
    return (weight - zeros[:, group_map]) * scales[:, group_map]


def _mlx_tile(checkpoint, layer, rows, cols):
    prefix = layer.prefix
    words = _word_span(cols, layer.bits)
    group = np.arange(cols.start, cols.stop, dtype=np.int64) // layer.group
    span = slice(int(group[0]), int(group[-1]) + 1)
    group -= span.start
    packed = checkpoint.read_slice(f"{prefix}.weight", (rows, words))
    scales = checkpoint.read_slice(f"{prefix}.scales", (rows, span)).astype(np.float64, copy=False)
    biases = checkpoint.read_slice(f"{prefix}.biases", (rows, span)).astype(np.float64, copy=False)
    return _unpack(packed, cols, layer.bits, words.start) * scales[:, group] + biases[:, group]


def _ranges(start, stop, width):
    first, col = divmod(start, width)
    last, rem = divmod(stop, width)
    if first == last:
        yield slice(first, first + 1), slice(col, rem)
        return
    if col:
        yield slice(first, first + 1), slice(col, width)
        first += 1
    if first < last:
        yield slice(first, last), slice(0, width)
    if rem:
        yield slice(last, last + 1), slice(0, rem)


def _decode(checkpoint, layer, start, stop):
    tile = {"awq": _awq_tile, "gptq": _gptq_tile, "mlx": _mlx_tile}[layer.format]
    parts = [tile(checkpoint, layer, rows, cols).ravel()
             for rows, cols in _ranges(start, stop, layer.inputs)]
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def convert_packed(source: Path, destination: Path, dtype: str, progress=None, cancel_check=None):
    """Write an independent native SafeTensors checkpoint with no quantized execution code."""
    if cancel_check:
        cancel_check()
    with Checkpoint(Path(source)) as checkpoint:
        metadata = _sidecar_signatures(checkpoint.directory)
        layers, tensors, preserve, result = _plan(checkpoint, dtype)

        def decode(name, start, stop):
            if name in layers:
                return _decode(checkpoint, layers[name], start, stop)
            return checkpoint.read(name, start, stop)

        def check():
            if cancel_check:
                cancel_check()
            if _sidecar_signatures(checkpoint.directory) != metadata:
                raise ValueError("Quantization metadata changed while converting.")

        write_checkpoint(checkpoint, Path(destination), dtype, tensors, decode, progress, check, preserve=preserve)
        return result
