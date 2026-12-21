"""Convert local GGUF files into editable dense SafeTensors."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import stat
import struct
import tempfile

import numpy as np


_DTYPES = {"float16": ("F16", np.dtype("<f2")), "float32": ("F32", np.dtype("<f4"))}
_INTEGER = {
    "I8": np.dtype("i1"), "I16": np.dtype("<i2"), "I32": np.dtype("<i4"), "I64": np.dtype("<i8"),
}
_FLOAT = {"F16", "F32", "F64"}
_NATIVE = {"llama", "qwen2", "qwen3"}
_SHARD_BYTES = 2 * 1024**3
_CHUNK_VALUES = 256 * 1024
_HEADER_LIMIT = 64 * 1024**2
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclass
class _Tensor:
    source: object
    shape: tuple
    name: str
    type_name: str
    dtype: np.dtype
    rows: np.ndarray | None = None

    @property
    def count(self):
        return int(self.source.n_elements)

    @property
    def size(self):
        return self.count * self.dtype.itemsize


def _library():
    try:
        import gguf
        from gguf.quants import _type_traits
    except ImportError as exc:
        raise ValueError("Install neural-weight-lab[quant] to read and decode GGUF files.") from exc
    return gguf, _type_traits


def _signature(path):
    info = path.lstat()
    if path.suffix.lower() != ".gguf" or not stat.S_ISREG(info.st_mode):
        raise ValueError("Choose a regular .gguf file.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _validate_header(path, size):
    # Bound the metadata the upstream reader will construct before opening its
    # memory map. Model data itself may be much larger.
    limit = min(_HEADER_LIMIT, size)
    with path.open("rb") as stream:
        def read(fmt):
            length = struct.calcsize(fmt)
            if stream.tell() + length > limit:
                raise ValueError("GGUF metadata is truncated or too large.")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("GGUF metadata ended unexpectedly.")
            return struct.unpack(fmt, data)

        def skip(length):
            target = stream.tell() + length
            if target > limit:
                raise ValueError("GGUF metadata is truncated or too large.")
            stream.seek(target)

        def string(max_bytes):
            length, = read("<Q")
            if length > max_bytes:
                raise ValueError("GGUF metadata contains an oversized string.")
            skip(length)

        def scalar(tag):
            if tag == 8:
                string(16 * 1024**2)
            elif tag in _SCALAR_SIZE:
                skip(_SCALAR_SIZE[tag])
            else:
                raise ValueError("Unsupported GGUF metadata type.")

        magic, version, tensors, fields = read("<4sIQQ")
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError("Choose a little-endian GGUF version 2 or 3 file.")
        if not 0 < tensors <= 200_000 or fields > 50_000:
            raise ValueError("GGUF tensor or metadata count is outside the import limits.")
        metadata_values = 0
        for _ in range(fields):
            string(1024)
            tag, = read("<I")
            if tag != 9:
                scalar(tag)
                continue
            tag, length = read("<IQ")
            metadata_values += length
            if metadata_values > 2_000_000:
                raise ValueError("GGUF metadata contains too many array entries.")
            if tag == 8:
                for _ in range(length):
                    string(16 * 1024**2)
            elif tag in _SCALAR_SIZE:
                skip(length * _SCALAR_SIZE[tag])
            else:
                raise ValueError("Unsupported GGUF metadata array type.")
        for _ in range(tensors):
            string(2048)
            dimensions, = read("<I")
            if not 1 <= dimensions <= 4:
                raise ValueError("GGUF tensors must have between one and four dimensions.")
            shape = read("<" + "Q" * dimensions)
            if min(shape) < 1 or math.prod(shape) > size * 256:
                raise ValueError("GGUF tensor shape is outside the file's capacity.")
            skip(12)
        if stream.tell() >= size:
            raise ValueError("GGUF tensor data is missing.")


def _value(reader, key, default=None):
    field = reader.get_field(key)
    return default if field is None else field.contents()


def _open_source(source, dtype):
    gguf, quant_types = _library()
    if dtype not in _DTYPES:
        raise ValueError("Choose float16 or float32 output.")
    signature = _signature(source)
    _validate_header(source, signature[2])
    try:
        reader = gguf.GGUFReader(source, mode="r")
    except (KeyError, ValueError, OverflowError, IndexError, RecursionError) as exc:
        raise ValueError("Invalid or unsupported GGUF tensor layout.") from exc
    if _signature(source) != signature:
        raise ValueError("The GGUF source changed while opening it.")
    if _value(reader, "split.count", 1) != 1 or _value(reader, "split.no", 0) != 0:
        raise ValueError("Merge the GGUF shards locally before importing the resulting single GGUF file.")
    architecture = _value(reader, "general.architecture")
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError("GGUF is missing its architecture metadata.")
    return reader, architecture, signature, quant_types


def _extract_tensors(reader, signature, quant_types, dtype):
    tensors = []
    occupied = []
    for source in reader.tensors:
        shape = tuple(int(n) for n in reversed(source.shape))
        compressed = source.tensor_type.name
        if not source.name or source.name == "__metadata__":
            raise ValueError("GGUF tensor name conflicts with the SafeTensors format.")
        start = source.data_offset
        stop = start + source.n_bytes
        if (start < reader.data_offset or stop > signature[2]
                or (start - reader.data_offset) % reader.alignment or source.n_bytes != source.data.nbytes
                or source.n_elements != math.prod(shape)):
            raise ValueError(f"GGUF tensor {source.name!r} has an invalid data range.")
        occupied.append((start, stop))
        if compressed in _INTEGER:
            type_name, storage = compressed, _INTEGER[compressed]
        elif compressed in _FLOAT or source.tensor_type in quant_types:
            type_name, storage = _DTYPES[dtype]
        else:
            raise ValueError(f"GGUF tensor {source.name!r} uses unsupported encoding {compressed}.")
        tensors.append(_Tensor(source, shape, source.name, type_name, storage))
    occupied.sort()
    if any(before[1] > after[0] for before, after in zip(occupied, occupied[1:])):
        raise ValueError("GGUF tensor payloads overlap.")
    return tensors


def _snapshot_metadata(reader, architecture, names):
    from transformers.integrations import GGUF_CONFIG_MAPPING
    from transformers.integrations.gguf import GGUF_TOKENIZER_MAPPING

    config = {}
    for prefix in (architecture, "tokenizer"):
        for key, name in GGUF_CONFIG_MAPPING[prefix].items():
            value = _value(reader, f"{prefix}.{key}")
            if name and value is not None:
                config[name] = value

    if _value(reader, f"{architecture}.rope.scaling.type", "none") not in ("none", ""):
        raise ValueError("This decoder uses a RoPE scaling variant outside native import coverage.")
    if _value(reader, f"{architecture}.attention.sliding_window", 0):
        raise ValueError("This decoder declares a sliding attention window outside native import coverage.")
    if architecture == "llama" and "mistral" in str(_value(reader, "general.name", "")).casefold():
        raise ValueError("This GGUF uses the Llama layout for a Mistral decoder.")

    tokenizer = {}
    for key, name in GGUF_TOKENIZER_MAPPING["tokenizer"].items():
        value = _value(reader, f"tokenizer.{key}")
        if value is not None:
            tokenizer[name] = value
    tokens = tokenizer.get("tokens")
    if (not isinstance(tokens, list) or not tokens
            or not all(isinstance(token, str) and len(token) <= 1024 for token in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError("A complete, unique embedded token vocabulary is required for native import.")
    if architecture == "llama" and not tokenizer.get("merges"):
        if tokenizer.get("tokenizer_type") != "llama":
            raise ValueError("This tokenizer is missing its embedded merge rules.")
        tokenizer["merges"] = _sentencepiece_merges(tokens, tokenizer.get("scores"))
    elif not isinstance(tokenizer.get("merges"), list):
        raise ValueError("This tokenizer is missing its embedded merge rules.")

    config.setdefault("vocab_size", names["token_embd.weight"].shape[0])
    required = ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                "num_attention_heads", "max_position_embeddings")
    if any(type(config.get(k)) is not int or not 0 < config[k] < 2**31 for k in required):
        raise ValueError("Native model dimensions are missing or invalid.")
    if config["num_hidden_layers"] > min(1024, len(names)) or config["vocab_size"] < len(tokens):
        raise ValueError("Model dimensions do not match the included weights or vocabulary.")
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    if type(kv_heads) is not int or not 0 < kv_heads <= heads or heads % kv_heads:
        raise ValueError("Model attention head counts disagree.")
    if architecture == "qwen3":
        key_length = _value(reader, "qwen3.attention.key_length")
        if key_length is not None:
            config["head_dim"] = key_length
    config["tie_word_embeddings"] = "output.weight" not in names
    if architecture == "llama":
        config["attention_bias"] = any(".attn_" in name and name.endswith(".bias") for name in names)
        config["mlp_bias"] = any(".ffn_" in name and name.endswith(".bias") for name in names)
    return config, tokenizer


def _sentencepiece_merges(tokens, scores):
    # Match the upstream tokenizer converter's merge ordering. Dict lookup
    # keeps metadata planning bounded for large SentencePiece vocabularies.
    if not isinstance(scores, list) or len(scores) != len(tokens) or not all(math.isfinite(v) for v in scores):
        raise ValueError("This tokenizer is missing valid SentencePiece scores.")
    vocab = dict(zip(tokens, scores))
    merges = []
    for token, score in vocab.items():
        local = []
        for boundary in range(1, len(token)):
            left, right = token[:boundary], token[boundary:]
            if left in vocab and right in vocab and " " not in (left + right):
                local.append((left, right, score))
        merges.extend(sorted(local, key=lambda item: (vocab[item[0]], vocab[item[1]]), reverse=True))
    return [f"{left} {right}" for left, right, _ in sorted(merges, key=lambda item: item[2], reverse=True)]


def _tokenizer(reader, architecture, config, metadata):
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.gguf import convert_gguf_tokenizer

    backend, kwargs = convert_gguf_tokenizer(architecture, metadata)
    kwargs["model_max_length"] = config["max_position_embeddings"]
    tokens = metadata["tokens"]
    for key in ("eos", "bos", "pad", "unk"):
        token_id = metadata.get(key + "_token_id")
        if token_id is not None:
            if type(token_id) is not int or not 0 <= token_id < len(tokens):
                raise ValueError("GGUF special token ID is outside the vocabulary.")
            kwargs[key + "_token"] = tokens[token_id]
    template = _value(reader, "tokenizer.chat_template")
    if isinstance(template, str) and template:
        kwargs["chat_template"] = template
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, **kwargs)
    if len(tokenizer) > config["vocab_size"] or any(backend.token_to_id(token) != i for i, token in enumerate(tokens)):
        raise ValueError("Native tokenizer conversion changes token IDs.")
    return tokenizer


def _native_layout(reader, architecture, tensors, dtype):
    # Transformers supplies the native model schema and GGUF-to-HF names.
    # A meta-device skeleton checks every key and shape without allocating
    # weights or calling the all-tensors GGUF loader.
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_gguf_pytorch_utils import TensorProcessor, get_gguf_hf_weights_map

    names = {tensor.source.name: tensor for tensor in tensors}
    parameters, token_metadata = _snapshot_metadata(reader, architecture, names)
    config = AutoConfig.for_model(architecture, **parameters)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    expected = dict(model.state_dict())
    mapping = get_gguf_hf_weights_map(model, TensorProcessor(parameters))
    relevant = {}
    for tensor in tensors:
        name = mapping.get(tensor.source.name)
        if name is None:
            raise ValueError(f"No native mapping for {tensor.source.name}.")
        if name in relevant or name not in expected or tuple(expected[name].shape) != tensor.shape:
            raise ValueError(f"Native tensor layout disagrees for {tensor.source.name}.")
        if tensor.type_name in _INTEGER and expected[name].dtype.is_floating_point:
            raise ValueError(f"Integer weights cannot populate the floating tensor {name}.")
        order = None
        if architecture == "llama" and (".attn_q." in tensor.source.name or ".attn_k." in tensor.source.name):
            # Invert the GGUF Llama rotary permutation across output rows.
            prefix = (
                config.num_attention_heads if ".attn_q." in tensor.source.name else config.num_key_value_heads
            )
            height = tensor.shape[0]
            if height % (2 * prefix):
                raise ValueError("Invalid Llama rotary projection size.")
            order = np.arange(height).reshape(prefix, height // (2 * prefix), 2).swapaxes(1, 2).ravel()
        relevant[name] = _Tensor(tensor.source, tensor.shape, name, tensor.type_name, tensor.dtype, order)
    missing = set(expected) - relevant.keys()
    if config.tie_word_embeddings and "model.embed_tokens.weight" in relevant:
        missing.discard("lm_head.weight")
    if missing:
        raise ValueError(f"Native model weights are incomplete. First missing tensor {sorted(missing)[0]}.")
    tokenizer = _tokenizer(reader, architecture, parameters, token_metadata)
    config.architectures = [type(model).__name__]
    config.dtype = getattr(torch, dtype)
    return list(relevant.values()), (config, tokenizer)


def _group(tensors):
    shards = []
    current = []
    size = 0
    for tensor in tensors:
        if current and size + tensor.size > _SHARD_BYTES:
            shards.append(current)
            current, size = [], 0
        current.append(tensor)
        size += tensor.size
    if current:
        shards.append(current)
    return shards


def _file_names(shards):
    if len(shards) == 1:
        return ["model.safetensors"]
    return [f"model-{index:05d}-of-{len(shards):05d}.safetensors" for index in range(1, len(shards) + 1)]


def _prepare(source, dtype):
    reader, architecture, signature, quant_types = _open_source(source, dtype)
    tensors = _extract_tensors(reader, signature, quant_types, dtype)
    warnings = ["Converted weights retain the limits of the source quantization and selected output dtype."]
    native = None
    if architecture in _NATIVE:
        try:
            tensors, native = _native_layout(reader, architecture, tensors, dtype)
        except (ImportError, KeyError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
            warnings.append(f"Weight inspection only. Native {architecture} setup was unavailable ({exc}).")
    else:
        warnings.append(f"Weight inspection only. This importer does not map {architecture} to a native decoder.")
    shards = _group(tensors)
    names = _file_names(shards)
    data_bytes = sum(tensor.size for tensor in tensors)
    plan = {
        "format": "gguf", "architecture": architecture, "dtype": dtype, "source_bytes": signature[2],
        "output_bytes": data_bytes + 1024 * len(tensors) + 8 * 1024**2,
        "data_bytes": data_bytes, "tensor_count": len(tensors), "parameters": sum(t.count for t in tensors),
        "encodings": dict(Counter(t.source.tensor_type.name for t in tensors)), "runnable": native is not None,
        "warnings": warnings, "files": names, "dependencies": ["gguf"],
    }
    return plan, signature, native, list(zip(names, shards))


def plan_gguf(source: Path, dtype: str) -> dict:
    """Describe a local GGUF import without dequantizing its weights."""
    return _prepare(Path(source), dtype)[0]


def _decode(chunk, tensor, gguf):
    qtype = tensor.source.tensor_type
    if qtype.name not in _FLOAT and qtype.name not in _INTEGER:
        chunk = gguf.dequantize(chunk, qtype)
    if tensor.type_name not in _INTEGER:
        if not np.isfinite(chunk).all():
            raise ValueError(f"GGUF contains non-finite values in {tensor.source.name}.")
        if tensor.type_name == "F16" and np.max(np.abs(chunk)) > np.finfo(np.float16).max:
            raise ValueError(f"{tensor.source.name} exceeds float16 range. Choose float32.")
        if tensor.type_name == "F32" and chunk.dtype.itemsize > 4 and np.max(np.abs(chunk)) > np.finfo(np.float32).max:
            raise ValueError(f"{tensor.source.name} exceeds float32 range.")
    return np.ascontiguousarray(chunk, dtype=tensor.dtype)


def _chunks(tensor, gguf):
    data = tensor.source.data
    block_values, block_bytes = gguf.GGML_QUANT_SIZES[tensor.source.tensor_type]
    packed = data.dtype == np.uint8
    units = max(1, _CHUNK_VALUES // block_values) * (block_bytes if packed else block_values)
    if tensor.rows is None:
        flat = data.reshape(-1)
        for start in range(0, len(flat), units):
            yield _decode(flat[start:start + units], tensor, gguf)
        return

    rows = data.reshape(len(tensor.rows), -1)
    width = rows.shape[-1]
    if width > units:
        for row in tensor.rows:
            for start in range(0, width, units):
                yield _decode(rows[row, start:start + units], tensor, gguf)
        return
    step = max(1, units // width)
    for start in range(0, len(tensor.rows), step):
        yield _decode(rows[tensor.rows[start:start + step]], tensor, gguf)


def _write_shard(path, tensors, gguf, update, cancel_check):
    header = {"__metadata__": {"format": "pt", "nwl_source": "gguf"}}
    cursor = 0
    for tensor in tensors:
        header[tensor.name] = {"dtype": tensor.type_name, "shape": tensor.shape,
                               "data_offsets": [cursor, cursor + tensor.size]}
        cursor += tensor.size
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    if len(raw) >= 100_000_000:
        raise ValueError("The SafeTensors index for this import is too large.")
    with path.open("xb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        for tensor in tensors:
            count = 0
            for data in _chunks(tensor, gguf):
                cancel_check()
                stream.write(memoryview(data).cast("B"))
                count += data.size
                update(data.size)
            if count != tensor.count:
                raise ValueError(f"Decoded length differs from the shape of {tensor.source.name}.")


def convert_gguf(source: Path, destination: Path, dtype: str, progress, cancel_check) -> dict:
    """Decode GGUF into an absent staging destination and return its import summary."""
    source, destination = Path(source), Path(destination)
    check = cancel_check or (lambda: None)
    check()
    plan, signature, native, files = _prepare(source, dtype)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if shutil.disk_usage(destination.parent).free < plan["output_bytes"]:
        raise ValueError(f"Need about {plan['output_bytes']:,} free bytes for this GGUF import.")
    gguf, _ = _library()
    complete = 0

    def update(count):
        nonlocal complete
        complete += count
        if progress:
            progress(complete, plan["parameters"], "converting")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".gguf-") as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        weight_map = {}
        update(0)
        for name, tensors in files:
            _write_shard(stage / name, tensors, gguf, update, check)
            weight_map.update({t.name: name for t in tensors})
            if _signature(source) != signature:
                raise ValueError("The GGUF source changed during conversion.")
        if len(files) > 1:
            index = {"metadata": {"total_size": plan["data_bytes"]}, "weight_map": weight_map}
            (stage / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        if native is not None:
            config, tokenizer = native
            config.save_pretrained(stage)
            tokenizer.save_pretrained(stage)
        check()
        if _signature(source) != signature:
            raise ValueError("The GGUF source changed during conversion.")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return plan
