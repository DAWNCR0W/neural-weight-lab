import json
import struct

import numpy as np
import pytest
from safetensors.numpy import load_file

from neural_weight_lab import gguf_import
from neural_weight_lab.gguf_import import convert_gguf, plan_gguf
from neural_weight_lab.tensors import TensorWorkspace

gguf = pytest.importorskip("gguf")


def _finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _make_raw(path, *, dtype=np.float32):
    writer = gguf.GGUFWriter(path, "test-decoder")
    weights = np.linspace(-5, 5, 512, dtype=np.float32).reshape(2, 256)
    expected = {}
    for qtype in (gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0):
        packed = gguf.quantize(weights, qtype)
        name = qtype.name.lower()
        writer.add_tensor(name, packed, raw_dtype=qtype)
        expected[name] = gguf.dequantize(packed, qtype).astype(dtype)

    # K-quants and importance quants can be decoded using known blocks; the
    # upstream Python API does not provide encoders for these types.
    for qtype in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K,
                  gguf.GGMLQuantizationType.IQ4_NL):
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        packed = np.ones((2, 256 // block * size), dtype=np.uint8)
        writer.add_tensor(qtype.name.lower(), packed, raw_dtype=qtype)
        expected[qtype.name.lower()] = gguf.dequantize(packed, qtype).astype(dtype)

    writer.add_tensor("float_bias", np.array([1, 2, 3], dtype=np.float16))
    expected["float_bias"] = np.array([1, 2, 3], dtype=dtype)
    writer.add_tensor("index", np.array([2**28, -4, 9], dtype=np.int32))
    expected["index"] = np.array([2**28, -4, 9], dtype=np.int32)
    _finish(writer)
    return expected


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_actual_gguf_encodings_decode_to_safe_editable_shards(tmp_path, monkeypatch, dtype):
    source = tmp_path / "quant.gguf"
    expected = _make_raw(source, dtype=np.dtype(dtype))
    original = source.read_bytes()
    monkeypatch.setattr(gguf_import, "_SHARD_BYTES", 1600)
    monkeypatch.setattr(gguf_import, "_CHUNK_VALUES", 32)
    plan = plan_gguf(source, dtype)
    assert not plan["runnable"]
    assert plan["tensor_count"] == len(expected)
    assert plan["encodings"]["Q4_K"] == 1
    progress = []
    destination = tmp_path / "weights"
    result = convert_gguf(source, destination, dtype, lambda *args: progress.append(args), lambda: None)
    assert result == plan
    assert source.read_bytes() == original
    assert progress[0] == (0, plan["parameters"], "converting")
    assert progress[-1] == (plan["parameters"], plan["parameters"], "converting")
    index = json.loads((destination / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(expected)
    for key, name in index["weight_map"].items():
        weight = load_file(destination / name)[key]
        np.testing.assert_array_equal(weight, expected[key])
        assert weight.dtype == expected[key].dtype
    with TensorWorkspace(destination) as workspace:
        assert workspace.summary()["parameters"] == plan["parameters"]
    with pytest.raises(FileExistsError):
        convert_gguf(source, destination, dtype, None, None)


def test_rejects_missing_merged_shards_or_bad_header(tmp_path):
    source = tmp_path / "split.gguf"
    writer = gguf.GGUFWriter(source, "test-decoder")
    writer.add_uint16("split.count", 2)
    writer.add_tensor("bias", np.array([1], dtype=np.float32))
    _finish(writer)
    with pytest.raises(ValueError, match="Merge the GGUF shards"):
        plan_gguf(source, "float16")
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + b"\x00")
    with pytest.raises(ValueError, match="truncated"):
        plan_gguf(broken, "float16")


def test_cancel_and_float_overflow_leave_no_partial_output(tmp_path):
    source = tmp_path / "huge-value.gguf"
    writer = gguf.GGUFWriter(source, "test-decoder")
    writer.add_tensor("weight", np.array([70000], dtype=np.float32))
    _finish(writer)
    destination = tmp_path / "weights"
    with pytest.raises(ValueError, match="float16 range"):
        convert_gguf(source, destination, "float16", None, None)
    assert not destination.exists()
    assert not list(tmp_path.glob(".gguf-*"))

    class Cancelled(Exception):
        pass

    def interrupt():
        raise Cancelled

    with pytest.raises(Cancelled):
        convert_gguf(source, destination, "float32", lambda *state: interrupt(), None)
    assert not destination.exists()
    assert not list(tmp_path.glob(".gguf-*"))


def test_convert_import_uses_real_gguf_decoder(tmp_path):
    from neural_weight_lab.import_api import ImportRequest, convert_import, plan_import

    source = tmp_path / "quantized.gguf"
    expected = _make_raw(source)
    plan = plan_import(tmp_path, source.name, "float32")
    assert plan["can_convert"]
    assert plan["tensor_count"] == len(expected)
    request = ImportRequest(source=source.name, destination="editable", dtype="float32")
    result = convert_import(tmp_path, request)
    assert result["tensor_count"] == len(expected)
    assert not result["runnable"]
    assert source.is_file()
    assert not list(tmp_path.glob(".nwl-import-*"))
    for name, values in load_file(tmp_path / "editable/model.safetensors").items():
        np.testing.assert_array_equal(values, expected[name])


def _write_native(source, model, architecture):
    config = model.config
    writer = gguf.GGUFWriter(source, architecture)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_key_length(config.head_dim)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_vocab_size(config.vocab_size)
    tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "a", "b", "ab"]
    while len(tokens) < config.vocab_size:
        tokens.append(f"<unused-{len(tokens)}>")
    writer.add_tokenizer_model("gpt2")
    writer.add_token_merges(["a b"])
    writer.add_token_list(tokens)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    arch = next(key for key, value in gguf.MODEL_ARCH_NAMES.items() if value == architecture)
    name_map = gguf.get_tensor_name_map(arch, config.num_hidden_layers)
    expected = {}
    for key, weight in model.state_dict().items():
        if config.tie_word_embeddings and key == "lm_head.weight":
            continue
        common, suffix = key.rsplit(".", 1)
        name = name_map.get_name(common) + "." + suffix
        data = weight.detach().numpy()
        if architecture == "llama" and (".attn_q." in name or ".attn_k." in name):
            heads = config.num_attention_heads if ".attn_q." in name else config.num_key_value_heads
            data = data.reshape(heads, 2, -1, data.shape[-1]).swapaxes(1, 2).reshape(data.shape)
        if data.ndim == 2 and data.shape[-1] % 32 == 0:
            qtype = gguf.GGMLQuantizationType.Q4_0
            quantized = gguf.quantize(np.ascontiguousarray(data), qtype)
            writer.add_tensor(name, quantized, raw_dtype=qtype)
            decoded = gguf.dequantize(quantized, qtype)
        else:
            writer.add_tensor(name, np.ascontiguousarray(data))
            decoded = data
        if architecture == "llama" and (".attn_q." in name or ".attn_k." in name):
            decoded = decoded.reshape(heads, -1, 2, data.shape[-1]).swapaxes(1, 2).reshape(weight.shape)
        expected[key] = decoded
    _finish(writer)
    return expected


@pytest.mark.parametrize("architecture,tied", [("qwen2", False), ("qwen2", True), ("qwen3", False), ("llama", False)])
def test_native_quantized_fixture_loads_real_transformers_decoder(tmp_path, architecture, tied):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.AutoConfig.for_model(
        architecture, vocab_size=32, hidden_size=32, intermediate_size=64, max_position_embeddings=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        bos_token_id=0, eos_token_id=2, tie_word_embeddings=tied,
    )
    model = transformers.AutoModelForCausalLM.from_config(config).eval()
    source = tmp_path / "native.gguf"
    expected = _write_native(source, model, architecture)
    destination = tmp_path / "weights"
    plan = convert_gguf(source, destination, "float32", None, None)
    assert plan["runnable"], plan["warnings"]
    for key, value in load_file(destination / "model.safetensors").items():
        np.testing.assert_array_equal(value, expected[key])
    loaded = transformers.AutoModelForCausalLM.from_pretrained(destination, local_files_only=True).eval()
    assert loaded.config.tie_word_embeddings is tied
    assert (loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight) is tied
    tokenizer = transformers.AutoTokenizer.from_pretrained(destination, local_files_only=True)
    inputs = tokenizer("ab", add_special_tokens=False, return_tensors="pt")
    assert inputs.input_ids.tolist() == [[5]]
    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    with torch.no_grad():
        logits = loaded(**inputs).logits
    assert tuple(logits.shape) == (1, 1, config.vocab_size)
    assert torch.isfinite(logits).all()
