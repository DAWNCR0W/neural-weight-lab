"""Known-value fixtures for the supported scaled SafeTensors layouts."""

import json
import struct

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from neural_weight_lab import conversion_io
from neural_weight_lab.scaled_import import convert_scaled, detect_scaled, plan_scaled
from neural_weight_lab.tensors import TensorWorkspace


def _raw_shard(path, entries):
    header, data = {}, bytearray()
    for name, (dtype, value) in entries.items():
        value = np.asarray(value)
        offset = len(data)
        data.extend(value.tobytes())
        header[name] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [offset, len(data)]}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def _config(source, method, **fields):
    source.mkdir()
    config = {"model_type": "qwen2", "hidden_size": 4, "torch_dtype": "bfloat16",
              "quantization_config": {"quant_method": method, **fields}}
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _float(value):
    return "F32", np.array(value, dtype="<f4")


def _int(value, dtype="i1"):
    return {"i1": "I8", "u1": "U8"}[dtype], np.array(value, dtype=dtype)


def test_fp8_block_partial_tiles_sharded_output_and_sidecars(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "fp8", weight_block_size=[2, 2])
    (source / "tokenizer_config.json").write_text('{"tokenizer_file":"vocabulary.json"}', encoding="utf-8")
    (source / "vocabulary.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (source / "modeling_external.py").write_text("raise Exception('Never imported')\n", encoding="utf-8")
    templates = source / "additional_chat_templates"
    templates.mkdir()
    (templates / "math.jinja").write_text("{{ messages }}", encoding="utf-8")
    weights = "model.layers.0.q_proj.weight"
    scales = "model.layers.0.q_proj.weight_scale_inv"
    extra = "model.layers.0.dense.bias"
    codes = np.array([[0x38, 0xB8, 0x40], [0x48, 0x30, 0x38], [0x00, 0xB0, 0x01]], dtype="u1")
    _raw_shard(source / "weights.safetensors", {weights: ("F8_E4M3", codes)})
    _raw_shard(source / "scales.safetensors", {scales: _float([[1, 3], [4, 8]]), extra: _float([4, 5, 6])})
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        weights: "weights.safetensors", scales: "scales.safetensors", extra: "scales.safetensors",
    }}), encoding="utf-8")
    expected = np.array([[1, -1, 6], [4, 0.5, 3], [0, -2, 0.015625]], dtype="float32")
    assert detect_scaled(source) == "fp8"
    plan = plan_scaled(source, "float32")
    assert plan["variant"] == "fp8-block"
    assert plan["runnable"] is True
    assert plan["output_bytes"] == 48
    monkeypatch.setattr(conversion_io, "_SHARD_BYTES", 30)
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 2)
    updates = []
    convert_scaled(source, output, "float32", lambda *tick: updates.append(tick))
    assert updates[0] == (0, 12, "converting")
    assert updates[-1] == (12, 12, "copying_metadata")
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {weights, extra}
    restored = load_file(str(output / index["weight_map"][weights]))[weights]
    np.testing.assert_array_equal(restored, expected)
    assert (output / "vocabulary.json").read_bytes() == (source / "vocabulary.json").read_bytes()
    assert (output / "additional_chat_templates" / "math.jinja").read_text() == "{{ messages }}"
    assert not (output / "modeling_external.py").exists()
    config = json.loads((output / "config.json").read_text())
    assert "quantization_config" not in config
    assert config["dtype"] == config["torch_dtype"] == "float32"
    with TensorWorkspace(output) as workspace:
        assert {entry["name"] for entry in workspace.list_tensors()} == {weights, extra}
    assert plan_scaled(source, "float32") == plan


@pytest.mark.parametrize(("method", "scale_key", "scales", "expected", "variant"), [
    ("fp8", "weight_scale", _float([4]), [[4, 8], [-4, 2]], "fp8-tensor"),
    ("fp8", "weight_scale_inv", _float([2]), [[2, 4], [-2, 1]], "fp8-tensor"),
    ("fbgemm_fp8", "weight_scale", _float([[2], [6]]), [[2, 4], [-6, 3]], "fp8-row"),
])
def test_fp8_tensor_and_fbgemm_row_weights(tmp_path, method, scale_key, scales, expected, variant):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, method, weight_block_size=None)
    _raw_shard(source / "model.safetensors", {
        "proj.weight": ("F8_E5M2", np.array([[0x3C, 0x40], [0xBC, 0x38]], dtype="u1")),
        f"proj.{scale_key}": scales, "proj.input_scale": _float([0.25]),
    })
    assert plan_scaled(source, "float16")["variant"] == variant
    convert_scaled(source, output, "float16")
    values = load_file(str(output / "model.safetensors"))
    assert set(values) == {"proj.weight"}
    assert values["proj.weight"].dtype == np.float16
    np.testing.assert_array_equal(values["proj.weight"], expected)


def test_fp8_exponent_scales(tmp_path):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "fp8", weight_block_size=[1, 1], scale_fmt="ue8m0")
    _raw_shard(source / "checkpoint.safetensors", {
        "proj.weight": ("F8_E4M3", np.array([[56, 184, 56]], dtype="u1")),
        "proj.weight_scale_inv": ("F8_E8M0", np.array([[127, 126, 129]], dtype="u1")),
    })
    convert_scaled(source, output, "float32")
    np.testing.assert_array_equal(load_file(str(output / "model.safetensors"))["proj.weight"], [[1, -0.5, 4]])


@pytest.mark.parametrize("strategy", ["channel", "group", "block"])
def test_compressed_int8_affine_strategy(tmp_path, strategy, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "decoded"
    fields = {"type": "int", "num_bits": 8, "dynamic": False, "strategy": strategy, "symmetric": False}
    if strategy == "group":
        fields["group_size"] = 2
    if strategy == "block":
        fields["block_structure"] = "2x2"
    _config(source, "compressed-tensors", format="int-quantized", quantization_status="compressed",
            config_groups={"weights": {"targets": ["Linear"], "weights": fields}})
    q = [[-5, 5, 12, 20], [10, -2, 4, 1], [-3, 2, 3, 4]]
    if strategy == "channel":
        scale = [[0.5], [2], [4]]
        zeros = [[1], [-1], [0]]
        expected = [[-3, 2, 5.5, 9.5], [22, -2, 10, 4], [-12, 8, 12, 16]]
    elif strategy == "group":
        scale = [[0.5, 2], [4, 0.25], [2, 1]]
        zeros = [[1, 2], [-1, 4], [0, -1]]
        expected = [[-3, 2, 20, 36], [44, -4, 0, -0.75], [-6, 4, 4, 5]]
    else:
        scale = [[0.5, 2], [4, 0.25]]
        zeros = [[1, 2], [-1, 4]]
        expected = [[-3, 2, 20, 36], [4.5, -1.5, 4, -2], [-8, 12, -0.25, 0]]
    _raw_shard(source / "model.safetensors", {
        "proj.weight": _int(q), "proj.weight_scale": _float(scale), "proj.weight_zero_point": _int(zeros),
    })
    assert plan_scaled(source, "float32")["variant"] == "int8"
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 3)
    convert_scaled(source, output, "float32")
    np.testing.assert_array_equal(load_file(str(output / "model.safetensors"))["proj.weight"], expected)


def test_compressed_fp8_scale(tmp_path):
    source, output = tmp_path / "source", tmp_path / "decoded"
    fields = {"type": "float", "num_bits": 8, "strategy": "channel"}
    _config(source, "compressed-tensors", format="float-quantized", quantization_status="compressed",
            config_groups={"weights": {"weights": fields}})
    _raw_shard(source / "model.safetensors", {
        "proj.weight": ("F8_E4M3", np.array([[56, 64], [184, 0]], dtype="u1")),
        "proj.weight_scale": _float([[0.5], [3]]),
    })
    convert_scaled(source, output, "float32")
    np.testing.assert_array_equal(load_file(str(output / "model.safetensors"))["proj.weight"], [[0.5, 1], [-3, 0]])


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("kind", ["nf4", "fp4"])
def test_bitsandbytes_4bit_codebooks_and_nested_scales(tmp_path, monkeypatch, nested, kind):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "bitsandbytes", load_in_4bit=True, bnb_4bit_quant_type=kind, bnb_4bit_use_double_quant=nested)
    # Use an odd weight count and a storage split that cuts through nibble and scale boundaries.
    metadata = {"quant_type": kind, "shape": [3, 43], "dtype": "bfloat16", "blocksize": 64}
    codes = np.array([[0xF7]] * 64 + [[0xF0]], np.uint8)
    if kind == "fp4":
        codebook = np.array([0, 0.0625, 8, 12, 4, 6, 2, 3, 0, -0.0625, -8, -12, -4, -6, -2, -3],
                            dtype=np.float32) / np.float32(12)
        odd, even = 0.25, -0.25
    else:
        codebook = [
            -1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
            -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725,
            0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
            0.7229568362236023, 1,
        ]
        odd, even = 0, 1
    data = {"proj.weight": ("U8", codes), "proj.weight.quant_map": _float(codebook)}
    if nested:
        metadata.update(nested_blocksize=256, nested_dtype="float32", nested_offset=2)
        data["proj.weight.nested_absmax"] = _float([4])
        data["proj.weight.nested_quant_map"] = _float(np.linspace(-1, 1, 256))
        data["proj.weight.absmax"] = _int([64, 128, 255], "u1")
        scales = data["proj.weight.nested_quant_map"][1][[64, 128, 255]] * 4 + 2
    else:
        data["proj.weight.absmax"] = _float([1, 2, 4])
        scales = [1, 2, 4]
    data["proj.weight.quant_state.bitsandbytes__" + kind] = (
        "U8", np.frombuffer(json.dumps(metadata).encode(), dtype="u1"),
    )
    _raw_shard(source / "model.safetensors", data)
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 23)
    assert plan_scaled(source, "float32")["output_bytes"] == 129 * 4
    convert_scaled(source, output, "float32")
    restored = load_file(str(output / "model.safetensors"))
    assert set(restored) == {"proj.weight"}
    expected = np.array([even, odd] * 64 + [even], dtype=np.float32) * np.repeat(scales, [64, 64, 1])
    np.testing.assert_allclose(restored["proj.weight"].reshape(-1), expected, rtol=0, atol=0)


def test_bitsandbytes_int8_rows(tmp_path):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "bitsandbytes", load_in_8bit=True)
    _raw_shard(source / "model.safetensors", {
        "proj.weight": _int([[-127, 64], [127, 0], [127, 0]]),
        "proj.SCB": _float([127, 1, 0]), "proj.weight_format": _int(0, "u1"),
    })
    convert_scaled(source, output, "float32")
    restored = load_file(str(output / "model.safetensors"))
    np.testing.assert_array_equal(restored["proj.weight"], [[-127, 64], [1, 0], [0, 0]])


def test_unknown_or_partial_quantization_leaves_source_intact(tmp_path):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "bitsandbytes", load_in_8bit=True)
    data = {"proj.weight": _int([[1, 2]]), "proj.SCB": _float([1]), "proj.weight_format": _int(2, "u1")}
    weights = source / "model.safetensors"
    _raw_shard(weights, data)
    before = weights.read_bytes()
    with pytest.raises(ValueError, match="non-row"):
        convert_scaled(source, output, "float32")
    assert weights.read_bytes() == before and not output.exists()
    _config(tmp_path / "invalid", "compressed-tensors", format="pack-quantized")
    save_file({"layer.weight": np.ones((2, 2), dtype=np.int8)}, str(tmp_path / "invalid" / "model.safetensors"))
    with pytest.raises(ValueError, match="unpacked"):
        plan_scaled(tmp_path / "invalid", "float32")


def test_rounding_overflow_cancel_and_existing_destination(tmp_path):
    source, output = tmp_path / "source", tmp_path / "decoded"
    _config(source, "fp8", weight_block_size=None)
    _raw_shard(source / "model.safetensors", {
        "proj.weight": ("F8_E4M3", np.array([[56, 184]], dtype="u1")),
        "proj.weight_scale_inv": _float([100_000]),
    })
    with pytest.raises(ValueError, match="overflowing"):
        convert_scaled(source, output, "float16")
    assert not output.exists()
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        convert_scaled(source, output, "float32")
    assert (output / "keep.txt").read_text() == "keep"

    def cancel():
        if staged.exists():
            raise RuntimeError("cancelled")

    staged = tmp_path / "stop"
    with pytest.raises(RuntimeError, match="cancelled"):
        convert_scaled(source, staged, "float32", cancel_check=cancel)
    assert not staged.exists()


def test_converted_qwen_checkpoint_runs_and_matches_explicit_dense_values(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_model_compatibility import make_model

    from neural_weight_lab.runtime import ResearchRuntime

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    source, output, reference = (tmp_path / name for name in ("source", "converted", "reference"))
    make_model(source, family="qwen2")
    path = source / "model.safetensors"
    tensors = load_file(str(path))
    target = "model.layers.0.self_attn.q_proj.weight"
    codes = np.resize(np.array([0x00, 0x38, 0xB8, 0x40], dtype="u1"), tensors[target].shape)
    expected = np.resize(np.array([0, 0.125, -0.125, 0.25], dtype=np.float32), tensors[target].shape)
    config_path = source / "config.json"
    config = json.loads(config_path.read_text())
    reference.mkdir()
    for asset in source.iterdir():
        if asset != path:
            (reference / asset.name).write_bytes(asset.read_bytes())
    save_file({**tensors, target: expected}, str(reference / "model.safetensors"), metadata={"format": "pt"})
    config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [4, 4]}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _raw_shard(path, {
        **{key: _float(value) for key, value in tensors.items()},
        target: ("F8_E4M3", codes),
        target + "_scale_inv": _float(np.full((4, 4), 0.125)),
    })
    assert plan_scaled(source, "float32")["runnable"] is True
    convert_scaled(source, output, "float32")
    example = [{"prompt": "hello", "target": "world"}]
    with TensorWorkspace(reference) as dense, TensorWorkspace(output) as converted:
        expect = ResearchRuntime(dense)
        actual = ResearchRuntime(converted)
        assert actual.verify()["execution_check"]["status"] == "passed"
        assert actual.evaluate(example)["mean_score"] == expect.evaluate(example)["mean_score"]
        torch.testing.assert_close(actual._params[target], torch.from_numpy(expected), atol=0, rtol=0)
