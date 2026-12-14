"""Known packed rows and native checkpoint integration."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from neural_weight_lab import conversion_io
from neural_weight_lab.packed_import import convert_packed, detect_packed, plan_packed

PREFIX = "model.layers.0.mlp.down_proj"
WEIGHT = f"{PREFIX}.weight"


def _source(path, config, tensors):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "qwen2", **config}), encoding="utf-8")
    save_file(tensors, path / "model.safetensors")
    return path


def _pack(values, bits):
    """Reference assembly uses unlimited-width scalars independently of the decoder."""
    rows = []
    for row in values:
        number = sum(int(value) << (index * bits) for index, value in enumerate(row))
        assert len(row) * bits % 32 == 0
        rows.append([(number >> (32 * word)) & 0xFFFFFFFF for word in range(len(row) * bits // 32)])
    return np.asarray(rows, dtype=np.uint32)


def _hashes(path):
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in path.iterdir()}


def _awq_fixture(path):
    codes = (np.arange(96).reshape(6, 16) ** 2 % 16).astype(np.uint32)
    zeros = (3 + np.arange(48).reshape(3, 16) % 7).astype(np.uint32)
    scales = (1 + np.arange(48).reshape(3, 16)).astype(np.float32) / 16
    permuted_nibbles = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]
    stored = {
        f"{PREFIX}.qweight": _pack(codes[:, permuted_nibbles], 4).view(np.int32),
        f"{PREFIX}.qzeros": _pack(zeros[:, permuted_nibbles], 4).view(np.int32),
        f"{PREFIX}.scales": scales,
        f"{PREFIX}.bias": np.linspace(-1, 1, 16, dtype=np.float32),
        "model.norm.weight": np.array([1, 0.5, 3], dtype=np.float32),
    }
    config = {"quantization_config": {"quant_method": "awq", "version": "gemm", "bits": 4,
                                      "group_size": 2, "zero_point": True}}
    path = _source(path, config, stored)
    g_idx = np.arange(6) // 2
    expected = ((codes.astype(np.int32) - zeros[g_idx].astype(np.int32)) * scales[g_idx]).T
    return path, expected, stored


def test_awq_gemm_unpermutes_weights_and_zeros_in_partial_tiles(tmp_path, monkeypatch):
    path, expected, stored = _awq_fixture(tmp_path / "awq")
    before = _hashes(path)
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 17)
    monkeypatch.setattr(conversion_io, "_SHARD_BYTES", 132)
    plan = plan_packed(path, "float16")
    assert detect_packed(path) == "awq"
    assert plan["source_format"] == "autoawq-gemm"
    assert plan["output_bytes"] == (96 + 16 + 3) * 2
    output = tmp_path / "native"
    events = []
    convert_packed(path, output, "float16", progress=lambda *args: events.append(args))
    index = json.loads((output / "model.safetensors.index.json").read_text())
    files = {name: load_file(output / filename)[name] for name, filename in index["weight_map"].items()}
    assert set(files) == {WEIGHT, f"{PREFIX}.bias", "model.norm.weight"}
    np.testing.assert_array_equal(files[WEIGHT], expected.astype(np.float16))
    np.testing.assert_array_equal(files[f"{PREFIX}.bias"], stored[f"{PREFIX}.bias"].astype(np.float16))
    config = json.loads((output / "config.json").read_text())
    assert "quantization_config" not in config
    assert config["torch_dtype"] == config["dtype"] == "float16"
    assert events[0] == (0, 115, "converting")
    assert events[-1] == (115, 115, "copying_metadata")
    assert before == _hashes(path)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("variant,offset", [("gptq", 1), ("gptq_v2", 0)])
def test_gptq_reconstructs_input_axis_and_explicit_groups(tmp_path, monkeypatch, bits, variant, offset):
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 101)
    mask = (1 << bits) - 1
    cols, rows = np.indices((64, 32))
    codes = (7 * cols + 11 * rows + 5) & mask
    zero_codes = (np.arange(4 * 32).reshape(4, 32) * 3 + 1) & mask
    scales = np.linspace(0.125, 5, 4 * 32, dtype=np.float16).reshape(4, 32)
    group_map = (np.arange(64) % 4).astype(np.int32)
    path = _source(tmp_path / "gptq", {
        "quantization_config": {"quant_method": "gptq", "checkpoint_format": variant,
                                "bits": bits, "group_size": 16, "desc_act": True}
    }, {
        f"{PREFIX}.qweight": np.ascontiguousarray(_pack(codes.T, bits).T).view(np.int32),
        f"{PREFIX}.qzeros": _pack(zero_codes, bits).view(np.int32),
        f"{PREFIX}.scales": scales,
        f"{PREFIX}.g_idx": group_map,
    })
    assert detect_packed(path) == "gptq"
    assert plan_packed(path, "float32")["source_format"] == variant
    output = tmp_path / "native"
    convert_packed(path, output, "float32")
    restored = load_file(output / "model.safetensors")
    assert set(restored) == {WEIGHT}
    expected = ((codes - zero_codes[group_map] - offset) * scales[group_map]).T
    np.testing.assert_array_equal(restored[WEIGHT], expected.astype(np.float32))


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 8])
def test_mlx_affine_continuous_fields_and_negative_scales(tmp_path, monkeypatch, bits):
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 43)
    rows, cols = np.indices((5, 64))
    codes = (13 * rows + 17 * cols + 3) & ((1 << bits) - 1)
    scale = np.arange(-7, 3, dtype=np.float32).reshape(5, 2) / 4
    bias = np.arange(-5, 5, dtype=np.float32).reshape(5, 2) / 8
    settings = {"bits": 4, "group_size": 64, PREFIX: {"bits": bits, "group_size": 32}}
    path = _source(tmp_path / "mlx", {"quantization": settings, "quantization_config": settings}, {
        WEIGHT: _pack(codes, bits), f"{PREFIX}.scales": scale, f"{PREFIX}.biases": bias
    })
    assert detect_packed(path) == "mlx"
    output = tmp_path / "native"
    convert_packed(path, output, "float32")
    result = load_file(output / "model.safetensors")
    assert set(result) == {WEIGHT}
    np.testing.assert_array_equal(result[WEIGHT], codes * scale[:, cols[0] // 32] + bias[:, cols[0] // 32])


@pytest.mark.parametrize("edits,error", [
    ({"version": "gemv"}, "AutoAWQ GEMM"),
    ({"bits": 3}, "AutoAWQ GEMM"),
    ({"backend": "llm-awq"}, "AutoAWQ GEMM"),
    ({"zero_point": False}, "AutoAWQ GEMM"),
    ({"group_size": 4}, "groups or columns disagree"),
])
def test_packed_plan_rejects_unrecognized_awq_variants(tmp_path, edits, error):
    path, _, _ = _awq_fixture(tmp_path / "awq")
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization_config"].update(edits)
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=error):
        plan_packed(path, "float32")


def test_conflicting_metadata_and_unknown_packed_payload_fail_closed(tmp_path):
    path, _, stored = _awq_fixture(tmp_path / "awq")
    sidecar = path / "quantize_config.json"
    sidecar.write_text(json.dumps({"quant_method": "gptq", "bits": 4, "desc_act": False}))
    with pytest.raises(ValueError, match="conflicting quantization methods"):
        plan_packed(path, "float32")
    sidecar.unlink()
    packed = path / "model.safetensors"
    packed.unlink()
    save_file({**stored, "unrecognized.weight": np.array([0], dtype=np.uint32)}, packed)
    with pytest.raises(ValueError, match="Unknown packed payload"):
        plan_packed(path, "float32")


def test_invalid_gptq_group_and_activation_layout_rejected(tmp_path):
    path = _source(tmp_path / "gptq", {"quantization_config": {
        "quant_method": "gptq", "bits": 4, "group_size": 32, "desc_act": True,
    }}, {
        f"{PREFIX}.qweight": np.zeros((4, 32), dtype=np.int32),
        f"{PREFIX}.qzeros": np.zeros((1, 4), dtype=np.int32),
        f"{PREFIX}.scales": np.ones((1, 32), dtype=np.float16),
        f"{PREFIX}.g_idx": np.arange(32, dtype=np.int32),
    })
    with pytest.raises(ValueError, match="group indices are outside"):
        plan_packed(path, "float32")
    config_file = path / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization_config"]["activation"] = {"bits": 8}
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="weight-only layout"):
        plan_packed(path, "float32")


def test_cancel_or_changed_metadata_removes_partial_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(conversion_io, "_CHUNK_ELEMENTS", 16)
    path, _, _ = _awq_fixture(tmp_path / "awq")
    sidecar = path / "quant_config.json"
    sidecar.write_text(json.dumps({"quant_method": "awq"}))
    signatures = _hashes(path)
    output = tmp_path / "interrupted"

    class Canceled(Exception):
        pass

    active = False

    def progress(done, *_args):
        nonlocal active
        if done:
            active = True

    def stop():
        if active:
            raise Canceled

    with pytest.raises(Canceled):
        convert_packed(path, output, "float32", progress, stop)
    assert not output.exists()
    assert _hashes(path) == signatures

    def change(done, *_args):
        if done:
            sidecar.write_text(json.dumps({"quant_method": "awq", "bits": 3}))

    with pytest.raises(ValueError, match="Quantization metadata changed"):
        convert_packed(path, output, "float32", change)
    assert not output.exists()


def test_mlx_restored_qwen2_loads_and_accepts_real_runtime_interventions(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from test_model_compatibility import make_model

    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    packed = tmp_path / "packed_qwen"
    make_model(packed, "qwen2")
    weights_path = packed / "model.safetensors"
    weights = load_file(weights_path)
    outputs, inputs = weights[WEIGHT].shape
    assert inputs == 32
    codes = (np.arange(outputs * inputs).reshape(outputs, inputs) % 15).astype(np.uint32)
    scale = np.full((outputs, 1), 0.125, dtype=np.float16)
    bias = np.full((outputs, 1), -1.0, dtype=np.float16)
    weights.update({WEIGHT: _pack(codes, 4), f"{PREFIX}.scales": scale, f"{PREFIX}.biases": bias})
    weights_path.unlink()
    save_file(weights, weights_path, metadata={"format": "pt"})
    config_file = packed / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization"] = {"bits": 4, "group_size": 32}
    config_file.write_text(json.dumps(config))
    output = tmp_path / "restored_qwen"
    convert_packed(packed, output, "float16")
    with TensorWorkspace(output) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        np.testing.assert_array_equal(runtime._params[WEIGHT].detach().numpy(), codes * scale + bias)
        parameter = runtime._params[WEIGHT]
        assert parameter[0, 0].item() == -1.0
        with runtime._temporary_sparse(parameter, [(0, 0)], [0.0]):
            assert parameter[0, 0].item() == 0.0
        assert parameter[0, 0].item() == -1.0
