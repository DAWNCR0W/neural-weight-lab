"""Metadata-only expert identities, exact targets and closed failures."""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import load_file, save_file

from expert_fixtures import write_expert_checkpoint
from neural_weight_lab.app import create_app
from neural_weight_lab.expert_catalog import inspect_expert_catalog
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace, _stat_signature

FAMILIES = ("mixtral", "qwen2_moe", "qwen3_moe", "qwen3_next")
SHARED = {"qwen2_moe", "qwen3_next"}


def test_qwen3_conflicting_expert_count_alias_is_ambiguous(tmp_path):
    path = write_expert_checkpoint(tmp_path, "qwen3_moe")
    change_config(path, num_local_experts=3)
    with TensorWorkspace(path) as workspace:
        result = inspect_expert_catalog(ResearchRuntime(workspace))
        assert result["status"] == "ambiguous"
        assert result["layers"] == []


def change_config(path, **changes):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config.update(changes)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def catalog(path):
    with TensorWorkspace(path) as workspace:
        return inspect_expert_catalog(ResearchRuntime(workspace))


def forbidden(*_args, **_kwargs):
    raise AssertionError("The expert catalog must not read weight values or allocate a model")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sharded", [False, True])
def test_metadata_only_maps_every_projection_exactly(tmp_path, monkeypatch, family, sharded):
    path = write_expert_checkpoint(tmp_path / "model", family, sharded=sharded)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        for name in ("read_tensor", "view", "_array", "_original", "_fingerprint"):
            monkeypatch.setattr(workspace, name, forbidden)
        monkeypatch.setattr(runtime, "_ensure_model", forbidden)
        report = inspect_expert_catalog(runtime)
        assert report["status"] == "supported" and report["metadata_only"] is True
        assert report["layout"] == "separate_expert_projections" and report["model_type"] == family
        assert report["revision"] == 0 and report["issues"] == []
        assert runtime.model is None and runtime.tokenizer is None
        assert workspace.revision == 0 and workspace.history() == []
        assert [row["index"] for row in report["layers"]] == [0, 1]
        assert report["loaded_layer"] == 0 and report["layers"][1]["experts"] == []
        assert report["model_layer_count"] == report["layer_count"] == 2
        assert report["routed_expert_count"] == 4
        assert report["shared_expert_count"] == (2 if family in SHARED else 0)
        for index in (0, 1):
            selected = inspect_expert_catalog(runtime, index)
            assert selected["loaded_layer"] == index
            assert selected["layers"][1 - index]["experts"] == []
            layer = selected["layers"][index]
            assert layer["routed_count"] == 2 and layer["shared_count"] == int(family in SHARED)
            assert layer["component_count"] == (2 + int(family in SHARED)) * 3
            experts = layer["experts"]
            assert [expert["id"] for expert in experts[:2]] == ["routed:0", "routed:1"]
            assert all(expert["kind"] == "routed" for expert in experts[:2])
            assert len(experts) == (3 if family in SHARED else 2)
            if family in SHARED:
                assert experts[-1]["kind"] == "shared" and experts[-1]["index"] is None
                assert layer["shared_gate"]["shape"] == [1, 4]
            else:
                assert layer["shared_gate"] is None
            for expert in experts:
                assert [component["id"] for component in expert["components"]] == ["gate", "up", "down"]
                for component in expert["components"]:
                    meta = runtime._tensor_meta[component["tensor"]]
                    assert component["shape"] == component["matrix_shape"] == meta["shape"]
                    assert component["slice"] is None and component["row"] == component["col"] == 0
                    assert component["dtype"] == "F32" and component["editable"] is True
            router = layer["router"]
            assert router["shape"] == [2, 4]
            assert all(router["tensor"] != component["tensor"] for expert in experts for component in expert["components"])
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()} == before


@pytest.mark.parametrize("family", FAMILIES)
def test_native_transformers_saved_storage_matches_catalog(tmp_path, monkeypatch, family):
    from test_model_compatibility import make_model, torch, transformers

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        path = tmp_path / family
        if family == "qwen3_next":
            # Storage validation only; this does not execute or validate the hybrid runtime.
            config = transformers.Qwen3NextConfig(
                vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
                num_experts=4, num_experts_per_tok=1, moe_intermediate_size=16,
                shared_expert_intermediate_size=16, layer_types=["full_attention"])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                model = transformers.Qwen3NextForCausalLM(config)
                model.save_pretrained(path, safe_serialization=True)
        else:
            make_model(path, family, sharded=family == "qwen3_moe")
        with TensorWorkspace(path) as workspace:
            runtime = ResearchRuntime(workspace)
            monkeypatch.setattr(runtime, "_ensure_model", forbidden)
            monkeypatch.setattr(workspace, "read_tensor", forbidden)
            result = inspect_expert_catalog(runtime)
            assert result["status"] == "supported", result
            experts = result["layers"][0]["experts"]
            assert [expert["index"] for expert in experts if expert["kind"] == "routed"] == [0, 1, 2, 3]
            gate, up, down = experts[2]["components"]
            if family == "mixtral":
                assert gate["tensor"] == "model.layers.0.block_sparse_moe.experts.2.w1.weight"
                assert up["tensor"] == "model.layers.0.block_sparse_moe.experts.2.w3.weight"
                assert down["tensor"] == "model.layers.0.block_sparse_moe.experts.2.w2.weight"
            else:
                assert gate["tensor"] == "model.layers.0.mlp.experts.2.gate_proj.weight"
                assert up["tensor"] == "model.layers.0.mlp.experts.2.up_proj.weight"
                assert down["tensor"] == "model.layers.0.mlp.experts.2.down_proj.weight"
            assert [expert["kind"] for expert in experts[4:]] == (["shared"] if family in SHARED else [])
            assert runtime.model is None
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("family", ["qwen2_moe", "qwen3_moe", "qwen3_next"])
def test_sparse_schedule_and_dense_layers_do_not_invent_experts(tmp_path, family):
    path = write_expert_checkpoint(tmp_path / "model", family, layers=5, dense_layers=(1,), sparse_step=2)
    result = catalog(path)
    assert result["status"] == "supported"
    assert [layer["index"] for layer in result["layers"]] == [3]
    assert result["loaded_layer"] == 3 and result["model_layer_count"] == 5 and result["layer_count"] == 1
    dense = write_expert_checkpoint(tmp_path / "dense", family, layers=2, experts=0)
    assert catalog(dense)["status"] == "no_experts"


@pytest.mark.parametrize("family", FAMILIES)
def test_fused_experts_have_no_guessed_slices(tmp_path, family):
    result = catalog(write_expert_checkpoint(tmp_path / "model", family, fused=True))
    assert result["status"] == "unsupported" and result["layers"] == []
    assert result["issues"][0]["code"] == "fused_or_unknown_layout"


@pytest.mark.parametrize("change,expected_status", [
    ("missing_projection", "ambiguous"), ("wrong_shape", "ambiguous"), ("unexpected_expert", "ambiguous"),
    ("wrong_shared_shape", "ambiguous"), ("missing_router", "ambiguous"), ("mixed_prefix", "ambiguous"),
    ("numeric_alias", "unsupported"), ("integer_storage", "unsupported"), ("stacked_shape", "ambiguous"),
])
def test_incomplete_conflicting_nonfloating_layouts_have_no_targets(tmp_path, change, expected_status):
    path = write_expert_checkpoint(tmp_path / "model", "qwen2_moe")
    filename = path / "model.safetensors"
    tensors = load_file(str(filename))
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    if change == "missing_projection":
        del tensors[name]
    elif change == "wrong_shape":
        tensors[name] = np.zeros((4, 6), dtype=np.float32)
    elif change == "stacked_shape":
        tensors[name] = np.zeros((1, 6, 4), dtype=np.float32)
    elif change == "unexpected_expert":
        tensors[name.replace("experts.0.", "experts.9.")] = tensors[name].copy()
    elif change == "wrong_shared_shape":
        tensors["model.layers.0.mlp.shared_expert.down_proj.weight"] = np.zeros((4, 6), dtype=np.float32)
    elif change == "missing_router":
        del tensors["model.layers.0.mlp.gate.weight"]
    elif change == "mixed_prefix":
        tensors["wrapped." + name] = tensors.pop(name)
    elif change == "numeric_alias":
        tensors[name.replace("experts.0.", "experts.00.")] = tensors.pop(name)
    elif change == "integer_storage":
        tensors[name] = tensors[name].astype(np.int32)
    save_file(tensors, str(filename))
    result = catalog(path)
    assert result["status"] == expected_status and result["layers"] == []
    assert result["layout"] is None and result["issues"]


@pytest.mark.parametrize("changes,expected_status", [
    ({"num_experts": 3}, "ambiguous"), ({"num_experts": True}, "ambiguous"),
    ({"decoder_sparse_step": 0}, "ambiguous"), ({"mlp_only_layers": [0, 0]}, "ambiguous"),
    ({"mlp_only_layers": [True]}, "ambiguous"), ({"shared_expert_intermediate_size": 0}, "ambiguous"),
    ({"model_type": "llama"}, "ambiguous"), ({"model_type": "deepseek_v3"}, "unsupported"),
    ({"model_type": []}, "ambiguous"), ({"quantization_config": {"quant_method": "gptq"}}, "unsupported"),
    ({"auto_map": {"AutoModel": "custom.Model"}}, "unsupported"),
    ({"num_hidden_layers": 4096, "num_experts": 65_536}, "unsupported"),
])
def test_config_conflicts_are_bounded_and_fail_closed(tmp_path, changes, expected_status):
    path = write_expert_checkpoint(tmp_path / "model", "qwen2_moe")
    change_config(path, **changes)
    result = catalog(path)
    assert result["status"] == expected_status and result["layers"] == []


def test_dense_demo_missing_unknown_changed_config_are_distinct(tmp_path):
    dense = write_expert_checkpoint(tmp_path / "dense", "llama")
    assert catalog(dense)["status"] == "no_experts"
    assert catalog(create_demo(tmp_path / "demo"))["status"] == "no_experts"
    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        config_path = path / "config.json"
        before = config_path.stat()
        before_signature = _stat_signature(before)
        change_config(path, hidden_size=8)
        # Force an observable signature change without relying on filesystem timestamp precision.
        assert config_path.stat().st_size == before.st_size
        os.utime(config_path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        assert _stat_signature(config_path.stat()) != before_signature
        result = inspect_expert_catalog(runtime)
        assert result["status"] == "unavailable" and result["layers"] == []
        assert result["issues"][0]["code"] == "configuration_changed"
    (path / "config.json").unlink()
    assert catalog(path)["issues"][0]["code"] == "missing_configuration"
    (path / "config.json").write_text('{"model_type":"unknown"}', encoding="utf-8")
    assert catalog(path)["status"] == "unsupported"


def test_same_signature_conflicting_config_has_no_expert_targets(tmp_path, monkeypatch):
    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    config_path = path / "config.json"
    original = config_path.read_bytes()
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        original_signature = runtime._metadata["config.json"]
        change_config(path, hidden_size=8)
        modified = config_path.read_bytes()
        assert modified != original and len(modified) == len(original)
        # Emulate a filesystem that reports the original signature for the changed bytes.
        monkeypatch.setattr("neural_weight_lab.expert_catalog._stat_signature",
                            lambda _info: original_signature)
        result = inspect_expert_catalog(runtime)
        assert result["status"] == "ambiguous"
        assert result["issues"][0]["code"] == "shape_mismatch"
        assert result["layers"] == [] and result["layout"] is None
        assert result["loaded_layer"] is None and result["component_count"] is None
        assert workspace.revision == 0 and workspace.history() == []
        assert runtime.model is None and runtime.tokenizer is None


def test_deeply_nested_configuration_returns_a_closed_invalid_metadata_report(tmp_path):
    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    nested = '{"model_type":"mixtral","nested":' + "[" * 10000 + "0" + "]" * 10000 + "}"
    (path / "config.json").write_text(nested, encoding="utf-8")
    result = catalog(path)
    assert result["status"] == "unavailable" and result["issues"][0]["code"] == "invalid_metadata"
    assert result["layers"] == [] and result["layout"] is None and result["component_count"] is None


@pytest.mark.parametrize("same_signature,reorder_only", [(False, False), (True, False), (True, True)])
def test_configuration_identity_is_rechecked_after_layout_planning(tmp_path, monkeypatch,
                                                                 same_signature, reorder_only):
    import neural_weight_lab.expert_catalog as module

    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    config_path = path / "config.json"
    original_bytes = config_path.read_bytes()
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        signature = runtime._metadata["config.json"]
        if same_signature:
            monkeypatch.setattr(module, "_stat_signature", lambda _info: signature)
        layout = module._layout

        def change_after_layout(*args, **kwargs):
            result = layout(*args, **kwargs)
            config = json.loads(original_bytes)
            if not reorder_only:
                config["hidden_size"] = 8
            config_path.write_text(json.dumps(config, sort_keys=reorder_only), encoding="utf-8")
            assert config_path.read_bytes() != original_bytes
            assert config_path.stat().st_size == len(original_bytes)
            if not same_signature:
                info = config_path.stat()
                os.utime(config_path, ns=(info.st_atime_ns, signature[3] + 2_000_000_000))
            return result

        monkeypatch.setattr(module, "_layout", change_after_layout)
        result = inspect_expert_catalog(runtime)
        assert result["status"] == "unavailable" and result["issues"][0]["code"] == "configuration_changed"
        assert result["layers"] == [] and result["layout"] is None and result["component_count"] is None
        assert runtime.model is None and workspace.revision == 0 and workspace.history() == []


@pytest.mark.parametrize("kind", ["duplicate", "oversize", "symlink", "multiple"])
def test_invalid_config_is_not_followed_or_guessed(tmp_path, kind):
    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    config = path / "config.json"
    if kind == "duplicate":
        config.write_text('{"model_type":"mixtral","model_type":"llama"}', encoding="utf-8")
    elif kind == "oversize":
        config.write_text(" " * (1_048_576 + 1), encoding="utf-8")
    elif kind == "multiple":
        (path / "nwl_model.json").write_text('{"format":"nwl-char-mlp-v1"}', encoding="utf-8")
    else:
        outside = tmp_path / "outside.json"
        config.rename(outside)
        try:
            config.symlink_to(outside)
        except OSError:
            pytest.skip("This operating system does not permit symlink creation")
    result = catalog(path)
    assert result["status"] in {"unavailable", "ambiguous"} and result["layers"] == []


def test_http_selection_edits_only_selected_expert_then_undoes(tmp_path, monkeypatch):
    models = tmp_path / "models"
    path = write_expert_checkpoint(models / "qwen", "qwen2_moe")
    originals = load_file(str(path / "model.safetensors"))
    source = (path / "model.safetensors").read_bytes()
    app = create_app(models, tmp_path / "work", allowed_hosts=["testserver"], preload_demo=False)
    with TestClient(app) as client:
        assert client.get("/api/experts").status_code == 409
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        state = client.post("/api/open", json={"path": "qwen"}).json()
        runtime = app.state.lab.runtime
        monkeypatch.setattr(runtime, "_ensure_model", forbidden)
        response = client.get("/api/experts", params={"layer": 1})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["session_id"] == state["session_id"] and report["revision"] == 0
        name = report["layers"][1]["experts"][1]["components"][2]["tensor"]
        response = client.post("/api/weight-preview", json={"session_id": state["session_id"], "scope": "window",
                                "tensor": name, "operation": "scale", "value": 1.25,
                                "revision": 0, "row": 1, "col": 2, "rows": 2, "cols": 3})
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["count"] == 6 and preview["component_values"] == 24
        assert app.state.lab.workspace.revision == 0
        response = client.post("/api/weight-apply", json={**preview["request"], "preview_id": preview["preview_id"]})
        assert response.status_code == 200 and response.json()["changes"] == 6
        expected = originals[name].copy()
        expected[1:3, 2:5] *= 1.25
        workspace = app.state.lab.workspace
        np.testing.assert_array_equal(workspace.read_tensor(name), expected)
        for other, original in originals.items():
            if other != name:
                np.testing.assert_array_equal(workspace.read_tensor(other), original)
        assert client.get("/api/experts").json()["revision"] == 1
        assert client.post("/api/undo", json={}).status_code == 200
        np.testing.assert_array_equal(workspace.read_tensor(name), originals[name])
        assert client.get("/api/experts").json()["revision"] == 2
        assert runtime.model is None and workspace.summary()["edits"] == 0
    assert (path / "model.safetensors").read_bytes() == source


def test_large_next_catalog_validates_all_metadata_but_returns_one_layer(tmp_path):
    """A 48-layer, 512-expert layout allocates no model or weight arrays."""
    layers, count, hidden, width = 48, 512, 4096, 512
    config = {"model_type": "qwen3_next", "num_hidden_layers": layers, "num_experts": count,
              "hidden_size": hidden, "moe_intermediate_size": width, "shared_expert_intermediate_size": width}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    metadata = {}

    def add(name, shape):
        metadata[name] = {"name": name, "shape": shape, "dtype": "F16"}

    for layer in range(layers):
        prefix = f"model.layers.{layer}.mlp"
        add(prefix + ".gate.weight", [count, hidden])
        add(prefix + ".shared_expert_gate.weight", [1, hidden])
        for expert in [f"experts.{index}" for index in range(count)] + ["shared_expert"]:
            for projection, shape in (("gate_proj", [width, hidden]), ("up_proj", [width, hidden]),
                                      ("down_proj", [hidden, width])):
                add(f"{prefix}.{expert}.{projection}.weight", shape)
    workspace = SimpleNamespace(revision=0, _ensure_unchanged=lambda: None, read_tensor=forbidden)
    runtime = SimpleNamespace(workspace=workspace, directory=tmp_path, _tensor_meta=metadata,
                              _metadata={"config.json": _stat_signature(path.stat())}, _ensure_model=forbidden)
    report = inspect_expert_catalog(runtime, 47)
    assert report["status"] == "supported" and report["loaded_layer"] == 47
    assert report["model_layer_count"] == report["layer_count"] == 48
    assert report["routed_expert_count"] == 24_576 and report["shared_expert_count"] == 48
    assert report["component_count"] == 73_872
    assert sum(len(layer["experts"]) for layer in report["layers"]) == 513
    assert all(layer["experts"] == [] and layer["router"] is None for layer in report["layers"][:-1])
    assert len(json.dumps(report).encode()) < 1_048_576
    # Corruption in an unloaded layer must invalidate the complete catalog too.
    metadata["model.layers.0.mlp.experts.0.down_proj.weight"]["shape"] = [hidden, width + 1]
    failed = inspect_expert_catalog(runtime, 47)
    assert failed["status"] == "ambiguous" and failed["layers"] == []
    assert failed["component_count"] is None and failed["loaded_layer"] is None


@pytest.mark.parametrize("selected", [-1, 4096, True, "0", 0.0, 2])
def test_selected_layer_must_be_a_real_bounded_integer(tmp_path, selected):
    path = write_expert_checkpoint(tmp_path / "model", "mixtral")
    with TensorWorkspace(path) as workspace:
        with pytest.raises(ValueError, match="layer"):
            inspect_expert_catalog(ResearchRuntime(workspace), selected)


@pytest.mark.parametrize("selected,status", [("-1", 422), ("4096", 422), ("true", 422), ("1.0", 422),
                                             ("01", 422), (" 1", 422), ("2", 400)])
def test_http_layer_query_is_strict_and_never_changes_the_current_model(tmp_path, selected, status):
    models = tmp_path / "models"
    write_expert_checkpoint(models / "moe")
    app = create_app(models, tmp_path / "work", allowed_hosts=["testserver"], preload_demo=False)
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        state = client.post("/api/open", json={"path": "moe"}).json()
        response = client.get("/api/experts", params={"layer": selected})
        assert response.status_code == status, response.text
        assert app.state.lab.session_id == state["session_id"]
        assert app.state.lab.workspace.revision == 0 and app.state.lab.runtime.model is None
