"""Bounded checkpoint transfers, including logical writes to strided tensors."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest
from safetensors.numpy import save_file

from neural_weight_lab.tensors import MAX_TENSOR_CHUNK_ELEMENTS, TensorWorkspace


def test_chunks_are_owned_bounded_flat_values_with_overlay_and_undo(tmp_path):
    path = tmp_path / "weights.safetensors"
    original = np.arange(30, dtype="float64").reshape(5, 6)
    save_file({"weight": original, "scalar": np.asarray(-0.0), "empty": np.empty((0, 2), dtype="float32")}, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    workspace = TensorWorkspace(path)
    workspace.edit("weight", [1, 1], 1 + 2**-40, 0)
    workspace.edit("weight", [4, 5], -0.0, 1)
    chunks = list(workspace.iter_tensor_chunks("weight", chunk_elements=7))
    assert [start for start, _ in chunks] == [0, 7, 14, 21, 28]
    assert all(values.ndim == 1 and 1 <= values.size <= 7 for _, values in chunks)
    result = np.concatenate([values for _, values in chunks]).reshape(original.shape)
    assert result[1, 1] == 1 + 2**-40 and np.signbit(result[4, 5])
    assert np.array_equal(result, workspace.read_tensor("weight"))
    assert list(workspace.iter_tensor_chunks("empty")) == []
    scalar = list(workspace.iter_tensor_chunks("scalar"))
    assert scalar[0][0] == 0 and np.signbit(scalar[0][1][0])
    workspace.undo()
    workspace.undo()
    assert np.array_equal(np.concatenate([x for _, x in workspace.iter_tensor_chunks("weight", 7)]), original.reshape(-1))
    # A still-suspended iterator does not keep an mmap array alive.
    iterator = workspace.iter_tensor_chunks("weight", 7)
    _, first = next(iterator)
    workspace.close()
    assert np.array_equal(first, original.reshape(-1)[:7])
    with pytest.raises(ValueError, match="closed"):
        next(iterator)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("size", [0, -1, True, 1.5, MAX_TENSOR_CHUNK_ELEMENTS + 1])
def test_chunks_cannot_bypass_size_bound(tmp_path, size):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": np.arange(4, dtype="float32")}, str(path))
    with TensorWorkspace(path) as workspace:
        with pytest.raises(ValueError):
            list(workspace.iter_tensor_chunks("weight", size))


@pytest.mark.parametrize("mutation", ["revision", "source", "final_revision"])
def test_stream_rejects_mutation_between_yields_including_final_chunk(tmp_path, mutation):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": np.arange(8, dtype="float32")}, str(path))
    with TensorWorkspace(path) as workspace:
        iterator = workspace.iter_tensor_chunks("weight", 8 if mutation == "final_revision" else 4)
        next(iterator)
        if mutation == "source":
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
        else:
            workspace.edit("weight", [7], 19, 0)
        with pytest.raises(ValueError, match="changed"):
            next(iterator)


def create_runtime_fixture(path, dtype):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch
    from neural_weight_lab.runtime import DEMO_FORMAT, _tiny_model

    config = {"format": DEMO_FORMAT, "vocabulary": ["<pad>", "<bos>", "<unk>", "<eos>", *"abcdefghijkl"],
              "embedding_dim": 4, "hidden_dim": 8, "context_length": 4}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7202)
        model = _tiny_model(config).to(dtype=getattr(torch, dtype))
        with torch.no_grad():
            for parameter in model.parameters():
                values = torch.arange(parameter.numel(), dtype=torch.float64).reshape(parameter.shape) * 0.0137
                parameter.copy_(values.to(parameter.dtype))
            if dtype == "float64":
                model.mlp.weight[0, 0] = 1 + 2**-40
        path.mkdir()
        save_torch({name: tensor.contiguous() for name, tensor in model.state_dict().items()}, str(path / "model.safetensors"))
    (path / "nwl_model.json").write_text(json.dumps(config))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_runtime_streams_oversized_tensors_and_preserves_dtype_overlay_undo(tmp_path, monkeypatch, dtype):
    torch = pytest.importorskip("torch")
    from neural_weight_lab import runtime as runtime_module, tensors as tensors_module

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    path = tmp_path / "model"
    create_runtime_fixture(path, dtype)
    original_bytes = (path / "model.safetensors").read_bytes()
    with TensorWorkspace(path) as workspace:
        expected = {name: workspace.read_tensor(name).copy() for name in workspace._specs}
        monkeypatch.setattr(tensors_module, "MAX_READ_ELEMENTS", 16)
        with pytest.raises(ValueError, match="Full tensor materialization"):
            workspace.read_tensor("mlp.weight")
        monkeypatch.setattr(runtime_module, "MAX_SYNC_CHUNK_ELEMENTS", 11)
        calls = []
        original_iterator = workspace.iter_tensor_chunks
        def tracked(name, chunk_elements):
            for start, values in original_iterator(name, chunk_elements):
                calls.append((name, start, values.size))
                yield start, values
        monkeypatch.setattr(workspace, "iter_tensor_chunks", tracked)
        runtime = runtime_module.ResearchRuntime(workspace)
        report = runtime.verify()
        assert report["execution_check"]["status"] == "passed"
        assert max(size for _, _, size in calls) <= 11
        assert sum(name == "mlp.weight" for name, _, _ in calls) > 1
        execution_dtype = torch.float64 if dtype == "float64" else torch.float32
        for name, original in expected.items():
            reference = torch.as_tensor(original).to(execution_dtype)
            assert torch.equal(runtime.model.state_dict()[name], reference)
        changed = workspace.edit("mlp.weight", [2, 9], 0.2718281828459, 0)
        runtime._ensure_model()
        assert runtime.model.mlp.weight[2, 9].item() == changed["effective_value"]
        workspace.undo()
        runtime._ensure_model()
        assert torch.equal(runtime.model.mlp.weight, torch.as_tensor(expected["mlp.weight"]).to(execution_dtype))
        assert runtime.resource_estimate()["estimated_sync_buffer_bytes"] > 0
    assert (path / "model.safetensors").read_bytes() == original_bytes


def test_streaming_runtime_updates_noncontiguous_parameter_without_flatten_copy(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from neural_weight_lab import runtime as runtime_module

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setattr(runtime_module, "MAX_SYNC_CHUNK_ELEMENTS", 11)
    path = tmp_path / "model"
    create_runtime_fixture(path, "float32")
    with TensorWorkspace(path) as workspace:
        runtime = runtime_module.ResearchRuntime(workspace)
        runtime.verify()
        parameter = runtime.model.mlp.weight
        parameter.data = parameter.detach().T.contiguous().T
        assert not parameter.is_contiguous()
        expected = workspace.read_tensor("mlp.weight")
        changed = workspace.edit("mlp.weight", [2, 9], -0.25, 0)
        runtime._ensure_model()
        assert not parameter.is_contiguous()
        assert parameter[2, 9].item() == changed["effective_value"]
        workspace.undo()
        runtime._ensure_model()
        assert torch.equal(parameter, torch.from_numpy(expected))


@pytest.mark.parametrize("failure", ["cancel", "source_read"])
def test_interrupted_chunk_sync_discards_runtime_and_preserves_overlay(tmp_path, monkeypatch, failure):
    pytest.importorskip("torch")
    from neural_weight_lab import runtime as runtime_module

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setattr(runtime_module, "MAX_SYNC_CHUNK_ELEMENTS", 11)
    path = tmp_path / "model"
    create_runtime_fixture(path, "float32")
    original_bytes = (path / "model.safetensors").read_bytes()
    with TensorWorkspace(path) as workspace:
        runtime = runtime_module.ResearchRuntime(workspace)
        runtime.verify()
        edit = workspace.edit("embed.weight", [0, 0], 2.5, 0)
        patch = workspace.patch()["edits"]
        # Exercise a forced full refresh despite a single pending edit.
        runtime._loaded_revision = None
        original_iterator = workspace.iter_tensor_chunks
        if failure == "source_read":
            def broken(name, chunk_elements):
                for item in original_iterator(name, chunk_elements):
                    yield item
                    raise OSError("Injected streamed source failure")
            monkeypatch.setattr(workspace, "iter_tensor_chunks", broken)
            with pytest.raises(OSError, match="streamed source"):
                runtime.verify()
            monkeypatch.setattr(workspace, "iter_tensor_chunks", original_iterator)
        else:
            calls = 0
            def cancel():
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("cancel chunk synchronization")
            with pytest.raises(RuntimeError, match="cancel chunk"):
                runtime.verify(cancel_check=cancel)
        assert runtime.model is None and runtime._params == {} and runtime._loaded_revision is None
        assert workspace.patch()["edits"] == patch and workspace.revision == 1
        assert runtime.verify()["execution_check"]["checked_revision"] == 1
        assert runtime.model.embed.weight[0, 0].item() == edit["effective_value"]
    assert (path / "model.safetensors").read_bytes() == original_bytes


def test_chunked_legacy_masks_and_separately_stored_tied_aliases(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import load_file, save_file as save_torch
    from neural_weight_lab import runtime as runtime_module
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setattr(runtime_module, "MAX_SYNC_CHUNK_ELEMENTS", 31)
    path = tmp_path / "gpt2"
    make_model(path, "gpt2")
    source = path / "model.safetensors"
    tensors = load_file(str(source))
    tensors["lm_head.weight"] = tensors["transformer.wte.weight"].clone()
    tensors["transformer.h.0.attn.bias"] = torch.tril(torch.ones((1, 1, 64, 64)))
    save_torch(tensors, str(source), metadata={"format": "pt"})
    before = source.read_bytes()
    with TensorWorkspace(path) as workspace:
        runtime = runtime_module.ResearchRuntime(workspace)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        assert runtime._params["transformer.wte.weight"] is runtime._params["lm_head.weight"]
        assert runtime.provenance()["checkpoint_binding"]["validated_derived_buffers"] == ["transformer.h.0.attn.bias"]
        original = workspace.view("lm_head.weight", rows=1, cols=1)["values"][0][0]
        workspace.edit("lm_head.weight", [0, 0], original + 0.5, 0)
        with pytest.raises(ValueError, match="Tied checkpoint tensors disagree"):
            runtime.verify()
        assert runtime.model is None and workspace.revision == 1
        workspace.undo()
        assert runtime.verify()["execution_check"]["status"] == "passed"
        workspace.edit("transformer.h.0.attn.bias", [0, 0, 0, 1], 1, 2)
        with pytest.raises(ValueError, match="causal mask"):
            runtime.verify()
        assert runtime.model is None and workspace.revision == 3
        workspace.undo()
        assert runtime.verify()["execution_check"]["status"] == "passed"
    assert source.read_bytes() == before


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_sparse_refresh_handles_replay_windows_history_and_signed_zero(tmp_path, monkeypatch, dtype):
    torch = pytest.importorskip("torch")
    from neural_weight_lab.runtime import ResearchRuntime

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "model"
    create_runtime_fixture(path, dtype)
    original = (path / "model.safetensors").read_bytes()
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        model = runtime._ensure_model()
        with runtime._temporary_sparse(model.mlp.weight, [(1, 2)], [99]):
            assert model.mlp.weight[1, 2].item() == 99

        def fail(*args, **kwargs):
            pytest.fail("A verified single transaction must not reread the entire checkpoint")

        monkeypatch.setattr(workspace, "iter_tensor_chunks", fail)

        def verify():
            assert runtime._ensure_model() is model
            assert runtime._loaded_revision == workspace.revision
            for name, parameter in model.state_dict().items():
                expected = torch.from_numpy(workspace.read_tensor(name)).to(parameter.dtype)
                assert torch.equal(parameter, expected)
                assert torch.equal(parameter.signbit(), expected.signbit())

        workspace.edit("embed.weight", [0, 0], -0.0)
        assert not workspace.edit("embed.weight", [0, 0], -0.0)["changes"]
        verify()
        workspace.transform("mlp.weight", "add", 0.31415926535, row=1, col=3, rows=3, cols=7)
        verify()
        for action in (workspace.undo, workspace.undo, workspace.redo, workspace.redo, workspace.undo):
            action()
            verify()
        changes = [{"tensor": name, "indices": [0, 0], "old_value": value, "new_value": 0.123456789}
                   for name, value in (("mlp.weight", float(model.mlp.weight[0, 0].item())), ("embed.weight", -0.0))]
        workspace.apply_changes(changes, workspace.revision)
        assert not workspace.summary()["can_redo"]
        verify()
        workspace.undo()
        verify()
    assert (path / "model.safetensors").read_bytes() == original


@pytest.mark.parametrize("case", ["gap", "limit", "untracked_change", "rebound", "forced"])
def test_sparse_refresh_falls_back_to_full_source(tmp_path, monkeypatch, case):
    torch = pytest.importorskip("torch")
    from neural_weight_lab import runtime as runtime_module

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "model"
    create_runtime_fixture(path, "float32")
    with TensorWorkspace(path) as workspace:
        runtime = runtime_module.ResearchRuntime(workspace)
        model = runtime._ensure_model()
        if case == "gap":
            workspace.edit("mlp.weight", [0, 0], 0.1)
        elif case == "limit":
            monkeypatch.setattr(runtime_module, "MAX_SPARSE_SYNC_CELLS", 1)
        elif case == "untracked_change":
            with torch.no_grad():
                model.mlp.weight.fill_(10.0)
        elif case == "rebound":
            model.mlp.weight = torch.nn.Parameter(torch.zeros_like(model.mlp.weight))
        elif case == "forced":
            runtime._loaded_revision = None
        visited = []
        stream = workspace.iter_tensor_chunks

        def track(name, **kwargs):
            visited.append(name)
            yield from stream(name, **kwargs)

        monkeypatch.setattr(workspace, "iter_tensor_chunks", track)
        workspace.transform("embed.weight", "add", 1.0, rows=1, cols=2)
        runtime._ensure_model()
        assert set(visited) == set(workspace._specs)
        for name, parameter in model.state_dict().items():
            assert torch.equal(parameter, torch.from_numpy(workspace.read_tensor(name)))


@pytest.mark.parametrize("failure", ["cancel", "revision", "source"])
def test_interrupted_sparse_sync_invalidates_partially_updated_model(tmp_path, monkeypatch, failure):
    pytest.importorskip("torch")
    from neural_weight_lab.runtime import ResearchRuntime

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "model"
    create_runtime_fixture(path, "float32")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        model = runtime._ensure_model()
        workspace.edit("embed.weight", [0, 0], -2)
        triggered = False

        def interrupt():
            nonlocal triggered
            if model.embed.weight[0, 0].item() != -2 or triggered:
                return
            triggered = True
            if failure == "cancel":
                raise RuntimeError("cancel sparse synchronization")
            if failure == "revision":
                workspace.edit("mlp.weight", [0, 0], 2)
            if failure == "source":
                source = path / "model.safetensors"
                modified = source.stat().st_mtime_ns + 10_000_000_000
                os.utime(source, ns=(modified, modified))

        with pytest.raises((RuntimeError, ValueError), match="cancel sparse|revision changed|changed on disk"):
            runtime._ensure_model(cancel_check=interrupt)
        assert triggered
        assert runtime.model is None and runtime._loaded_revision is None and runtime._params == {}
        if failure != "source":
            assert runtime._ensure_model().embed.weight[0, 0].item() == -2
            assert runtime._loaded_revision == workspace.revision
