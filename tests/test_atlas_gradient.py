"""Weight atlas uses the full model derivative, including tied and unused weights."""
import math

import numpy as np
import pytest

from neural_weight_lab import atlas_gradient
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def _measure(runtime):
    chunks = {}

    def collect(tensor, offset, chunk):
        data = chunks.setdefault(tensor, [])
        assert chunk.dtype == np.float32 and chunk.flags.c_contiguous and chunk.ndim == 1
        assert offset == sum(map(len, data))
        assert 0 < len(chunk) <= atlas_gradient.CHUNK_ELEMENTS
        data.append(chunk)

    result = atlas_gradient.measure(runtime, {"prompt": "hello", "target": " world"}, collect)
    return result, {name: np.concatenate(data) for name, data in chunks.items()}


def _assert_reference(runtime, split_weights=()):
    rows, skipped = atlas_gradient.layout(runtime)
    assert skipped == []
    parameters = []
    groups = {}
    for row in rows:
        name = row["tensor"]
        parameters.append(runtime._params[name])
        groups[name] = [len(parameters) - 1]
        for alias in split_weights:
            if alias in row["aliases"]:
                parameters.append(runtime._params[alias])
                groups[name].append(len(parameters) - 1)
    score, _ = runtime._score("hello", " world")
    grads = torch.autograd.grad(score, parameters, allow_unused=True)
    result, values = _measure(runtime)
    assert result["score"] == pytest.approx(score.item(), abs=1e-6)
    assert result["target_tokens"] == len(runtime._encode(" world"))
    for name, indices in groups.items():
        grad = sum((grads[index].float() for index in indices if grads[index] is not None), start=0)
        if type(grad) is int:
            assert name in result["unused"] and name not in values
            continue
        expected = -(runtime._params[name].detach().float() * grad).flatten().numpy()
        np.testing.assert_allclose(values[name], expected, rtol=3e-5, atol=2e-7)
    assert sum(map(len, values.values())) == result["observed_coordinates"]


def test_streamed_scores_match_reference_with_strided_weights(demo, monkeypatch):
    monkeypatch.setattr(atlas_gradient, "CHUNK_ELEMENTS", 131)
    parameter = demo.model.mlp.weight
    parameter.data = parameter.data.T.contiguous().T
    assert not parameter.is_contiguous()
    _assert_reference(demo)
    assert sum(row["count"] for row in atlas_gradient.layout(demo)[0]) == 11_669
    assert all(parameter.grad is None for parameter in demo.model.parameters())


def test_tied_embedding_includes_lm_head_and_native_bfloat16(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    model = tmp_path / "gpt2"
    make_model(model, "gpt2")
    with TensorWorkspace(model) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        runtime.model.to(dtype=torch.bfloat16)
        rows, skipped = atlas_gradient.layout(runtime)
        assert skipped == []
        stored = next(row for row in rows if row["tensor"] == "transformer.wte.weight")
        assert "lm_head.weight" in stored["aliases"]
        assert not any(row["tensor"] == "lm_head.weight" for row in rows)
        _assert_reference(runtime)


def test_distinct_leaf_aliases_add_contributions_and_unused_is_reported(demo, monkeypatch):
    original = demo.model.head.bias
    alias = torch.nn.Parameter(original.detach())
    unused = torch.nn.Parameter(torch.ones_like(original))
    demo.model.register_parameter("extra_alias", alias)
    demo.model.register_parameter("unused", unused)
    demo._params.update(extra_alias=alias, unused=unused)
    demo._tensor_meta["unused"] = {**demo._tensor_meta["head.bias"], "name": "unused"}
    original_forward = demo.model.forward

    def forward(ids):
        return original_forward(ids) + alias

    monkeypatch.setattr(demo.model, "forward", forward)
    _assert_reference(demo, split_weights=("extra_alias",))


def test_cancellation_and_writer_errors_restore_parameter_state(demo, monkeypatch):
    class Cancelled(Exception):
        pass

    monkeypatch.setattr(atlas_gradient, "CHUNK_ELEMENTS", 32)
    demo.model.mlp.weight.requires_grad_(False)
    previous_rng = torch.random.get_rng_state()
    snapshots = [(p, p.detach().clone(), p.requires_grad) for p in demo.model.parameters()]
    emitted = 0

    def emit(_tensor, _offset, _chunk):
        nonlocal emitted
        emitted += 1

    def cancel():
        if emitted:
            raise Cancelled()

    example = {"prompt": "hello", "target": " world"}
    with pytest.raises(Cancelled):
        atlas_gradient.measure(demo, example, emit, cancel)

    def fail(*_items):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atlas_gradient.measure(demo, example, fail)

    assert torch.equal(previous_rng, torch.random.get_rng_state())
    assert all(torch.equal(p, snapshot) and p.requires_grad == flag and p.grad is None
               and not p._post_accumulate_grad_hooks for p, snapshot, flag in snapshots)
    assert math.isfinite(_measure(demo)[0]["score"])


def test_gradient_safety_rejects_existing_gradient_and_hooks(demo):
    parameter = demo.model.head.weight
    parameter.grad = torch.zeros_like(parameter)
    original_grad = parameter.grad
    with pytest.raises(ValueError, match="gradients or gradient hooks"):
        _measure(demo)
    assert parameter.grad is original_grad
    parameter.grad = None
    handle = parameter.register_hook(lambda grad: grad)
    try:
        with pytest.raises(ValueError, match="gradients or gradient hooks"):
            _measure(demo)
    finally:
        handle.remove()
