"""Curvature scoring uses signed diagonal terms and preserves runtime state."""
import numpy as np
import pytest

from neural_weight_lab import atlas_curvature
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


def _collect(runtime, example=None, **kwargs):
    outputs = {}

    def emit(name, offset, chunk):
        chunks = outputs.setdefault(name, [])
        assert chunk.ndim == 1 and chunk.dtype == np.float32 and chunk.flags.c_contiguous
        assert offset == sum(map(len, chunks))
        chunks.append(chunk)

    result = atlas_curvature.measure_curvature(
        runtime, example or {"prompt": "hello", "target": " world"}, emit, **kwargs,
    )
    return result, {name: np.concatenate(chunks) for name, chunks in outputs.items()}


def test_shared_storage_matches_exact_scalar_hessian(demo, monkeypatch):
    # The score depends on both autograd leaves. Its physical scalar's Hessian
    # includes mixed terms, so adding the two leaf diagonals would be incorrect.
    original = torch.nn.Parameter(torch.tensor(0.73))
    alias = torch.nn.Parameter(original.detach())
    demo.model.register_parameter("shared_scalar", original)
    demo.model.register_parameter("shared_scalar_alias", alias)
    demo._params.update(shared_scalar=original, shared_scalar_alias=alias)
    demo._tensor_meta["shared_scalar"] = {
        **demo._tensor_meta["head.bias"],
        "name": "shared_scalar", "shape": [], "count": 1, "bytes": 4,
    }

    def logits(ids, left, right):
        output = torch.full((*ids.shape, demo.model.head.out_features), 0.4)
        output[..., demo._encode("o")[0]] = left.square() * right + 0.5 * right
        return output

    monkeypatch.setattr(demo.model, "forward", lambda ids: logits(ids, original, alias))
    monkeypatch.setattr(atlas_curvature, "BLOCK_BYTES", 4 * 1024)
    ids = torch.tensor([demo._encode("hello")], dtype=torch.long)
    target = demo._encode("o")[0]

    def score(weight):
        return logits(ids, weight, weight)[0, -1].log_softmax(-1)[target]

    gradient, = torch.autograd.grad(score(original), original)
    hessian = torch.autograd.functional.hessian(score, original)
    expected = -original * gradient + original.square() * hessian / 2
    result, outputs = _collect(demo, {"prompt": "hello", "target": "o"}, probes=3)
    assert result["score"] == pytest.approx(score(original).item())
    assert result["observed_coordinates"] == 1
    assert result["curvature"]["probes"] == 3 and result["curvature"]["blocks"] > 1
    assert set(outputs) == {"shared_scalar"}
    assert outputs["shared_scalar"][0] == pytest.approx(expected.item(), abs=2e-7)
    assert original.data_ptr() == alias.data_ptr()


def test_hutchinson_probes_match_seeded_hessian_vector_products(demo, monkeypatch):
    parameter = demo.model.head.bias.detach()
    target = demo._encode("o")[0]

    def logits(ids):
        return demo.model.head.bias.expand(*ids.shape, -1)

    monkeypatch.setattr(demo.model, "forward", logits)
    monkeypatch.setattr(atlas_curvature, "CHUNK_ELEMENTS", 19)
    probability = parameter.softmax(0)
    hessian = probability.outer(probability) - probability.diag()
    gradient = -probability.clone()
    gradient[target] += 1
    generator = torch.Generator().manual_seed(42)
    diagonal = torch.zeros_like(parameter)
    for _ in range(9):
        direction = torch.empty_like(parameter).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
        diagonal.addcmul_(hessian @ direction, direction, value=1 / 9)
    expected = -parameter * gradient + 0.5 * parameter.square() * diagonal
    result, outputs = _collect(demo, {"prompt": "", "target": "o"}, probes=9, seed=42)
    assert result["observed_coordinates"] == parameter.numel()
    assert result["curvature"]["seed"] == 42
    np.testing.assert_allclose(outputs["head.bias"], expected.numpy(), rtol=3e-5, atol=2e-7)


def test_curvature_rejects_non_reference_precision_and_exceeding_budget(demo, monkeypatch):
    monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", "0.7")
    estimate = demo.resource_estimate()
    assert estimate["within_configured_budget"]
    max_size = max(size for _, size in atlas_curvature._block_groups(atlas_curvature._bindings(demo)[0]))
    monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", str(
        (estimate["estimated_known_bytes"] + max_size) / 1024**2,
    ))
    with pytest.raises(ValueError, match="exceeding NWL_MEMORY_BUDGET_MB"):
        _collect(demo)
    demo.model.to(dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32 or FP64"):
        _collect(demo)


def test_cancellation_and_writer_error_restore_flags_and_rng(demo):
    class Cancelled(Exception):
        pass

    original_rng = torch.random.get_rng_state()
    demo.model.mlp.weight.requires_grad_(False)
    snapshots = [(parameter, parameter.detach().clone(), parameter.requires_grad)
                 for parameter in demo.model.parameters()]
    emitted = []

    def check():
        if emitted:
            raise Cancelled()

    def emit(name, offset, data):
        emitted.append((name, offset, len(data)))

    example = {"prompt": "hello", "target": "o"}
    with pytest.raises(Cancelled):
        atlas_curvature.measure_curvature(demo, example, emit, check, probes=2)
    assert emitted

    def fail(*args):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atlas_curvature.measure_curvature(demo, example, fail, probes=2)
    assert torch.equal(original_rng, torch.random.get_rng_state())
    assert all(torch.equal(parameter, before) and parameter.requires_grad == flag and parameter.grad is None
               for parameter, before, flag in snapshots)
    assert _collect(demo, example, probes=2)[0]["observed_tensors"] > 0


def test_curvature_runs_through_qwen2_attention(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "qwen2"
    make_model(path, "qwen2")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        result, outputs = _collect(runtime, {"prompt": "hello", "target": " world"}, probes=2)
        assert result["observed_coordinates"] == sum(map(len, outputs.values()))
        assert all(np.isfinite(values).all() for values in outputs.values())
        assert any("q_proj" in tensor for tensor in outputs)
